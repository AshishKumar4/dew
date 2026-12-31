"""Check 1 sharded across armada's map tasks and judged by their pool (tests/map_judge.py,
tests/check1_judge.py): a judge judges a site as the site judges itself whole, runs no truth, and judges a
test from its map tasks' records alone."""

import dataclasses
import functools
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gate_cases import a_product_draw, cancelling, cancelling_draw, found, sharded_site
from reference_error import assert_as_exact

from dew.parity import GateFailure, Inconclusive


def test_a_sharded_sites_map_tasks_size_its_cancelling_rows_and_its_judge_runs_no_truth(
        tmp_path, monkeypatch):
    """A site whose truth holds a row of float64 zero (`cancelling`) sized by its terms by default
    (`_cancelling_terms`) is so in each map task (DRAWS), which runs the truth on its first draw to find
    them, and its records carry each row's size; its judge (POOL) reads them, running no truth at all, and
    judges as the site does whole: on par admitted, a leaked term refused alike."""
    truths = []

    def counted(x, w):
        # Each run of the truth, compiled or not, on the host (a trace alone counts nothing).
        jax.debug.callback(lambda: truths.append(1))
        return cancelling(split=False)(x, w)

    def site(dew, label):
        def run():
            truths.clear()
            assert_as_exact(dew, cancelling(split=False), cancelling_draw, label, seeds=16,
                            truth_fn=counted)
            return len(truths)
        return run

    drawn, judged = sharded_site(monkeypatch, tmp_path / "on par", [(0, 40), (40, 80)],
                                 site(cancelling(split=True), "on par"))
    assert all(count >= 1 for count in drawn), "each map task sizes its rows from the truth"
    assert judged == 0, "a judge runs no truth"
    assert_as_exact(cancelling(split=True), cancelling(split=False), cancelling_draw, "whole", seeds=16,
                    truth_fn=counted)
    with pytest.raises(GateFailure) as whole:
        assert_as_exact(cancelling(split=True, leak=True), cancelling(split=False), cancelling_draw,
                        "leaked", seeds=16, truth_fn=counted)
    with pytest.raises(GateFailure) as pooled:
        sharded_site(monkeypatch, tmp_path / "leaked", [(0, 40), (40, 80)],
                     site(cancelling(split=True, leak=True), "leaked"))
    # The judge, the last to run, ran no truth before it refused.
    assert truths == [], "a judge runs no truth"
    assert sorted(found(pooled.value)) == sorted(found(whole.value))


def test_a_site_sharded_across_map_tasks_is_judged_by_their_pooled_draws_as_whole(tmp_path, monkeypatch):
    """armada's map and judge (`DRAWS`, `POOL`): a site whose seeds are sharded across map tasks, each writing
    its draws and judging nothing, is judged over their pooled draws as it is when it draws them itself: a
    product on par passes, and a bfloat16 one fails with the same findings; a pool that stops short of a
    stage's seeds, or holds a gap, is refused, never judged."""
    import map_judge
    from map_judge import DRAWS, POOL, RECORDS, PoolRefused

    def judged(dew, label, shards):
        sharded_site(monkeypatch, tmp_path / label, shards,
                     lambda: assert_as_exact(dew, jnp.matmul, a_product_draw, label, seeds=16))

    def halved(x, w):
        return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)

    judged(jnp.matmul, "on par", [(0, 30), (30, 80)])
    with pytest.raises(GateFailure) as whole:
        assert_as_exact(halved, jnp.matmul, a_product_draw, "halved", seeds=16)
    with pytest.raises(GateFailure) as pooled:
        judged(halved, "halved", [(0, 40), (40, 80), (40, 80)])
    assert sorted(found(pooled.value)) == sorted(found(whole.value))
    with pytest.raises(PoolRefused) as short:
        judged(halved, "halved, short", [(0, 16)])
    with pytest.raises(PoolRefused) as gapped:
        judged(halved, "halved, with a gap", [(0, 8), (16, 80)])
    assert (short.value.held, gapped.value.held) == (16, 8)
    # A judge that asks for its later seeds (LATER): over its first stage's seeds alone it passes where that
    # stage passes, and where it finds something asks for the second stage's, writing its ask; over every
    # seed it judges as a site that drew them all.
    from map_judge import LATER, LaterUnits
    asked = tmp_path / "later.json"
    monkeypatch.setenv(LATER, str(asked))
    judged(jnp.matmul, "on par, its first stage", [(0, 16)])
    assert not asked.exists()
    with pytest.raises(LaterUnits):
        judged(halved, "halved, its first stage", [(0, 16)])
    assert (json.loads(asked.read_text())["from"], json.loads(asked.read_text())["to"]) == (16, 80)
    with pytest.raises(GateFailure) as both:
        sharded_site(monkeypatch, tmp_path / "both stages", [(0, 16), (16, 56), (56, 80)],
                     lambda: assert_as_exact(halved, jnp.matmul, a_product_draw, "halved", seeds=16))
    assert sorted(found(both.value)) == sorted(found(whole.value))
    monkeypatch.delenv(LATER)
    # Two tests' sites of one label, their records under one pool: each judge pools its own test's alone.
    def as_test(test, dew, *, records=None, pool=None):
        monkeypatch.setenv("PYTEST_CURRENT_TEST", f"tests/test_{test}.py::test_{test} (call)")
        for name, value in ((DRAWS, records and "0:80"), (RECORDS, records), (POOL, pool)):
            if value:
                monkeypatch.setenv(name, value)
            else:
                monkeypatch.delenv(name, raising=False)
        assert_as_exact(dew, jnp.matmul, a_product_draw, "one label", seeds=16)

    as_test("halved", halved, records=str(tmp_path / "shared" / "halved"))
    as_test("on_par", jnp.matmul, records=str(tmp_path / "shared" / "on par"))
    as_test("on_par", jnp.matmul, pool=str(tmp_path / "shared"))
    with pytest.raises(GateFailure):
        as_test("halved", halved, pool=str(tmp_path / "shared"))
    # One site, its id, label and ranges alike, run on two Pythons into one pool: each Python's judge pools
    # its own Python's draws alone.
    for python, dew in (("3.12", jnp.matmul), ("3.14", halved)):
        monkeypatch.setattr(map_judge, "python", lambda python=python: python)
        as_test("one_site", dew, records=str(tmp_path / "pythons" / python))
    monkeypatch.setattr(map_judge, "python", lambda: "3.12")
    as_test("one_site", jnp.matmul, pool=str(tmp_path / "pythons"))
    monkeypatch.setattr(map_judge, "python", lambda: "3.14")
    with pytest.raises(GateFailure):
        as_test("one_site", halved, pool=str(tmp_path / "pythons"))


def test_a_record_holding_fewer_draws_than_its_seeds_is_refused(tmp_path, monkeypatch):
    """A map task's record of a site's seeds 0 to 80 whose draws hold one seed (a record cut short) is
    refused by its judge (`PoolRefused`, no unit held before it), never judged as the seeds it names: one
    seed of each arm's errors read as the stage's sixteen passed it."""
    import pickle

    from check1_wire import DRAWS, POOL, RECORDS
    from map_judge import PoolRefused

    def site():
        assert_as_exact(jnp.matmul, jnp.matmul, a_product_draw, "cut short", seeds=16)

    monkeypatch.setenv(DRAWS, "0:80")
    monkeypatch.setenv(RECORDS, str(tmp_path / "0"))
    site()
    monkeypatch.delenv(DRAWS)
    monkeypatch.delenv(RECORDS)
    for path in (tmp_path / "0").glob("*.pkl"):
        if ".manifest." not in path.name:
            record = pickle.loads(path.read_bytes())
            record["payload"]["draws"] = [draws.between(0, 1) for draws in record["payload"]["draws"]]
            path.write_bytes(pickle.dumps(record))
    monkeypatch.setenv(POOL, str(tmp_path))
    with pytest.raises(PoolRefused) as short:
        site()
    assert short.value.held == 0


def _planted(draws, rule: str):
    """`draws` (a map task's record of a site's one reference) with its first seed's first leaf failing
    check 1's hard `rule` alone: a value not finite, Dew's worst row ten times the reference's worst, or a
    residue on a row of float64 zero the reference holds exactly."""
    import numpy as np

    if rule == "not finite":
        finite = draws.finite.copy()
        finite[0, 0] = False
        return dataclasses.replace(draws, finite=finite)
    if rule == "row":
        worst = draws.worst.copy()
        worst[0, 0, 0] = float(np.max(draws.worst[:, 0, 1])) + float(np.log(10.0))
        return dataclasses.replace(draws, worst=worst)
    zero_rows = [list(seed) for seed in draws.zero_rows]
    zero_rows[0][0] = (np.array([0]), np.array([1e-6]), np.array([0.0]))
    return dataclasses.replace(draws, zero_rows=zero_rows)


@pytest.mark.parametrize("rule", ["not finite", "row", "zero rows"])
def test_a_range_the_pool_reads_past_is_held_to_every_hard_rule(tmp_path, monkeypatch, rule):
    """A judge's pool reads each seed's ratio once (`map_judge.pooled`), past a range a map task drew again:
    the same range twice, or a cell's own task's finer ranges beside its site's later wave's whole one. Every
    hard rule still reads the ranges it reads past (`_hard_past`): a value not finite, a worst row past its
    factor or a residue on a row the reference holds at float64's zero, planted on one, fails the site by
    that rule, where it went unread (row 15551 and train 1634's review); drawn clean, they pass as the pool
    passes."""
    import pickle

    from check1_wire import DRAWS, POOL, RECORDS

    def site():
        assert_as_exact(jnp.matmul, jnp.matmul, a_product_draw, "drawn again", seeds=16)

    def judged(root, shards, planted: int | None):
        for index, (start, stop) in enumerate(shards):
            monkeypatch.setenv(DRAWS, f"{start}:{stop}")
            monkeypatch.setenv(RECORDS, str(root / str(index)))
            site()
        monkeypatch.delenv(DRAWS)
        monkeypatch.delenv(RECORDS)
        for path in (root / str(planted)).glob("*.pkl") if planted is not None else ():
            if ".manifest." not in path.name:
                record = pickle.loads(path.read_bytes())
                drawn = record["payload"]["draws"]
                record["payload"]["draws"] = [_planted(draws, rule) for draws in drawn]
                path.write_bytes(pickle.dumps(record))
        monkeypatch.setenv(POOL, str(root))
        try:
            site()
        finally:
            monkeypatch.delenv(POOL)

    again, finer = [(0, 16), (16, 80), (16, 80)], [(0, 16), (16, 80), (16, 48), (48, 80)]
    judged(tmp_path / "clean", finer, None)
    for name, shards in (("again", again), ("finer", finer)):
        with pytest.raises(GateFailure) as failed:
            judged(tmp_path / name, shards, 2)
        assert {found_rule for _, found_rule, _ in found(failed.value)} == {rule}


def test_a_weighed_check_decides_the_leaves_its_unweighted_check_left_undecided(monkeypatch):
    """A weighed check is asked to decide the leaves its unweighted check left undecided
    (`parity.still_undecided`), each whole or by its classes (`Weighed.classed`), and a finding no label
    places (one not under `parity.conditioned`'s label), never dropped. It stops at the first look that
    settles them, whatever it leaves of a leaf the unweighted check passed (a hyper-connection's `fn`, which
    the unweighted check's terms size and the weighed check, which sizes no row by terms, left undecided over
    1,280 seeds), draws on while one is unsettled, and fails on any leaf it finds over. A judge asks it that
    from its unweighted check's verdict."""
    import check1_judge
    from check1_judge import Verdict, _verdicts, judged_from_records

    from dew import parity

    def undecided(label: str, *leaves: str) -> list:
        return [parity.Finding(f"{label}{leaf}", "inconclusive", 0.1, f"{label}{leaf}: undecided")
                for leaf in leaves]

    label, decay, passed = parity.conditioned("a site"), "['decay']", "['fn']['heavy'][32]"
    asked = functools.partial(parity.still_undecided, undecided("a site", decay), "a site")
    assert asked(undecided(label, passed, "['fn']['light'][36]")) == []
    for kept in (undecided(label, decay), undecided(label, f"{decay}['light'][3]"),
                 undecided("a site", passed)):
        assert asked([*undecided(label, passed), *kept]) == kept

    def judged(spread: tuple[float, float], over: tuple[float, float] = (0.0, 0.0), **options) -> int:
        """The draws a site of 128 seeds takes to pass, its two leaves' log errors `spread` and `over`."""
        rng, reached = np.random.default_rng(21241), []
        mine, theirs = (rng.standard_normal((640, 2)) * spread for _ in range(2))
        draws = parity._Draws([decay, passed], mine + np.asarray(over), theirs, np.zeros((640, 2, 2)),
                              [[parity.NO_ZERO_ROWS] * 2 for _ in range(640)], np.ones((640, 2), bool),
                              (1, 1))

        def drawn(start, stop):
            reached.append(stop)
            return draws.between(start, stop)

        _verdicts(lambda index: drawn, Verdict(128, (label,), (1,), library=False), [], lambda: None,
                  **options)
        return reached[-1]

    assert judged((0.1, 6.0), asked=asked) == 64
    with pytest.raises(Inconclusive) as every:
        judged((0.1, 6.0))
    assert [finding.leaf for finding in every.value.findings] == [f"{label}{passed}"]
    with pytest.raises(Inconclusive) as still:
        judged((6.0, 6.0), asked=asked)
    assert [finding.leaf for finding in still.value.findings] == [f"{label}{decay}"]
    with pytest.raises(GateFailure) as failed:
        judged((0.1, 0.1), over=(0.0, 2 * np.log(3)), asked=asked)
    assert {finding.leaf for finding in failed.value.findings} == {f"{label}{passed}"}

    decided = {}

    def pooled(name, verdict, asked=list):
        if verdict.defers_to is not None:
            raise Inconclusive(undecided(name, decay))
        decided[name] = asked(undecided(name, passed, decay))

    plain = Verdict(128, ("a site",), (1,), library=False, defers_to=label)
    monkeypatch.setattr(check1_judge, "_judged_pooled", pooled)
    monkeypatch.setattr(check1_judge, "manifests", lambda test: [
        ("a site", plain), (label, dataclasses.replace(plain, labels=(label,), defers_to=None))])
    assert judged_from_records("a test")
    assert decided == {label: undecided(label, decay)}


def test_a_ruled_worst_row_read_past_leaves_a_deferring_site_undecided(tmp_path, monkeypatch):
    """A site that defers to its weighed check (`Verdict.defers_to`), its pool clean, whose worst row on a
    range its judge's pool reads past alone (one drawn again) is past its factor with one element ruling it,
    is left undecided (Inconclusive), the judge then weighing it (`judged_from_records`), as the pool's own
    judgement leaves such a row (`_judgement`'s `deferring`); undeclared, the row fails it. It passed unread,
    the weighed check never run (row 15670)."""
    import pickle

    import numpy as np
    from check1_judge import Verdict, _judged_pooled
    from check1_wire import DRAWS, POOL, RECORDS

    from dew.parity import ELEMENT, Inconclusive, row_factor

    def site():
        assert_as_exact(jnp.matmul, jnp.matmul, a_product_draw, "ruled past", seeds=16)

    for index, (start, stop) in enumerate([(0, 16), (16, 80), (16, 80)]):
        monkeypatch.setenv(DRAWS, f"{start}:{stop}")
        monkeypatch.setenv(RECORDS, str(tmp_path / str(index)))
        site()
    monkeypatch.delenv(DRAWS)
    monkeypatch.delenv(RECORDS)

    their_max = max(
        float(np.max(draws.worst[:, 0, 1]))
        for path in tmp_path.rglob("*.pkl")
        if ".manifest." not in path.name
        for draws in pickle.loads(path.read_bytes())["payload"]["draws"]
    )

    def ruled(draws):
        worst, shares = draws.worst.copy(), draws.held_shares().copy()
        worst[0, 0, 0] = their_max + float(np.log(row_factor(1) * 2.0))
        shares[0, 0, ELEMENT, 0] = 1.0
        return dataclasses.replace(draws, worst=worst, shares=shares)

    references = 0
    for path in (tmp_path / "2").glob("*.pkl"):
        if ".manifest." not in path.name:
            record = pickle.loads(path.read_bytes())
            references = len(record["payload"]["draws"])
            record["payload"]["draws"] = [ruled(draws) for draws in record["payload"]["draws"]]
            path.write_bytes(pickle.dumps(record))
    monkeypatch.setenv(POOL, str(tmp_path))
    verdict = Verdict(seeds=16, labels=tuple(f"ruled past, {index}" for index in range(references)),
                      powers=(1,) * references, library=False)
    with pytest.raises(GateFailure):
        _judged_pooled("ruled past", verdict)
    with pytest.raises(Inconclusive):
        _judged_pooled("ruled past", dataclasses.replace(verdict, defers_to="ruled past, conditioned"))


def test_a_judge_judges_a_tests_sites_from_its_map_tasks_records_alone(tmp_path, monkeypatch):
    """A sharded test's judge (POOL) judges the sites its map tasks' manifests name from their records,
    none of its body run (`judged_from_records`): a product on par passes and a bfloat16 one fails with the
    findings the body's own judge finds; a test whose body expects its site's failure runs its body; a pool
    missing one map task's draws, short of the first stage's seeds, or drawn at another commit is refused
    naming the record, never judged."""
    import map_judge
    from check1_judge import judged_from_records
    from check1_wire import DRAWS, POOL, RECORDS
    from map_judge import PoolRefused

    test = "tests/test_judged.py::test_judged"
    monkeypatch.setenv("PYTEST_CURRENT_TEST", f"{test} (call)")

    def halved(x, w):
        return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)

    def body(dew):
        assert_as_exact(dew, jnp.matmul, a_product_draw, "a product", seeds=16)

    def mapped(root, dew, shards, *, expecting: bool = False):
        """The test's body as each map task runs it, then its manifest written, as conftest writes it; a body
        `expecting` its site's failure says it decides the verdict itself (`judged_in_its_body`)."""
        for index, (start, stop) in enumerate(shards):
            monkeypatch.setenv(DRAWS, f"{start}:{stop}")
            monkeypatch.setenv(RECORDS, str(root / str(index)))
            if expecting:
                map_judge.judged_in_its_body("a product")
            body(dew)
            map_judge.manifested(test)
        monkeypatch.delenv(DRAWS)
        monkeypatch.delenv(RECORDS)

    def judged(root, judge):
        monkeypatch.setenv(POOL, str(root))
        try:
            return judge()
        finally:
            monkeypatch.delenv(POOL)

    mapped(tmp_path / "on par", jnp.matmul, [(0, 40), (40, 80)])
    assert judged(tmp_path / "on par", lambda: judged_from_records(test))
    mapped(tmp_path / "halved", halved, [(0, 40), (40, 80)])
    with pytest.raises(GateFailure) as from_records:
        judged(tmp_path / "halved", lambda: judged_from_records(test))
    with pytest.raises(GateFailure) as from_body:
        judged(tmp_path / "halved", lambda: body(halved))
    assert sorted(found(from_records.value)) == sorted(found(from_body.value))
    # A test no map task wrote a manifest of runs its body.
    assert not judged(tmp_path / "halved", lambda: judged_from_records("tests/test_judged.py::test_other"))
    # A body that raises on purpose, expecting its site's failure: undeclared, its judge decides from the
    # records and the failure leaves the judge (above, red where the body expects it); declared
    # (`judged_in_its_body`), its judge runs the body, which decides the failure it expects.

    def expecting_the_failure():
        with pytest.raises(GateFailure):
            body(halved)
        return True

    mapped(tmp_path / "expected", halved, [(0, 40), (40, 80)], expecting=True)
    assert not judged(tmp_path / "expected", lambda: judged_from_records(test))
    assert judged(tmp_path / "expected", expecting_the_failure)
    # One map task's draws missing, or the first stage's seeds short: refused, naming what the pool holds.
    for path in (tmp_path / "halved" / "1").glob("*.pkl"):
        if ".manifest." not in path.name:
            path.unlink()
    with pytest.raises(PoolRefused) as short:
        judged(tmp_path / "halved", lambda: judged_from_records(test))
    assert short.value.held == 40
    mapped(tmp_path / "few", jnp.matmul, [(0, 8)])
    with pytest.raises(PoolRefused) as few:
        judged(tmp_path / "few", lambda: judged_from_records(test))
    assert few.value.held == 8
    # A whole pool, drawn at another commit than its judge's: refused.
    monkeypatch.setattr(map_judge, "commit", lambda: "another")
    with pytest.raises(PoolRefused):
        judged(tmp_path / "on par", lambda: judged_from_records(test))


def test_a_map_task_past_a_sites_first_draw_runs_no_arm_again(monkeypatch, tmp_path):
    """A site's arms are held to be functions of their inputs once a site, each run again on its first draw
    (`reference_error._of_its_inputs`); a map task whose draws start past that draw runs each arm once a
    draw, where every task repeated its own first draw's arms (rows 7603, 7604: eight repeats a site at one
    draw a task, 190 s each on a sharded Mosaic site). Each run of the reference counted as it executes."""
    from check1_wire import DRAWS, RECORDS

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_judged.py::test_judged (call)")
    ran = []

    def reference(x, w):
        jax.debug.callback(lambda: ran.append(None))
        return jnp.matmul(x, w)

    def task(start: int, stop: int) -> int:
        ran.clear()
        monkeypatch.setenv(DRAWS, f"{start}:{stop}")
        monkeypatch.setenv(RECORDS, str(tmp_path / str(start)))
        assert_as_exact(jnp.matmul, reference, a_product_draw, "a product", seeds=16, truth_fn=jnp.matmul)
        return len(ran)

    first = task(0, 2)
    assert task(2, 4) < first


def test_a_later_stage_runs_no_arm_again():
    """A check's later stage draws past its site's first draw (`assert_moves`' second stage, as a staged
    check's, a sizing's later blocks and a null run's later runs do), so it runs each arm once a draw: the
    first-draw repeat, each arm held to its inputs, is the site's alone (row 10880: every driver but the
    site's own repeated its stage's first draw's arms by a default). Each run of the original counted as it
    executes; a change that moves nothing is drawn over both stages."""
    from reference_error import assert_moves

    from dew.parity_stages import staged_units

    ran = []

    def original(x, w):
        jax.debug.callback(lambda: ran.append(None))
        return jnp.matmul(x, w)

    with pytest.raises((AssertionError, GateFailure)):
        assert_moves(original, jnp.matmul, a_product_draw, "a change that moves nothing", seeds=16,
                     truth_fn=jnp.matmul)
    assert len(ran) == staged_units(16) + 1


def _two_class_pool(first: tuple[float, float], second: tuple[float, float], piece: int, seed: int,
                    *, late_fault: bool = False) -> list:
    """A one-leaf site's map tasks' records over (1 + REDRAW) x 32 seeds in pieces of `piece`, alternating
    between host classes "A" and "B": each draw's errors log-normal around a common size, Dew's `ratio`
    times the reference's, each arm's log error spread by `noise` (`first`, `second`: a class's (ratio,
    noise)). With `late_fault`, Dew's worst row on A's last piece's first draw ten units past its size,
    and the reference's on B's first piece's first draw: pooled, the two worst rows match; A's alone, its
    own reference's is one unit (row 15169's reviewer's case)."""
    import numpy as np

    from dew.parity import NO_ZERO_ROWS, _Draws
    from dew.parity_stages import REDRAW

    rng, pieces, at = np.random.default_rng(seed), [], 0
    for index in range((1 + REDRAW) * 32 // piece):
        host, (ratio, noise) = ("A", first) if index % 2 == 0 else ("B", second)
        base = np.log(rng.uniform(0.5, 2.0, size=(piece, 1)) * 1e-12)
        theirs = base + 2 * noise * rng.standard_normal((piece, 1))
        mine = base + 2 * (np.log(ratio) + noise * rng.standard_normal((piece, 1)))
        worst = np.stack([mine / 2 - 1.0, theirs / 2 - 1.0], axis=-1)
        count = (1 + REDRAW) * 32 // piece
        lasts = {"A": count - 1 - (count - 1) % 2, "B": 1}
        if late_fault and index == lasts[host]:
            worst[0, 0, 0 if host == "A" else 1] = np.log(10.0)
        draws = _Draws(["leaf"], mine, theirs, worst, [[NO_ZERO_ROWS] for _ in range(piece)],
                       np.ones((piece, 1), bool), (8,))
        pieces.append((at, at + piece, {"draws": [draws], "refused": None, "heavy": None, "host": host}))
        at += piece
    return pieces


def test_a_pool_of_two_host_classes_left_undecided_passes_where_each_class_passes_alone(monkeypatch):
    """A site's pool of map tasks on two host classes (CI pins no CPU), its check undecided over the pool
    (Inconclusive: one class's draws centred apart from the other's, its spread past the tail test's), is
    judged class by class over each class's own draws, and passes where each does (train 1598's decision
    step over a scanned context backbone, on par on an EPYC 7713 alone and on a 9684X alone), each class
    judged on every draw it holds: one with a fault on a later draw of its own, passing on its first
    stage's draws, fails (row 15169). A weighed check asks each class what it asks the pool
    (`still_undecided`): a leaf the unweighted check passed leaves no class undecided, one it left undecided
    does, and a leaf a class finds over fails it whichever it is (row 21456). A pool the check decides over
    (GateFailure) stays a failure, no class judged for it."""
    import check1_judge
    from check1_judge import Verdict, _by_class, _judged_pooled, _passes_alone, _pooled_draws, _verdicts

    from dew.parity import NO_ZERO_ROWS, Finding, _Draws, conditioned, still_undecided

    verdict = Verdict(seeds=32, labels=("two classes",), powers=(1,), library=False)

    def pooled(pieces):
        monkeypatch.setattr(check1_judge, "pooled_units", lambda label, units=None: pieces)
        monkeypatch.setattr(check1_judge, "pool_records", lambda label: pieces)
        drawn_for, refused = _pooled_draws("two classes", 1)
        return lambda: _verdicts(drawn_for, verdict, [], lambda: refused)

    undecided = _two_class_pool((0.912, 0.727), (1.369, 0.268), 16, 1348)
    with pytest.raises(Inconclusive):
        pooled(undecided)()
    classes = _by_class("two classes", 1, undecided)
    assert sorted(classes) == ["A", "B"]
    assert all(_passes_alone(host, drawn, held, verdict, None) for host, (drawn, held) in classes.items())
    _judged_pooled("two classes", verdict)

    # A class judged alone reads every draw it holds (row 15169, its reviewer's case): Dew's worst row on a
    # late draw of A's ten units past its size, the reference's there one, beside a reference row of ten on
    # B. A's first stage's 32 draws pass by themselves; its 80 fail.
    late = _two_class_pool((1.0, 0.1), (1.0, 0.1), 16, 7, late_fault=True)
    drawn, held = _by_class("two classes", 1, late)["A"]
    _verdicts(drawn, dataclasses.replace(verdict, labels=("A's first stage",)), [], lambda: None)
    assert held == 80 and not _passes_alone("A", drawn, held, verdict, None)

    def weighed(spread: float, over: float = 0.0) -> list:
        """The undecided pool's leaf, `['decay']`, beside a leaf `['fn']` of log errors `spread` wide, Dew's
        `over` past the reference's."""
        rng, pieces = np.random.default_rng(21456), []
        for start, stop, payload in undecided:
            (draws,), count = payload["draws"], stop - start
            mine, theirs = rng.standard_normal((2, count, 1)) * spread
            both = _Draws(["['decay']", "['fn']"], np.hstack([draws.mine, mine + over]),
                          np.hstack([draws.theirs, theirs]),
                          np.concatenate([draws.worst, np.zeros((count, 1, 2))], axis=1),
                          [[NO_ZERO_ROWS] * 2 for _ in range(count)], np.ones((count, 2), bool), (8, 8))
            pieces.append((start, stop, {**payload, "draws": [both]}))
        return pieces

    def asking(leaf: str):
        left = [Finding(f"two classes{leaf}", "inconclusive", 0.1, f"{leaf}: undecided")]
        return functools.partial(still_undecided, left, "two classes")

    label = conditioned("two classes")
    deciding, wide = dataclasses.replace(verdict, labels=(label,)), weighed(6.0)
    pooled(wide)
    with pytest.raises(Inconclusive):
        _judged_pooled(label, deciding)
    _judged_pooled(label, deciding, asking("['decay']"))
    with pytest.raises(Inconclusive) as left:
        _judged_pooled(label, deciding, asking("['fn']"))
    assert [finding.leaf for finding in left.value.findings] == [f"{label}['fn']"]
    for host, (drawn, held) in _by_class(label, 1, weighed(0.1, over=2 * np.log(3))).items():
        assert not _passes_alone(host, drawn, held, deciding, None, asking("['decay']"))

    over = _two_class_pool((1.444, 0.206), (1.221, 0.639), 8, 870)
    with pytest.raises(GateFailure) as decided:
        pooled(over)()
    assert not isinstance(decided.value, Inconclusive)
    with pytest.raises(GateFailure):
        _judged_pooled("two classes", verdict)


def test_map_tasks_moved_onto_the_fusions_pool_whatever_words_their_refusals_took(monkeypatch):
    """Map tasks whose arms XLA:CPU moved onto YNNPACK's fusions ran in one mode, whatever words each
    host's refusal took: their draws pool, the refusal one of theirs. A pool of tasks moved and tasks not is
    refused (`PoolRefused`)."""
    import check1_judge
    from check1_judge import PoolRefused, _pooled_draws

    monkeypatch.setattr(check1_judge, "SWITCHED", [])
    pieces = _two_class_pool((1.0, 0.1), (1.0, 0.1), 16, 7)

    def refusing(refusal):
        return [(start, stop, {**payload, "refused": refusal(payload["host"])})
                for start, stop, payload in pieces]

    _, refused = _pooled_draws("worded apart", 1, refusing(lambda host: f"XLA:CPU refused it on {host}"))
    assert refused in {"XLA:CPU refused it on A", "XLA:CPU refused it on B"}
    with pytest.raises(PoolRefused):
        _pooled_draws("moved and not", 1, refusing(lambda host: None if host == "A" else "refused"))
