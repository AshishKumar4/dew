"""dew.parity's check 1 over a library's own draws: `seeds_for` declares a site's seeds and `judge` judges
them, each draw ours, the reference's and the float64 truth's."""

import numpy as np
import pytest

from dew import parity


def rounded(factor: float = 1.0):
    """`draw(seed)`: 256 float64 values, the reference's and ours each off them by its own normal error of
    1e-6, ours `factor` times larger, both held in float32."""
    def draw(seed: int):
        rng = np.random.default_rng([1305, seed])
        truth = rng.standard_normal(256)
        ours = (truth + factor * 1e-6 * rng.standard_normal(256)).astype(np.float32)
        theirs = (truth + 1e-6 * rng.standard_normal(256)).astype(np.float32)
        return {"x": ours}, {"x": theirs}, {"x": truth}
    return draw


def test_an_equally_exact_arm_passes_at_its_declared_seeds_and_one_three_times_off_fails():
    """An arm as far from float64 as the reference passes check 1 at the count `seeds_for` declares, and
    one three times as far fails it."""
    seeds = parity.seeds_for(rounded(), "equally exact")
    parity.judge(rounded(), seeds, "equally exact")
    with pytest.raises(parity.GateFailure) as direct:
        parity.judge(rounded(3.0), seeds, "three times off")

    # The same live callable can change sides. A second read of a seed consumes a spent input.
    def sample(seed):
        near, ref, truth = rounded()(seed)
        far, _, _ = rounded(3.0)(seed)
        return (iter((near,)), iter((ref,)), iter((far,))), truth

    close, reference, far = (lambda *arms, i=i: next(arms[i]) for i in range(3))
    compare = parity.comparisons(sample, seeds, "three times off")
    compare(close, reference)
    compare(reference, far)
    with pytest.raises(parity.GateFailure) as reused:
        compare(far, reference)
    assert [(f.rule, f.measure) for f in reused.value.findings] == [
        (f.rule, f.measure) for f in direct.value.findings]


def test_a_value_not_finite_on_the_last_draw_a_site_evaluates_fails_it():
    """A clean site stops at its first look. A NaN on the last evaluated seed fails it, including
    a seed beyond that look when the judge receives a larger pool of draws."""
    from dew.parity_stages import looks

    declared = 256
    first = looks(declared)[0]
    drawn = []

    def draw(seed: int, planted: int | None):
        drawn.append(seed)
        ours, theirs, truth = rounded()(seed)
        if seed == planted:
            ours = {"x": ours["x"].copy()}
            ours["x"][3] = np.nan
        return ours, theirs, truth

    parity.judge(lambda seed: draw(seed, None), declared, "clean")
    assert max(drawn) == first - 1
    with pytest.raises(parity.GateFailure) as failed:
        parity.judge(lambda seed: draw(seed, first - 1), declared, "planted")
    assert {finding.rule for finding in failed.value.findings} == {"not finite"}
    for planted, rules in ((None, set()), (100, {"not finite"})):
        pool = parity._drawn_over(lambda seed, planted=planted: draw(seed, planted), examples=False)(0, 128)
        ((over, unresolved),), look, _ = parity.staged_site([pool.between], declared, ["pooled"], [1],
                                                            evaluated=128)
        assert (look, {finding.rule for finding in over}, unresolved) == (first, rules, [])


def _scalars(mine, theirs, worst=None, finite=None) -> parity._Draws:
    """A site's draws of one scalar leaf: Dew's and the reference's log squared errors a seed, each seed's
    worst rows' (`worst`, `[seed, 1, 2]`) and whether its value is finite, none failing where not given."""
    mine, theirs = np.asarray(mine, float)[:, None], np.asarray(theirs, float)[:, None]
    count = len(mine)
    return parity._Draws(["/x"], mine, theirs, np.zeros((count, 1, 2)) if worst is None else worst,
                         [[parity.NO_ZERO_ROWS] for _ in range(count)],
                         np.ones((count, 1), bool) if finite is None else finite, (1,))


def _stopped(draws: parity._Draws, seeds: int, **options) -> tuple[int, set[str], set[str]]:
    """Where check 1 stops a site of `seeds` declared seeds over `draws`, its over findings' rules and its
    unresolved ones'."""
    ((over, unresolved),), look, _ = parity.staged_site([draws.between], seeds, ["site"], [1], **options)
    return look, {finding.rule for finding in over}, {finding.rule for finding in unresolved}


def test_a_judgements_stages_line_names_what_each_look_left_undecided(tmp_path, monkeypatch):
    """The stages log preserves each leaf finding through the final decision, even when
    a second look resolves the uncertainty of the first."""
    import json

    from check1_judge import STAGES_LOG, Verdict, _verdicts

    log = tmp_path / "stages.jsonl"
    monkeypatch.setenv(STAGES_LOG, str(log))
    rng = np.random.default_rng(15409)
    draws = _scalars(rng.standard_normal(640), rng.standard_normal(640))
    _verdicts(lambda index: draws.between, Verdict(128, ("site",), (1,), library=False), [], lambda: None)
    [entry] = [json.loads(line) for line in log.read_text().splitlines()]
    assert entry["look"] == 128
    assert [(each["look"], [(finding["leaf"], finding["rule"]) for finding in each["findings"]])
            for each in entry["looks"]] == [(64, [("site/x", "inconclusive")]), (128, [])]


def test_no_seed_past_a_look_passes_a_look_its_own_seeds_refuse():
    """Later seeds cannot pass a failing look. Hold the worst row on a site whose first
    64 seeds miss, and reject a site whose reference is exact only up to its first look."""
    rng = np.random.default_rng(15409)
    errors = rng.standard_normal(320)
    worst = np.zeros((320, 1, 2))
    worst[:64, 0, 0], worst[64:, 0, 1] = np.log(1e3), np.log(1e6)
    grown = np.concatenate([errors[:64], errors[64:] + 2 * np.log(10)])
    assert _stopped(_scalars(grown, errors, worst), 64, evaluated=320) == (320, {"pooled"}, set())
    exact_first = np.concatenate([np.full(64, -np.inf), np.zeros(576)])
    assert _stopped(_scalars(np.full(640, np.log(9)), exact_first), 128, evaluated=128) == (
        128, {"pooled"}, set())


def test_a_looks_interval_holds_errors_float64_scales_into_its_subnormals():
    """Bootstrap samples omitting the first seed must retain the larger ratio in the remaining
    log errors. Scaling into float64 subnormals would incorrectly round it to one."""
    mine, theirs = np.full(640, -744.06), np.full(640, -2 * np.log(1.4) - 745.10)
    mine[0], theirs[0] = 0.0, -2 * np.log(1.4)
    from dew.parity_stages import looks

    look, over, unresolved = _stopped(_scalars(mine, theirs), 128)
    assert look > looks(128)[0], (look, over, unresolved)


def test_each_leafs_interval_read_beside_every_others_is_its_own_bootstraps():
    """The one stream every leaf and reference is resampled by gives each the interval of its own seeds
    resampled alone, summed by their logs: errors alike, heavy-tailed, exact on some seeds or past float64's
    range apart, against a reference, against it the other way round and over half the seeds, at a count of
    seeds one chunk of the stream holds and at one it does not."""
    from reference_error import assert_rows_near
    from scipy.special import logsumexp

    tails = (parity.LOWER_TAIL, parity.UPPER_TAIL)
    for count in (24, 700):
        rng = np.random.default_rng(count)
        shared = rng.standard_normal((count, 4)) * [0.1, 6.0, 1.0, 1.0]
        mine, theirs = (shared + rng.standard_normal((count, 4)) for _ in range(2))
        mine[::3, 2] = theirs[::3, 2] = -np.inf
        mine[1, 3] = theirs[1, 3] = 900.0
        parts = [(mine, theirs), (theirs, mine), (mine[:count // 2], theirs[:count // 2])]
        for (ours, other), found in zip(parts, parity._shared_intervals(parts, tails, parity.BOOTSTRAP),
                                        strict=True):
            picks = np.random.default_rng(0).integers(0, len(ours), (parity.BOOTSTRAP, len(ours)))
            alone = [np.quantile(np.exp((logsumexp(ours[picks, leaf], axis=1)
                                         - logsumexp(other[picks, leaf], axis=1)) / 2),
                                 (tails[0], 1 - tails[1])) for leaf in range(4)]
            assert_rows_near([each[1:] for each in found], alone, f"{len(ours)} of {count} seeds",
                             scaled=1e-12)


def test_an_infinite_value_fails_a_look_not_finite_with_no_ratio_read():
    """A nonfinite leaf fails before its interval can subtract infinity from infinity."""
    errors = np.random.default_rng(10).standard_normal(640)
    mine, finite = errors.copy(), np.ones((640, 1), bool)
    mine[10], finite[10] = np.inf, False
    assert _stopped(_scalars(mine, errors, finite=finite), 128) == (64, {"not finite"}, set())


def test_a_host_class_judged_alone_takes_no_typical_draws_pass():
    """A typical draw cannot pass an unresolved pooled ratio for a host class judged alone."""
    mine, theirs = np.zeros(64), np.zeros(64)
    theirs[0], mine[0] = 30.0, 30.0 + 2 * np.log(6)
    assert _stopped(_scalars(mine, theirs), 64, at=(64,)) == (64, set(), {"inconclusive"})


def _drawn_leaf(rng, shape: tuple[int, ...], kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A float64 truth of `kind` and an arm's value near it, in the arm's own format."""
    if kind == "integers":
        truth = rng.integers(-2 ** 62, 2 ** 62, shape)
        return truth, truth + rng.integers(0, 2, shape)
    if kind == "booleans":
        truth = rng.integers(0, 2, shape).astype(bool)
        return truth, truth ^ (rng.random(shape) < 0.1)
    truth = np.asarray(rng.normal(size=shape) * 10.0 ** rng.uniform(-9, 6, shape))
    if kind == "complex":
        truth = np.asarray(truth + 1j * rng.normal(size=shape))
        return truth, np.asarray(truth * (1 + 1e-7 * rng.normal(size=shape)), np.complex64)
    if kind == "zeros":
        truth = np.zeros(shape)
    elif kind == "subnormals":
        truth = np.asarray(truth * 1e-310)
    arm = np.asarray(truth * (1 + 1e-7 * rng.normal(size=shape)),
                     np.float32 if kind == "narrow" else np.float64)
    if kind in ("infinite", "unknown") and arm.size:
        arm.flat[rng.integers(arm.size)] = np.inf if kind == "infinite" else np.nan
    return truth, np.asfortranarray(arm).reshape(shape, order="F") if kind == "strided" else arm


def test_a_leaf_is_read_among_others_of_its_shape_as_it_is_alone():
    """The judge's evidence on a leaf (`parity.leaf_summaries`) is its own to the bit, whatever it is read
    beside: leaves of one shape and format are read in one array (`parity_rows._Stack`), so a statistic taken
    over more than a leaf's own values would mix them. Over every kind of value a leaf holds, a scalar beside
    one-element vectors, and rows and leaves on both sides of the blocks NumPy sums pairwise by."""
    rng = np.random.default_rng(0)
    kinds = ("narrow", "narrow", "wide", "strided", "zeros", "subnormals", "infinite", "unknown", "complex",
             "integers", "booleans")
    shapes = ((), (1,), (1, 1), (0,), (3, 0), (7,), (9,), (129,), (4, 8), (3, 129), (2, 3, 17), (150, 150))
    leaves = [(kind, shape, *_drawn_leaf(rng, shape, kind)) for _ in range(4) for shape in shapes
              for kind in kinds]
    truths, arms = ([leaf[side] for leaf in leaves] for side in (2, 3))
    terms = [np.abs(np.asarray(truth, np.complex128)) + rng.random(np.shape(truth)) for truth in truths]
    for sized in (None, terms):
        together = parity.leaf_summaries(arms, truths, sized)
        for at, (kind, shape, truth, arm) in enumerate(leaves):
            (alone,) = parity.leaf_summaries([arm], [truth], None if sized is None else [sized[at]])
            if alone is None:
                assert together[at] is None, (kind, shape)
                continue
            for name, value in vars(alone).items():
                beside = getattr(together[at], name)
                assert type(beside) is type(value), (kind, shape, name)
                assert np.asarray(beside).tobytes() == np.asarray(value).tobytes(), (kind, shape, name)
