"""A packed read's rows dealt among a step's row shards by their attention work (`dew.data.WorkBalance`)."""

import base64
import collections
import contextlib
import dataclasses
import functools
import itertools
import json
from pathlib import Path

import grain.python as pygrain
import jax
import numpy as np
import pytest

from dew.batch import EXAMPLES_CONSUMED, VALID_ROWS
from dew.data import Loading, Memory, WorkBalance
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline, Rejected
from dew.data.sources import Files

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def rows(count: int, lengths=None) -> list[dict]:
    """`count` rows of 8 tokens, row `i` one document of `lengths[i]` of them (`i % 8 + 1` where None), the
    rest padding: its work that length squared."""
    held = [index % 8 + 1 for index in range(count)] if lengths is None else [int(each) for each in lengths]
    return [{"index": np.asarray(index), "text": np.ones(8, np.int32),
             "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}
            for index, length in enumerate(held)]


def assert_strata(step: list[int], length, shards: int = 1) -> None:
    """`step`, the rows (by index) of a step a share's balanced read gave over `shards` row shards (each its
    consecutive rows), of rows whose work grows with `length(index)`: each place on a shard holds a stratum
    of like work, the step's `shards` rows of that rank (one shard: the step's rows given by rank)."""
    works, places = sorted(map(length, step)), len(step) // shards
    # Rows of like work are one stratum whichever of them a shard holds: compared by their work.
    assert all(sorted(length(step[shard * places + at]) for shard in range(shards))
               == works[at * shards:(at + 1) * shards] for at in range(places)), (step, shards)


def assert_dealt(given: list[list[int]], length, steps: int, shards: int = 1) -> None:
    """`given`, the rows (by index) of each step a share's balanced read gave over `shards` row shards, its
    windows of `steps` steps whole, of rows whose work grows with `length(index)`: each step takes one
    contiguous `batch`-sized block of like-ranked rows in its window, and its places across shards hold
    contiguous strata of like work (`assert_strata`, row 18905)."""
    for start in range(0, len(given), steps):
        window = given[start:start + steps]
        batch = len(window[0])
        whole = sorted((index for step in window for index in step), key=lambda index: (length(index), index))
        blocks = {frozenset(whole[at:at + batch]) for at in range(0, len(whole), batch)}
        assert {frozenset(step) for step in window} == blocks, (window, blocks)
        for step in window:
            assert_strata(step, length, shards)


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balanced_read_resumed_from_any_of_its_saved_states_gives_the_batches_it_would_have(read):
    """A read batched with a balance, saved after any of its batches, inside a balance window or at its end,
    and resumed from that state, gives the batches the uninterrupted read gives after it: a streamed read
    from the window's start, the rows given of it and the window's count (`dew.data.balance`), an indexed
    one from its place in the order."""
    data = compile(Memory(rows(40)).batch(4, balance=WorkBalance(steps=3)), read=read, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        whole = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 9)]
    for at in range(1, 8):
        with contextlib.closing(data.train(DataPartition())) as saving:
            given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(saving, at)]
            assert given == whole[:at], (read, at)
            state = saving.get_state()
        with contextlib.closing(data.train(DataPartition())) as resumed:
            resumed.set_state(state)
            assert [np.asarray(batch["index"]).tolist() for batch in itertools.islice(resumed, 9 - at)] == (
                whole[at:]), (read, at)


class Rowed:
    """A line's record made as `rows` makes a row: its index and one document of its `length` tokens."""

    def __call__(self, line: dict) -> dict:
        length = int(line["length"])
        return {"index": np.asarray(line["index"]), "text": np.ones(8, np.int32),
                "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}


def test_a_window_shuffled_balanced_line_read_resumes_from_any_saved_state_as_both_windows_stood(tmp_path):
    """A line file's records, which a streamed read serves by index, shuffled 6 at a time and batched with
    a balance that reads its windows whole, both windows on one cursor (`dew.data.ordering.Windowed`):
    saved after any of its first 12 batches (its 40 records' pass and into the next), each window part way
    or at its end, and resumed, the read gives the batches the uninterrupted read gives after it."""
    lines = tmp_path / "rows.jsonl"
    lines.write_text("".join(json.dumps({"index": index, "length": (index * 5) % 8 + 1}) + "\n"
                             for index in range(40)))
    chain = Pipeline(Files(str(lines), format="jsonl")).map(Rowed()).shuffle(5, window=6).batch(
        4, balance=WorkBalance(steps=2))
    data = compile(chain, read="streamed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        whole = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 12)]
    assert set(itertools.chain(*whole)) == set(range(40))
    for at in range(1, len(whole)):
        with contextlib.closing(data.train(DataPartition())) as saving:
            given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(saving, at)]
            assert given == whole[:at], at
            state = saving.get_state()
        with contextlib.closing(data.train(DataPartition())) as resumed:
            resumed.set_state(state)
            rest = itertools.islice(resumed, len(whole) - at)
            assert [np.asarray(batch["index"]).tolist() for batch in rest] == whole[at:], at


def earlier(state: bytes) -> bytes:
    """`state`, a read's saved position (JSON), its balance's window position (`dew.data.ordering.Windowed`'s,
    Grain's window shuffle's keys) as the balance's own iterator saved it before that cursor: where its
    parent stood at its window's start, its count and the rows given of it (a position inside a window, as
    that iterator saved a window's end as the next one's start). Refused where it holds no such position."""
    found = []

    def converted(value):
        if isinstance(value, dict):
            if set(value) == {"parent_window_start_state", "window_index", "pos_in_window"}:
                found.append(value)
                return {"parent": value["parent_window_start_state"], "window": value["window_index"],
                        "given": value["pos_in_window"]}
            return {name: converted(held) for name, held in value.items()}
        if isinstance(value, list):
            return [converted(held) for held in value]
        return value

    made = json.dumps(converted(json.loads(state))).encode()
    assert len(found) == 1, found
    return made


def test_a_streamed_balance_resumes_a_position_its_own_iterator_saved_before_its_window_cursor():
    """A streamed balanced read saved inside a window as its balance's own iterator saved it (`parent`,
    `window`, `given`, row 17071) resumes into the batches the uninterrupted read gives after it."""
    data = compile(Memory(rows(40)).batch(4, balance=WorkBalance(steps=3)), read="streamed",
                   loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        whole = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 9)]
    for at in (1, 2, 4, 5, 7, 8):
        with contextlib.closing(data.train(DataPartition())) as saving:
            given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(saving, at)]
            assert given == whole[:at], at
            state = earlier(saving.get_state())
        with contextlib.closing(data.train(DataPartition())) as resumed:
            resumed.set_state(state)
            assert [np.asarray(batch["index"]).tolist() for batch in itertools.islice(resumed, 9 - at)] == (
                whole[at:]), at


def laid(row: dict) -> dict:
    """`row` as a laid row of a coordinated batch reads: its documents in its `Coordinates`
    (`text_coordinates`, a row of them), its flat segment ids gone."""
    from dew.layout import coordinates

    segments = np.asarray(row["text_segment_ids"])[None]
    positions = np.where(segments > 0, np.arange(segments.shape[1]), 0).astype(np.int32)
    built = coordinates(segments=segments, positions=positions, max_segments=8, right_padded=True, xp=np)
    rest = {name: value for name, value in row.items() if name != "text_segment_ids"}
    return {**rest, "text_coordinates": jax.tree.map(lambda leaf: leaf[0], built)}


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balance_reads_a_laid_rows_documents_as_it_reads_a_flat_rows(read):
    """Rows laid out as a coordinated batch holds them (`text_coordinates`, as a prepared packed read's are
    rebatched) are balanced by the work their documents hold, as the same rows with flat segment ids are
    (`row_work` through `dew.layout.token_layout`): one order, each row once over whole balance windows, and
    a laid read saved part way resumes into the rest of it."""
    flat = rows(40, [(index * 5) % 8 + 1 for index in range(40)])

    def read_of(records):
        chain = Memory(records).batch(4, balance=WorkBalance(steps=3))
        return compile(chain, read=read, loading=READ)

    def given(stream, count):
        return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, count)]

    orders = []
    for records in (flat, [laid(row) for row in flat]):
        with contextlib.closing(read_of(records).train(DataPartition())) as stream:
            orders.append(given(stream, 9))
    assert orders[0] == orders[1], orders
    assert sorted(itertools.chain(*orders[1])) == list(range(36))
    with contextlib.closing(read_of([laid(row) for row in flat]).train(DataPartition())) as saving:
        assert given(saving, 4) == orders[1][:4]
        state = saving.get_state()
    with contextlib.closing(read_of([laid(row) for row in flat]).train(DataPartition())) as resumed:
        resumed.set_state(state)
        assert given(resumed, 5) == orders[1][4:]


def assert_microbatched(given: list[list[int]], lengths, mesh) -> None:
    """`given`, the rows (by index) of each step a balanced read gave over `mesh`'s row shards, each step
    placed on the devices as a step takes its batch and cut into microbatches as a step cuts it
    (`dew.training.distributed.microbatch`): at every split the devices' rows allow, each microbatch holds
    rows of like work on every device, the same strata of its step's ranked rows."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import batch_axes
    from dew.training.distributed import microbatch

    shards = mesh.devices.size
    sharding = NamedSharding(mesh, PartitionSpec(batch_axes(mesh)))
    for step in given:
        places = len(step) // shards
        ranked = sorted(step, key=lambda index: (lengths[index], index))
        stratum = {index: at // shards for at, index in enumerate(ranked)}
        placed = {"index": jax.make_array_from_process_local_data(sharding, np.asarray(step, np.int32))}
        for split in (split for split in range(1, places + 1) if places % split == 0):
            # The microbatch over the devices as the step's rows are, each device its block of them.
            cut = jax.jit(functools.partial(microbatch, split=split), out_shardings={"index": sharding})
            for part in range(split):
                held = [sorted(stratum[int(index)] for index in np.asarray(shard.data))
                        for shard in cut(placed, part)["index"].addressable_shards]
                assert len(held) == shards and all(each == held[0] for each in held), (step, split, part)


def row_mesh():
    """A mesh of the run's row shards: four devices where it has them, two GPUs on a pair's node."""
    from jax.sharding import AxisType

    shards = min(4, jax.device_count())
    return jax.make_mesh((shards,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:shards])


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balanced_batch_holds_like_work_in_each_microbatch_on_every_device_at_any_split(read):
    """A read batched with a balance, which names no split, read on a mesh of the run's row shards as a
    trainer reads it (its partition the mesh's, `DataPartition.of`): each microbatch of each step holds rows
    of like work on every device at every split (`assert_microbatched`); each window's steps hold like work
    (`assert_dealt`), whether the read reads its rows by index or as a stream."""
    mesh = row_mesh()
    shards = mesh.devices.size
    lengths = np.random.default_rng(3).integers(1, 9, 64)
    partition = DataPartition.of(mesh)
    assert (partition.count, partition.row_multiple) == (1, shards), partition
    data = compile(Memory(rows(64, lengths)).batch(16, balance=WorkBalance(steps=2)), read=read, loading=READ)
    with contextlib.closing(data.train(partition)) as stream:
        given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]
    assert_dealt(given, lambda index: lengths[index], steps=2, shards=shards)
    assert_microbatched(given, lengths, mesh)

    # Row 18905: contiguous-stratum dealing bounds max-vs-mean attention work across 8 ranks (`batch==shards`,
    # 1 row per rank), while keeping identical per-step row sets across `(shares, shards)` layouts.
    from dew.data.balance import balanced_order

    skewed = [(1 + (index % 16)) ** 2 for index in range(64)]
    bal8 = WorkBalance(steps=8, seed=7)
    order_8 = balanced_order(skewed, 8, bal8, 0, shares=1, shards=8)
    order_1 = balanced_order(skewed, 8, bal8, 0, shares=1, shards=1)
    order_2x4 = balanced_order(skewed, 8, bal8, 0, shares=2, shards=4)
    ratios, max_works, mean_works = [], [], []
    for step_idx in range(8):
        s8 = order_8[step_idx * 8:(step_idx + 1) * 8]
        s1 = order_1[step_idx * 8:(step_idx + 1) * 8]
        s24 = order_2x4[step_idx * 8:(step_idx + 1) * 8]
        assert set(s8) == set(s1) == set(s24), (step_idx, s8, s1, s24)
        step_works = [skewed[place] for place in s8]
        step_max = max(step_works)
        step_mean = sum(step_works) / len(step_works)
        max_works.append(step_max)
        mean_works.append(step_mean)
        ratios.append(step_max / step_mean)
    # Contiguous strata eliminate cross-rank stragglers across the window (`~1.09x` weighted vs `2.65x`
    # interleaved); the lightest bucket `[1,1,1,1,4,4,4,4]` has unavoidable discrete ratio `4 / 2.5 = 1.6`.
    ordered = sorted(ratios)
    assert sum(max_works) / sum(mean_works) <= 1.15, (max_works, mean_works)
    assert ordered[-2] <= 1.30 and ordered[-1] <= 1.65, ratios


@pytest.mark.mesh(devices=2)
def test_a_ramped_balanced_batch_holds_like_work_in_each_microbatch_of_every_step_on_every_device():
    """A balanced global order ramped from 8 records a step to its batch of 16 (`Ramp`), read on a mesh of
    the run's row shards as a trainer reads it: each step the ramp takes, of 8 rows or 16, holds like work in
    each microbatch on every device at every split (`assert_microbatched`; row 17113: the balance dealt the
    16-row batch over the devices, and an 8-row step took its first half, the first devices' places)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    mesh = row_mesh()
    lengths = np.random.default_rng(4).integers(1, 9, 64)
    data = compile(Memory(rows(64, lengths)).batch(16, balance=WorkBalance(steps=2)), read="memory",
                   loading=READ)
    train = ramped(data, Ramp(start=8, increment=8, samples=16)).train
    with contextlib.closing(train(DataPartition.of(mesh))) as stream:
        given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]
    assert [len(step) for step in given] == [8, 8, 16, 16], given
    assert_microbatched(given, lengths, mesh)


def test_a_balanced_read_bounded_in_examples_counts_each_once_its_every_row_is_given():
    """A read bounded in examples whose concatenating pack lays documents across rows, its batch balanced:
    by each batch it gives, it has consumed no document whose every row it has not given
    (`dew.data.completion`), and it consumes each once."""
    lengths = [3, 9, 5, 12, 2, 7, 11, 4, 6, 10, 8, 1, 5, 9, 3, 33]
    documents = [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(lengths)]
    chain = Pipeline(Memory(documents)).pack(4, fields=("id",), policy="concat")
    data = compile(chain.batch(4, balance=WorkBalance(steps=2)), read="streamed", loading=READ,
                   examples=len(lengths))
    delivered, consumed = collections.Counter(), 0
    with contextlib.closing(data.train(DataPartition())) as stream:
        for batch in stream:
            tokens = np.asarray(batch["id"]).reshape(-1)
            delivered.update(int(identity) for identity in tokens[tokens > 0])
            consumed += int(np.sum(batch[EXAMPLES_CONSUMED]))
            whole = sum(delivered[index + 1] == length for index, length in enumerate(lengths))
            assert consumed <= whole, (delivered, consumed, whole)
    assert consumed == len(lengths), consumed


def test_a_balanced_global_order_holds_each_steps_rows_at_any_count_of_readers():
    """A global order batched with a balance is balanced whole before its readers cut it
    (`WorkBalancedRows`): each step holds one set of rows whether one reader reads it or two, over one row
    shard each or more, so a run saved on two readers resumes on one training the steps it would have."""
    # Lengths of no order of the rows', so no reader's share ranks its rows as the whole order ranks them.
    lengths = np.random.default_rng(1).integers(1, 9, 32)
    data = compile(Memory(rows(32, lengths)).batch(4, balance=WorkBalance(steps=2)), read="indexed",
                   loading=READ)

    def steps(partition: DataPartition) -> list[list[int]]:
        with contextlib.closing(data.train(partition)) as stream:
            return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 8)]

    whole = [sorted(step) for step in steps(DataPartition())]
    assert [sorted(step) for step in steps(DataPartition(row_multiple=4))] == whole
    for shards in (1, 2):
        first, second = (steps(DataPartition(index, 2, row_multiple=shards)) for index in (0, 1))
        assert [sorted(left + right) for left, right in zip(first, second, strict=True)] == whole, shards


def _legacy_cursor(raw_bytes: bytes) -> bytes:
    """Rewrite `rules.balance` from `WorkBalance.DEALING` to `WorkBalance.LEGACY_DEALING` across a
    cursor's plans (including an encoded `StepPhases` child position)."""
    from dew import _position

    def rewrite(value):
        if isinstance(value, dict):
            if _position.STEP_PHASES in value and isinstance(value[_position.STEP_PHASES], dict):
                phased = dict(value[_position.STEP_PHASES])
                pos = phased.get("position")
                if isinstance(pos, str) and phased.get("encoded"):
                    phased["position"] = base64.b64encode(_legacy_cursor(base64.b64decode(pos))).decode()
                return {**value, _position.STEP_PHASES: phased}
            rules = value.get("rules")
            if isinstance(rules, dict) and rules.get("balance") == WorkBalance.DEALING:
                value = {**value, "rules": {**rules, "balance": WorkBalance.LEGACY_DEALING}}
            return {name: rewrite(held) for name, held in value.items()}
        if isinstance(value, list):
            return [rewrite(held) for held in value]
        return value

    return json.dumps(rewrite(json.loads(raw_bytes))).encode()


def test_a_phase_continuing_a_balanced_corpus_trains_each_of_its_rows_once():
    """Two phases of one corpus read in one global order and batched with a balance, the first ending inside
    a balance window: the second continues the corpus past the rows the first trained as the balance dealt
    them (`compile._drawn_order`), so no row trains twice — both for fresh contiguous dealing and for
    indexed `Phases` resumed mid-window from a legacy `row-shard-strata` checkpoint before the boundary
    (row 19267), and restarted past the boundary from that run's position (row 19276)."""
    from dew import _position
    from dew.data.pipeline import Phases

    phased = [Pipeline(Memory(rows(64)), name="docs").repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), (3, None))).batch(4, balance=WorkBalance(steps=2)),
                   read="memory", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        trained = [index for batch in itertools.islice(stream, 8)
                   for index in np.asarray(batch["index"]).tolist()]
    assert len(trained) == len(set(trained)) == 32, trained

    # Indexed phased run resumed mid-window from a legacy checkpoint before a corpus-sharing boundary:
    # phase 0 must keep replaying legacy dealing after `PhasedStream.set_state`, and phase 1's `_drawn_order`
    # must exclude phase 0's legacy draws rather than contiguous draws so all 32 trained rows stay unique.
    indexed = compile(Pipeline(Phases(tuple(phased), (3, None))).batch(4, balance=WorkBalance(steps=2)),
                      read="indexed", seed=0, loading=READ)
    with contextlib.closing(indexed.train(DataPartition())) as fresh:
        fresh_p0 = [np.asarray(b["index"]).tolist() for b in itertools.islice(fresh, 3)]
    with contextlib.closing(indexed.train(DataPartition())) as leg:
        leg.set_state(_legacy_cursor(leg.get_state()))
        first_batch = [np.asarray(next(leg)["index"]).tolist()]
        mid_p0 = leg.get_state()
        leg_rest = [np.asarray(b["index"]).tolist() for b in itertools.islice(leg, 7)]
    leg_all = first_batch + leg_rest
    assert leg_all[:3] != fresh_p0
    leg_flat = [idx for step in leg_all for idx in step]
    assert len(leg_flat) == len(set(leg_flat)) == 32, leg_flat

    with contextlib.closing(indexed.train(DataPartition())) as resumed:
        resumed.set_state(mid_p0)
        got_before_p1 = [np.asarray(b["index"]).tolist() for b in itertools.islice(resumed, 3)]
        mid_p1 = resumed.get_state()
        got_after_p1 = [np.asarray(b["index"]).tolist() for b in itertools.islice(resumed, 4)]
    assert got_before_p1 + got_after_p1 == leg_rest
    mid_p1_plans = json.loads(mid_p1)[_position.ENVELOPE]["plan"]["phases"]
    assert mid_p1_plans[0]["rules"]["balance"] == WorkBalance.LEGACY_DEALING
    assert mid_p1_plans[1]["rules"]["balance"] == WorkBalance.DEALING

    # Chained resume from mid-phase 1 across a different share count reproduces phase 1's exact steps.
    with (contextlib.closing(indexed.train(DataPartition(index=0, count=2))) as r0,
          contextlib.closing(indexed.train(DataPartition(index=1, count=2))) as r1):
        r0.set_state(mid_p1)
        r1.set_state(mid_p1)
        got_split = [
            sorted(np.asarray(b0["index"]).tolist() + np.asarray(b1["index"]).tolist())
            for b0, b1 in zip(itertools.islice(r0, 4), itertools.islice(r1, 4), strict=True)
        ]
        assert got_split == [sorted(step) for step in leg_rest[3:]]

    # A restart (`PhasedStream.restarted`, a relaxed resume's whose active phase changed) from the run's
    # position at the boundary, where the finished phase still stands current (`at`), or one step past it,
    # carries phase 0's saved plan in its cursor: phase 0 is ordered under its legacy dealing and phase 1
    # continues past the rows phase 0 trained as dealt, none of them again (row 19276).
    with contextlib.closing(indexed.train(DataPartition())) as bounded:
        bounded.set_state(mid_p0)
        list(itertools.islice(bounded, 2))
        at_boundary = bounded.get_state()
    for steps, saved in ((3, at_boundary), (4, mid_p1)):
        with contextlib.closing(indexed.train(DataPartition())) as again:
            cursor = again.restarted(steps, saved)
            assert json.loads(cursor)[_position.ENVELOPE]["plan"]["phases"][0]["rules"]["balance"] == (
                WorkBalance.LEGACY_DEALING)
            again.set_state(cursor)
            continued = {index for batch in itertools.islice(again, 4)
                         for index in np.asarray(batch["index"]).tolist()}
        assert continued.isdisjoint(index for step in leg_all[:3] for index in step), (steps, continued)


def kept(row: dict) -> bool:
    """Every record kept: a filter, which an elastic read's readers each run over its whole order."""
    return True


def texted(row: dict) -> dict:
    """A record of `length` tokens laid as one document of a row of 8 (`rows`), made by a map of it alone."""
    length = int(row["length"])
    return {"index": row["index"], "text": np.ones(8, np.int32),
            "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}


def test_an_elastic_balanced_read_reads_its_rows_work_past_the_maps_that_make_it():
    """An elastic read whose last steps are maps of each record alone that make the field its balance reads:
    the maps run before the rows' work is read, each step's rows dealt by that work (`assert_dealt`), and
    two readers' rows of a step are the step one reader reads."""
    records = [{"index": np.asarray(index), "length": np.asarray(index % 8 + 1)} for index in range(32)]
    # A filter makes the read one of a stream its readers each read whole (`Pipeline.elastic`); the map after
    # it runs on each reader's own rows unless the balance reads what it makes.
    chain = (Pipeline(Memory(records)).repeat().filter(kept).map(texted)
             .batch(4, balance=WorkBalance(steps=2)))

    def steps(partition: DataPartition) -> list[list[int]]:
        with contextlib.closing(compile(chain.elastic(), loading=READ).train(partition)) as stream:
            return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]

    read = steps(DataPartition())
    assert_dealt(read, lambda index: index % 8 + 1, steps=2)
    first, second = steps(DataPartition(0, 2)), steps(DataPartition(1, 2))
    assert [sorted(left + right) for left, right in zip(first, second, strict=True)] == [
        sorted(step) for step in read]


def test_a_position_saved_under_another_dealing_is_refused_naming_the_balance_rule():
    """A balanced read's position saved inside a window by a Dew that dealt its rows by another rule, whose
    plan named none (the dealing before `WorkBalance.DEALING`: each microbatch's rows a stratum of a split
    the read was given), is refused by this read naming the rule (`rules.balance`), not resumed into rows
    its window would now give in another order."""
    from dew.data.plan import PlanChanged

    data = compile(Memory(rows(40)).batch(4, balance=WorkBalance(steps=3)), read="streamed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as saving:
        assert len(list(itertools.islice(saving, 2))) == 2
        state = json.loads(saving.get_state())
    found = []

    def unruled(value):
        if isinstance(value, dict):
            rules = value.get("rules")
            if isinstance(rules, dict) and rules.get("balance") == WorkBalance.DEALING:
                found.append(rules)
                value = {**value, "rules": {name: rule for name, rule in rules.items() if name != "balance"}}
            return {name: unruled(held) for name, held in value.items()}
        if isinstance(value, list):
            return [unruled(held) for held in value]
        return value

    earlier = json.dumps(unruled(state)).encode()
    assert len(found) == 1, found
    with contextlib.closing(data.train(DataPartition())) as resumed, pytest.raises(PlanChanged) as refused:
        resumed.set_state(earlier)
    assert "rules.balance" in refused.value.differs, refused.value.differs

    # Row 19267: saved `"row-shard-strata"` checkpoints are admitted and replayed in their original
    # dealing order across per-share, global, and streamed phased reads (including changed share/shard
    # counts and completed legacy phases), preserving each phase's actual dealing rule across chained saves.
    from dew.data.balance import balanced_order

    # 1. Per-share streamed read: bootstrap authentic legacy reader at step 0, verify its window matches
    # explicit legacy `balanced_order`, resume mid-window on default `WorkBalance()`, and check chained saves.
    with contextlib.closing(data.train(DataPartition())) as leg:
        leg.set_state(_legacy_cursor(leg.get_state()))
        leg_head = [np.asarray(b["index"]).tolist() for b in itertools.islice(leg, 2)]
        leg_saved = leg.get_state()
        expected_tail = [np.asarray(b["index"]).tolist() for b in itertools.islice(leg, 4)]
    expected_w0 = balanced_order([(i % 8 + 1) ** 2 for i in range(12)], 4, WorkBalance(steps=3), 0,
                                 dealing=WorkBalance.LEGACY_DEALING)
    assert leg_head[0] + leg_head[1] + expected_tail[0] == expected_w0
    with contextlib.closing(data.train(DataPartition())) as resumed:
        resumed.set_state(leg_saved)
        got_first = [np.asarray(b["index"]).tolist() for b in itertools.islice(resumed, 2)]
        chained_state = resumed.get_state()
        got_rest = [np.asarray(b["index"]).tolist() for b in itertools.islice(resumed, 2)]
    assert got_first + got_rest == expected_tail
    assert WorkBalance.LEGACY_DEALING in chained_state.decode()
    with contextlib.closing(data.train(DataPartition())) as chained:
        chained.set_state(chained_state)
        assert [np.asarray(b["index"]).tolist() for b in itertools.islice(chained, 2)] == expected_tail[2:]

    # 2. Global indexed read: save under `LEGACY_DEALING` on 1 share x 2 row shards, resume on 2 shares x 1
    # row shard; every resumed step matches the exact legacy step row set and preserves `LEGACY_DEALING`.
    gdata = compile(Memory(rows(48)).batch(8, balance=WorkBalance(steps=3)), read="indexed", loading=READ)
    with contextlib.closing(gdata.train(DataPartition(row_multiple=2))) as gleg:
        gleg.set_state(_legacy_cursor(gleg.get_state()))
        assert len(list(itertools.islice(gleg, 2))) == 2
        gleg_saved = gleg.get_state()
        expected_steps = [sorted(int(x) for x in np.asarray(b["index"])) for b in itertools.islice(gleg, 3)]
    with contextlib.closing(gdata.train(DataPartition(row_multiple=2))) as fresh:
        assert len(list(itertools.islice(fresh, 2))) == 2
        fresh_steps = [sorted(int(x) for x in np.asarray(b["index"])) for b in itertools.islice(fresh, 3)]
    assert fresh_steps != expected_steps
    with (contextlib.closing(gdata.train(DataPartition(index=0, count=2))) as r0,
          contextlib.closing(gdata.train(DataPartition(index=1, count=2))) as r1):
        r0.set_state(gleg_saved)
        r1.set_state(gleg_saved)
        resumed_steps = [
            sorted([int(x) for x in np.asarray(b0["index"])] + [int(x) for x in np.asarray(b1["index"])])
            for b0, b1 in zip(itertools.islice(r0, 3), itertools.islice(r1, 3), strict=True)
        ]
        assert resumed_steps == expected_steps
        assert WorkBalance.LEGACY_DEALING in r0.get_state().decode()

    # 3. Streamed phased read (`StepPhases`): resuming with a completed legacy-balanced phase admits the
    # historical completed-phase identity and preserves which dealing rule each phase actually ran.
    _check_streamed_phased_legacy_dealing()
    unknown_bytes = leg_saved.replace(WorkBalance.LEGACY_DEALING.encode(), b"unknown-dealing")
    with contextlib.closing(data.train(DataPartition())) as resumed, pytest.raises(PlanChanged) as refused2:
        resumed.set_state(unknown_bytes)
    assert "rules.balance" in refused2.value.differs, refused2.value.differs


def _check_streamed_phased_legacy_dealing() -> None:
    """Verify `StepPhases` admits completed legacy-balanced phases and preserves each phase's dealing rule."""
    from dew import _position
    from dew.data.pipeline import Phases
    from dew.data.plan import PlanChanged

    p0 = Pipeline(Memory(rows(40)), name="p0").repeat()
    p1 = Pipeline(Memory(rows(48)), name="p1").repeat()
    sdata = compile(Pipeline(Phases((p0, p1), (3, None))).batch(4, balance=WorkBalance(steps=2)),
                    read="streamed", seed=0, loading=READ)
    with contextlib.closing(sdata.train(DataPartition())) as sfresh:
        assert len(list(itertools.islice(sfresh, 4))) == 4
        fresh_ids = json.loads(sfresh.get_state())[_position.STEP_PHASES]["identities"]
    with contextlib.closing(sdata.train(DataPartition())) as sleg:
        sleg.set_state(_legacy_cursor(sleg.get_state()))
        assert len(list(itertools.islice(sleg, 4))) == 4
        after_p0 = sleg.get_state()
        p1_expected = [np.asarray(b["index"]).tolist() for b in itertools.islice(sleg, 3)]
    after_p0_ids = json.loads(after_p0)[_position.STEP_PHASES]["identities"]
    assert after_p0_ids[0] != fresh_ids[0] and after_p0_ids[1] == fresh_ids[1]
    with contextlib.closing(sdata.train(DataPartition())) as sres:
        sres.set_state(after_p0)
        got_s1 = [np.asarray(next(sres)["index"]).tolist()]
        chained_phased = sres.get_state()
        got_srest = [np.asarray(b["index"]).tolist() for b in itertools.islice(sres, 2)]
    assert got_s1 + got_srest == p1_expected
    assert json.loads(chained_phased)[_position.STEP_PHASES]["identities"] == after_p0_ids
    # A restart (`StepPhases.restarted`, a relaxed resume's) past the legacy-dealt phase keeps the dealing
    # that phase's identity matched in the run's position (`matched_dealings`, row 19276), and reads on.
    with contextlib.closing(sdata.train(DataPartition())) as again:
        again.set_state(again.restarted(4, after_p0))
        assert json.loads(again.get_state())[_position.STEP_PHASES]["identities"][0] == after_p0_ids[0]
        assert len(list(itertools.islice(again, 2))) == 2
    with contextlib.closing(sdata.train(DataPartition())) as sres2:
        sres2.set_state(chained_phased)
        assert [np.asarray(b["index"]).tolist() for b in itertools.islice(sres2, 2)] == p1_expected[1:]

    # Also cover completed legacy phase 0 + active legacy phase 1, preserving both legacy identities.
    with contextlib.closing(sdata.phases[1].train(DataPartition())) as p1_leg:
        p1_leg.set_state(_legacy_cursor(p1_leg.get_state()))
        assert len(list(itertools.islice(p1_leg, 1))) == 1
        p1_own_leg = p1_leg.get_state()
        p1_leg_tail = [np.asarray(b["index"]).tolist() for b in itertools.islice(p1_leg, 3)]
    both_leg_env = json.loads(after_p0)
    both_leg_env[_position.STEP_PHASES]["position"] = base64.b64encode(p1_own_leg).decode()
    with contextlib.closing(sdata.train(DataPartition())) as sboth:
        sboth.set_state(json.dumps(both_leg_env).encode())
        got_both = [np.asarray(b["index"]).tolist() for b in itertools.islice(sboth, 3)]
        both_ids = json.loads(sboth.get_state())[_position.STEP_PHASES]["identities"]
    assert got_both == p1_leg_tail and p1_leg_tail != p1_expected
    assert both_ids[0] == after_p0_ids[0] and both_ids[1] != fresh_ids[1]

    tampered_env = json.loads(after_p0)
    tampered_env[_position.STEP_PHASES]["identities"][0] = "tampered-phase-identity"
    with contextlib.closing(sdata.train(DataPartition())) as sbad, pytest.raises(PlanChanged) as ref_p:
        sbad.set_state(json.dumps(tampered_env).encode())
    assert "phases" in ref_p.value.differs, ref_p.value.differs

    # Earlier plan version (`PLAN_VERSIONS[-2]`) mismatched completed phase must raise `PlanChanged`, not
    # `TypeError` when `Plan.under` invokes the zero-argument `rebuilt` callback on the legacy candidate.
    from dew.data.plan import PLAN_VERSIONS

    old_bytes = _position.replanned(
        json.dumps(tampered_env).encode(), lambda plan: {**plan, "version": PLAN_VERSIONS[-2]})
    with contextlib.closing(sdata.train(DataPartition())) as sold, pytest.raises(PlanChanged) as ref_old:
        sold.set_state(old_bytes)
    assert "phases" in ref_old.value.differs, ref_old.value.differs


LEGACY_SPLIT = json.loads((Path(__file__).parent / "fixtures" / "work_balance_legacy_split.json").read_text())
"""What a balance dealing a step's rows among 2 microbatches (`WorkBalance(split=2, steps=3)`) gave at the
Dew before it dealt by row shard (6758815556's parent): its orders of 26 rows' works `7i mod 13` in steps of
8 (seed 5) at each count of shares and window, the first 9 batches of 4 of `rows(40)` each read gave, and the
position each read saved after its 4th; each of two shares' first 5 batches of 8 of `rows(48)` and its
position after its 2nd; and a ramp's (`ramped_split`) first 6 steps and its position after its 3rd."""


def test_a_balance_dealing_among_microbatches_reads_and_resumes_as_it_did_before_row_shards():
    """A balance stating the microbatches it dealt a step's rows among (`WorkBalance.split`), as a run saved
    before balances dealt by row shard states it, orders each window, at any count of shares, and reads its
    batches as that Dew did, and a position that Dew saved inside a window resumes into the rows it would
    have read, over one share or two, each stating the shares its checkpoint's processes read over, as the
    checkpoint hands it on (`balance.shares_held`; row 17560: such a run's position was refused, its
    balance's field unknown, its order dealt by row shard, and a position its plan predates stated no count
    of shares, which no position that Dew saved states); its ramp's, which states no ramp's steps, is the
    plan's change (row 17581's review)."""
    from dew.data.balance import balanced_order, shares_held
    from dew.data.plan import PlanChanged

    def saved(position: dict, shares: int) -> bytes:
        return shares_held(json.dumps(position).encode(), shares)

    works = [(index * 7) % 13 for index in range(26)]
    balance = WorkBalance(split=2, steps=3, seed=5)
    for held in LEGACY_SPLIT["orders"]:
        order = balanced_order(works, 8, balance, held["window"], shares=held["shares"])
        assert order == held["order"], held
    split = Memory(rows(40)).batch(4, balance=WorkBalance(split=2, steps=3))
    for read in ("memory", "streamed"):
        given, data = LEGACY_SPLIT["batches"][read], compile(split, read=read, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            assert [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 9)] == given
        with contextlib.closing(data.train(DataPartition())) as resumed:
            resumed.set_state(saved(LEGACY_SPLIT["positions"][read], 1))
            assert [np.asarray(batch["index"]).tolist() for batch in itertools.islice(resumed, 5)] == (
                given[4:]), read
    # Over two shares, each share's batches as that Dew gave them, a position it saved resumed over the same
    # shares; a ramp's alike.
    shared = compile(Memory(rows(48)).batch(8, balance=WorkBalance(split=2, steps=3)), read="memory",
                     loading=READ)
    for share, held in LEGACY_SPLIT["shares"].items():
        with contextlib.closing(shared.train(DataPartition(int(share), 2))) as stream:
            assert indices(stream, 5) == held["batches"], share
        with contextlib.closing(shared.train(DataPartition(int(share), 2))) as resumed:
            resumed.set_state(saved(held["position"], 2))
            assert indices(resumed, 3) == held["batches"][2:], share
    ramped = ramped_split()
    with contextlib.closing(ramped(DataPartition())) as stream:
        assert indices(stream, 6) == LEGACY_SPLIT["ramp"]["batches"]
    # Its ramp's position states no ramp's steps, which no byte of it tells: the plan's change (row 17581's
    # review), which an exact resume refuses and a relaxed one starts its data again past.
    with contextlib.closing(ramped(DataPartition())) as resumed, pytest.raises(PlanChanged):
        resumed.set_state(saved(LEGACY_SPLIT["ramp"]["position"], 1))


def ramped_split():
    """`rows(48)` read by index in steps of 8 balanced among 2 microbatches, ramped from 4 records a step
    (`Ramp`: two steps of 4, then 8): its training read's opener."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    data = compile(Memory(rows(48)).batch(8, balance=WorkBalance(split=2, steps=3)), read="indexed",
                   loading=READ)
    return ramped(data, Ramp(start=4, increment=4, samples=8)).train


def split_read(kind: str):
    """The training read's opener of 48 rows of uneven work, batched 8 a step and balanced among 2
    microbatches (`WorkBalance.split`), whose position is `kind`'s (`SPLIT_READS`)."""
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    balance = WorkBalance(split=2, steps=3)
    if kind == "a global order's":
        return compile(Memory(rows(48)).batch(8, balance=balance), read="indexed", loading=READ).train
    if kind in ("a read of phases' in one order", ON_THEIR_OWN):
        # Shards of 8 rows, so a stream read over two shares holds one for each.
        phased = tuple(Pipeline(Memory(rows(48), shard_rows=8), name="docs").repeat() for _ in range(2))
        return compile(Pipeline(Phases(phased, (1, None))).batch(8, balance=balance),
                       read="streamed" if kind == ON_THEIR_OWN else "memory", loading=READ).train
    records = [{"index": np.asarray(index), "length": np.asarray(index % 5 + 1)} for index in range(48)]
    elastic = compile(Pipeline(Memory(records)).repeat().filter(kept).map(texted).batch(8, balance=balance)
                      .elastic(), loading=READ)
    return elastic.train if kind == "an elastic read's" else ramped(elastic, Ramp(4, 4, 8)).train


ON_THEIR_OWN = "a read of phases' each on its own stream, past its first"
"""A read of phases each on its own stream (`dew.data.dataset.StepPhases`), whose position holds its finished
phases' identities beside its own phase's reader's."""

SPLIT_READS = ("a global order's", "a read of phases' in one order", ON_THEIR_OWN, "an elastic read's",
               "a ramp's over an elastic read")
"""The kinds of position a read balancing among microbatches writes, each its envelope (`dew._position`)."""


def unstated_shares(monkeypatch, opened, partition: DataPartition, steps: int) -> bytes:
    """The position of `opened`'s read over `partition` after `steps` steps as a Dew saved it before plans
    stated a balance's count of shares: its plans identified without `BALANCE_SHARES` as it read (its finished
    phases' identities among them), every plan its position holds without it, and a read of phases' position
    stating no count it was read over (`dew._position.Phased.shares`)."""
    from dew import _position
    from dew.data.plan import BALANCE_SHARES, Plan

    def unstated(plan):
        return {**plan, "derived": {name: value for name, value in plan.get("derived", {}).items()
                                    if name != BALANCE_SHARES}}

    facts = Plan._facts

    def earlier(plan, topology):
        return unstated(facts(plan, topology))

    with monkeypatch.context() as patched, contextlib.closing(opened(partition)) as saving:
        patched.setattr(Plan, "_facts", earlier)
        assert len(list(itertools.islice(saving, steps))) == steps
        saved = json.loads(_position.replanned(saving.get_state(), unstated))
    phases = {} if _position.STEP_PHASES not in saved else {_position.STEP_PHASES: {
        name: value for name, value in saved[_position.STEP_PHASES].items() if name != "shares"}}
    return json.dumps({**saved, **phases}).encode()


@pytest.mark.parametrize("kind", SPLIT_READS)
def test_an_earlier_dews_microbatch_balanced_position_resumes_only_over_the_shares_its_checkpoint_read(
        kind, monkeypatch):
    """A position of each kind a read balancing among microbatches (`WorkBalance.split`) writes, saved over
    two shares as a Dew before plans stated their count saved it (`unstated_shares`): read from its
    checkpoint's table (`read_position`, which states the count its writers read over), it resumes over two
    and is refused over one, a reader's own cursor of another format read back as it was; stating none,
    nothing holds an exact resume to the rows it dealt, and it is refused over two too, a read of phases each
    on its own stream by the phase it finished (row 17627: the count was stated into a global order's
    position alone, and one of no count resumed over any; its review: a finished phase's identity, which
    states the count, refused a resume over the very shares that read it)."""
    from dew.checkpoints._step_records import read_position
    from dew.data.plan import PlanChanged

    opened = split_read(kind)
    state = unstated_shares(monkeypatch, opened, DataPartition(0, 2), 2)
    # The position as a checkpoint's table of it holds it, its writer the first of two shares.
    table = {"rows": np.frombuffer(state, np.uint8)[None], "lengths": np.asarray([len(state)]),
             "shares": np.asarray([[0, 2]])}
    with contextlib.closing(opened(DataPartition(0, 2))) as resumed:
        resumed.set_state(read_position(table, "a checkpoint", DataPartition(0, 2)))
        assert len(list(itertools.islice(resumed, 1))) == 1
    # Over one share: a position of one share's reader cannot be read there (its topology), any other is
    # refused by its count; a position nothing states the count of, by its count, a finished phase by itself.
    for given, partition, name in (
            (lambda: read_position(table, "a checkpoint", DataPartition()), DataPartition(),
             "topology" if kind == ON_THEIR_OWN else "derived.balance_shares"),
            (lambda: state, DataPartition(0, 2),
             "phases" if kind == ON_THEIR_OWN else "derived.balance_shares")):
        with contextlib.closing(opened(partition)) as resumed, pytest.raises(PlanChanged) as refused:
            resumed.set_state(given())
        assert name in refused.value.differs, refused.value.differs
    # A reader's own cursor of another format (a handed batch's count of its steps) reads back as it was
    # saved.
    opaque = {"rows": np.frombuffer(b"1", np.uint8)[None], "lengths": np.asarray([1]),
              "shares": table["shares"]}
    assert read_position(opaque, "a checkpoint", DataPartition(0, 2)) == b"1"


def test_a_phase_continuing_a_split_balanced_ramped_corpus_over_shares_trains_each_row_once():
    """Two phases of one corpus read in one global order, a batch ramp stepping it (4 rows a step, then 8)
    and its balance dealing a step's rows among 2 microbatches (`WorkBalance.split`), read over four shares,
    the first phase ending inside a balanced batch: the second continues past the rows the first trained as
    its shares were dealt them, so over every share no row trains twice (row 17633: the twin of the first
    phase's draws dealt them as one share, and the second trained again rows the first had)."""
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    phased = tuple(Pipeline(Memory(rows(96)), name="docs").repeat() for _ in range(2))
    data = compile(Pipeline(Phases(phased, (1, None))).batch(8, balance=WorkBalance(split=2, steps=2)),
                   read="memory", seed=0, loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=16)).train
    shares = []
    for share in range(4):
        with contextlib.closing(train(DataPartition(share, 4))) as stream:
            shares.append(indices(stream, 6))
    trained = [index for steps in zip(*shares, strict=True) for step in steps for index in step]
    assert len(set(trained)) == len(trained) == 32, shares


def test_an_indexed_two_phase_balanced_ramped_stream_resolves_its_handoff_once():
    """An indexed two-phase `WorkBalance(split=2)` + `Ramp` stream resolves its phase-1 handoff once with
    actual share and ramp geometry (zero source reads at compile time, one 16-row work window read before
    batch 1 across all shares), delivering exact rows through handoff and resume on every share."""
    from dew.data.dataset import Ramp, closed
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped
    from dew.data.sources.base import Provider, _indexed_manifest

    base = rows(96)
    reads: list[int] = []

    class _CountedRows:
        def __len__(self) -> int:
            return len(base)

        def __getitem__(self, index: int):
            reads.append(int(index))
            return base[index]

    @dataclasses.dataclass(frozen=True)
    class _CountedIndexed(Provider):
        identity: str = "docs"

        def label(self) -> str:
            return self.identity

        def describe(self) -> str:
            return f"counted:{self.identity}"

        def fingerprint(self):
            return {"store": "counted", "identity": self.identity, "rows": len(base)}

        def supports(self, read) -> bool:
            return read == "indexed"

        def records(self, read):
            return _CountedRows()

        def consumed(self, read):
            return self

        def manifest(self):
            return _indexed_manifest(self, self.describe(), 1024)

        def metadata(self):
            return {"rows": len(base), "count_rules": {}}

    source = _CountedIndexed()
    phased = tuple(Pipeline(source, name="docs").repeat() for _ in range(2))
    data = compile(Pipeline(Phases(phased, (1, None))).batch(8, balance=WorkBalance(split=2, steps=2)),
                   read="indexed", seed=0, loading=READ)
    assert reads == [], f"compile-time metadata staging should not replay work windows: {len(reads)}"

    train = ramped(data, Ramp(start=4, increment=4, samples=16)).train
    streams = [train(DataPartition(share, 4)) for share in range(4)]
    try:
        # Exactly one 16-row work window read for the actual end=4 handoff across all 4 shares.
        assert len(reads) == 16, f"expected one 16-row handoff window before batch 1, got {len(reads)}"
        whole = [indices(stream, 6) for stream in streams]
    finally:
        for stream in streams:
            closed(stream)

    trained = [index for steps in zip(*whole, strict=True) for step in steps for index in step]
    assert len(set(trained)) == len(trained) == 32, whole
    for stop in (1, 2):
        for share in range(4):
            with contextlib.closing(train(DataPartition(share, 4))) as saving:
                first = indices(saving, stop)
                saved = saving.get_state()
            with contextlib.closing(train(DataPartition(share, 4))) as resumed:
                resumed.set_state(saved)
                rest = indices(resumed, 6 - stop)
            assert first + rest == whole[share], (stop, share)


@pytest.mark.parametrize("saved", ["its own", "an earlier Dew's, its checkpoint's shares stated"])
def test_a_microbatch_balanced_position_resumed_over_another_count_of_shares_is_refused(saved):
    """A position a read balancing among microbatches (`WorkBalance.split`) saved over two shares deals its
    rows by share, so resumed over one it is refused (`derived.balance_shares`, row 17560): one it saved
    states its shares, and one an earlier Dew saved, which states none, holds those its checkpoint's
    processes read over (`balance.shares_held`, as a checkpoint's position table hands it on)."""
    from dew.data.balance import shares_held
    from dew.data.plan import PlanChanged

    shared = compile(Memory(rows(48)).batch(8, balance=WorkBalance(split=2, steps=3)), read="memory",
                     loading=READ)
    if saved == "its own":
        with contextlib.closing(shared.train(DataPartition(0, 2))) as saving:
            assert len(list(itertools.islice(saving, 2))) == 2
            state = saving.get_state()
    else:
        state = shares_held(json.dumps(LEGACY_SPLIT["shares"]["0"]["position"]).encode(), 2)
    with contextlib.closing(shared.train(DataPartition())) as resumed, pytest.raises(PlanChanged) as refused:
        resumed.set_state(state)
    assert "derived.balance_shares" in refused.value.differs, refused.value.differs


def ramped_read(lengths, elastic: bool):
    """A balanced read of `rows` of `lengths` batched 8 a step, by index or elastic, ramped from 4 records a
    step (`Ramp`: two steps of 4, then 8): its training read's opener."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    balance = WorkBalance(steps=1)
    if elastic:
        records = [{"index": np.asarray(index), "length": np.asarray(length)}
                   for index, length in enumerate(lengths)]
        data = compile((Pipeline(Memory(records)).repeat().filter(kept).map(texted).batch(8, balance=balance)
                        .elastic()), loading=READ)
    else:
        data = compile(Memory(rows(len(lengths), lengths)).batch(8, balance=balance), read="indexed",
                       loading=READ)
    return ramped(data, Ramp(start=4, increment=4, samples=8)).train


def indices(stream, count: int) -> list[list[int]]:
    """The rows (by index) of `stream`'s next `count` steps."""
    return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, count)]


SHARDS = (DataPartition(), DataPartition(row_multiple=2))
"""A reader over one row shard and over two."""


@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_ramped_balanced_read_deals_each_step_it_takes_and_resumes_at_any_step_over_any_row_shards(elastic):
    """A balanced read ramped from 4 records a step to its batch of 8: its balance deals each step the ramp
    takes (`dew.data.balance.Dealing`), a 4-row step's places strata over the reader's row shards as an 8-row
    step's are (`assert_strata`), two readers' rows of a step the step one reader reads; and a position saved
    at any step, inside its read's batch or at its end, resumes over one row shard or two into the rows of
    the steps the uninterrupted read gives (row 17113: the balance dealt the 8-row batch, whose first half a
    4-row step took, one row shard's places; a position inside it resumed over its own row shards alone)."""
    lengths = np.random.default_rng(5).integers(1, 9, 32)
    train = ramped_read(lengths, elastic)
    reads = []
    for partition in SHARDS:
        with contextlib.closing(train(partition)) as stream:
            reads.append(indices(stream, 5))
        assert [len(step) for step in reads[-1]] == [4, 4, 8, 8, 8], reads[-1]
        for step in reads[-1]:
            assert_strata(step, lambda index: lengths[index], partition.row_multiple)
    whole = [sorted(step) for step in reads[0]]
    assert [sorted(step) for step in reads[1]] == whole
    shares = []
    for index in (0, 1):
        with contextlib.closing(train(DataPartition(index, 2))) as stream:
            shares.append(indices(stream, 5))
    assert [sorted(first + second) for first, second in zip(*shares, strict=True)] == whole
    for at in range(1, 5):
        for saver, resumer in itertools.product(SHARDS, SHARDS):
            with contextlib.closing(train(saver)) as saving:
                assert len(indices(saving, at)) == at
                state = saving.get_state()
            with contextlib.closing(train(resumer)) as resumed:
                resumed.set_state(state)
                assert [sorted(step) for step in indices(resumed, 5 - at)] == whole[at:], (at, saver, resumer)


@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_ramped_balanced_read_restarted_inside_its_ramp_deals_the_steps_it_takes_from_there(elastic):
    """A balanced read ramped from 4 records a step to 8 whose data a resume starts again at the run's step 1
    (`RampedStream.restarted`: its read at its first record, the run's 4th, inside the ramp's first stage)
    steps by the ramp from there: each step dealt over two row shards (`assert_strata`), and a position it
    saves after its first two steps resumes over one row shard into the rows of the steps it gives after them
    (row 17113: its read dealt 8-row batches from its first record, which the run's steps cut part way)."""
    lengths = np.random.default_rng(6).integers(1, 9, 32)
    train = ramped_read(lengths, elastic)
    one, two = SHARDS
    with contextlib.closing(train(two)) as stream:
        stream.set_state(stream.restarted(1))
        given = indices(stream, 2)
        state = stream.get_state()
        given += indices(stream, 2)
    assert [len(step) for step in given] == [4, 8, 8, 8], given
    for step in given:
        assert_strata(step, lambda index: lengths[index], 2)
    with contextlib.closing(train(one)) as resumed:
        resumed.set_state(state)
        assert [sorted(step) for step in indices(resumed, 2)] == [sorted(step) for step in given[2:]]


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("ends", [(1, None), (3, None)], ids=["inside-the-ramp", "past-it"])
def test_a_ramped_balanced_phased_read_trains_each_row_once_and_resumes_at_any_step_over_any_row_shards(
        ends, steps):
    """Two phases of one corpus in one global order, batched 8 with a balance and ramped from 4 records a
    step, the second starting inside the ramp's first stage or past the ramp: each phase's order steps by
    the ramp from where it starts (`dew.data.dataset.PhasedStream`, `stages_from`), so every step's places are
    strata over the reader's row shards; the second phase continues the corpus past the rows the first
    trained as they were dealt (`compile._drawn_order`), none trained twice; and a position saved at any
    step resumes over one row shard or two into the rows of the steps the uninterrupted read gives (row
    17112: the phases' restore looked for the dealt topology where their plan held none, and the twin dealt
    the run's batch over one row shard)."""
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(7).integers(1, 9, 64)
    phased = [Pipeline(Memory(rows(64, lengths)), name="docs").repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), ends)).batch(8, balance=WorkBalance(steps=steps)),
                   read="memory", seed=0, loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=8)).train
    reads = []
    for partition in SHARDS:
        with contextlib.closing(train(partition)) as stream:
            reads.append(indices(stream, 6))
        trained = [index for step in reads[-1] for index in step]
        assert len(trained) == len(set(trained)) == 4 + 4 + 8 * 4, reads[-1]
        for step in reads[-1]:
            assert_strata(step, lambda index: lengths[index], partition.row_multiple)
    whole = [sorted(step) for step in reads[1]]
    assert [sorted(step) for step in reads[0]] == whole
    for at in range(1, 6):
        for saver, resumer in itertools.product(SHARDS, SHARDS):
            with contextlib.closing(train(saver)) as saving:
                assert len(indices(saving, at)) == at
                state = saving.get_state()
            with contextlib.closing(train(resumer)) as resumed:
                resumed.set_state(state)
                assert [sorted(step) for step in indices(resumed, 6 - at)] == whole[at:], (at, saver, resumer)


@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_ramped_balanced_read_shuffling_its_batches_deals_each_step_it_delivers(elastic):
    """A balanced read of batches of 8 shuffled two at a time after the batch, ramped from 4 records a step
    (`Ramp(4, 4, 12)`: three steps of 4, then 8): its balance deals the rows in the order the shuffle
    delivers its batches (`dew.data.balance.delivered`), so each step's places are strata over the reader's
    row shards, and a position saved at any step resumes over one row shard or two into the rows of the
    steps the uninterrupted read gives (an 8-row step cut a batch's deal part way where the shuffle moved
    it)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(9).integers(1, 9, 48)
    balance = WorkBalance(steps=1)
    if elastic:
        records = [{"index": np.asarray(index), "length": np.asarray(length)}
                   for index, length in enumerate(lengths)]
        chain = Pipeline(Memory(records)).repeat().filter(kept).map(texted).batch(8, balance=balance)
        data = compile(chain.shuffle(9, window=2).elastic(), loading=READ)
    else:
        chain = Memory(rows(len(lengths), lengths)).batch(8, balance=balance).shuffle(9, window=2)
        data = compile(chain, read="indexed", loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=12)).train
    reads = []
    for partition in SHARDS:
        with contextlib.closing(train(partition)) as stream:
            reads.append(indices(stream, 6))
        assert [len(step) for step in reads[-1]] == [4, 4, 4, 8, 8, 8], reads[-1]
        for step in reads[-1]:
            assert_strata(step, lambda index: lengths[index], partition.row_multiple)
    whole = [sorted(step) for step in reads[0]]
    assert [sorted(step) for step in reads[1]] == whole
    for at in range(1, 6):
        for saver, resumer in itertools.product(SHARDS, SHARDS):
            with contextlib.closing(train(saver)) as saving:
                assert len(indices(saving, at)) == at
                state = saving.get_state()
            with contextlib.closing(train(resumer)) as resumed:
                resumed.set_state(state)
                assert [sorted(step) for step in indices(resumed, 6 - at)] == whole[at:], (at, saver, resumer)


def augmented(batch: dict, rng: np.random.Generator) -> dict:
    """A batch's own random step: a field of the batch's rows' count, which no number of a batch holds."""
    return {**batch, "augmented": np.full(len(batch["index"]), rng.integers(1, 9))}


@pytest.mark.parametrize("case", ["taken", "kept short", "tail taken", "mapped"])
def test_a_ramped_balanced_read_delivers_its_batches_through_the_steps_after_them_as_written(case):
    """A balanced read ramped from 4 records a step (`Ramp(4, 4, 8)`: two steps of 4, then 8) through the
    steps after its batch: the order's batches the delivered order holds are those the steps leave (two of
    an endless order a take keeps, `Delivered`'s length its delivered batches'); a short batch a repeat
    delivers pass after pass fills as the read fills one (`Filled`: its rows marked, each pass's real rows
    each once), never one place counted per batch of an endless order; and a batch's own random step runs on
    each batch the balance deals, in its order, never on the batches' numbers its order is drawn over."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    balance = WorkBalance(steps=1)
    lengths = np.random.default_rng(5).integers(1, 9, 32)
    if case == "taken":
        chain = Memory(rows(32, lengths)).repeat().batch(8, balance=balance).take(2)
    elif case == "kept short":
        lengths = lengths[:20]
        chain = Memory(rows(20, lengths)).batch(8, drop_remainder=False, balance=balance).repeat()
    elif case == "tail taken":
        chain = Memory(rows(20)).repeat(1).batch(8, drop_remainder=False, balance=balance).take(3)
    else:
        chain = Memory(rows(32, lengths)).batch(8, balance=balance).random_map(augmented).shuffle(9, window=2)
    train = ramped(compile(chain, read="indexed", loading=READ), Ramp(start=4, increment=4, samples=8)).train
    with contextlib.closing(train(DataPartition())) as stream:
        steps = list(itertools.islice(stream, 7))
    given = [np.asarray(step["index"]).tolist() for step in steps]
    if case == "taken":
        # The take's 16 records, two steps of 4 and one of 8, each once.
        assert [len(step) for step in given] == [4, 4, 8], given
        assert len({index for step in given for index in step}) == 16, given
    elif case in ("kept short", "tail taken"):
        # Each pass's 24 places, its short batch filled and dealt among them: each real row once a pass, the
        # short batch's 4 repeats marked, none of the real ones it was dealt beside marked a repeat.
        passes = 2 if case == "kept short" else 1
        assert [len(step) for step in given] == [4, 4, 8, 8, 8, 8, 8][:1 + 3 * passes], given
        valid = np.concatenate([np.asarray(step[VALID_ROWS], bool) for step in steps])
        real = collections.Counter(np.concatenate(given)[valid].tolist())
        assert real == dict.fromkeys(range(20), passes) and int((~valid).sum()) == 4 * passes, (real, valid)
    else:
        assert all(len(step["augmented"]) == len(step["index"]) for step in steps)
        for step in given:
            assert_strata(step, lambda index: lengths[index], 1)


def drawn_per_batch(batch, rng):
    """`batch` with one draw of its own on every row (`draw`): what a random step written after the batch
    draws for it."""
    return {**batch, "draw": np.full(len(batch["index"]), int(rng.integers(1 << 30)))}


def drawn_beside(batch, rng):
    """`batch` with a draw of its own (`beside`) mixed into the one the random step before it made."""
    return {**batch, "beside": np.asarray(batch["draw"]) ^ int(rng.integers(1 << 30))}


@pytest.mark.parametrize("elastic", [False, True], ids=["indexed", "elastic"])
def test_a_balanced_reads_payloads_run_in_written_order_on_the_batches_it_deals(elastic):
    """A read of 48 records balanced three batches of 8 at a time, with two random steps, the second reading
    the first's draw, and a shuffle of its batches written after its batch, by index and elastic (its filter
    reads it per share), each step drawing once a batch (docs/design/data.md, the `balance` rule).
    Unramped, every stage after the batch runs in its written order on the batches the balance deals: each
    draws for its batch where the balance dealt it, which the shuffle then moves. Ramped from 4 records a
    step, the shuffle moves the read's batches before the balance deals the ramp's steps out of them, and
    the random steps run in their written order on the batches it deals, at their places in that order:
    each draws there whatever rows the shuffle moved into it, and a resume at any step continues those
    draws (row 17317)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(3).integers(1, 9, 48)
    if elastic:
        records = [{"index": np.asarray(index), "length": np.asarray(length)}
                   for index, length in enumerate(lengths)]
        head = Pipeline(Memory(records)).repeat(1).filter(kept).map(texted)
    else:
        head = Pipeline(Memory(rows(48, lengths))).repeat(1)

    def opened(seed: int, ramp: Ramp | None):
        chain = (head.batch(8, balance=WorkBalance(steps=3)).random_map(drawn_per_batch)
                 .random_map(drawn_beside).shuffle(seed, window=2))
        data = (compile(chain.elastic(), loading=READ) if elastic
                else compile(chain, read="indexed", loading=READ))
        return (data if ramp is None else ramped(data, ramp)).train

    def draws(steps) -> list[tuple[int, int]]:
        return [drawn for step in steps for drawn in zip(np.asarray(step["draw"]).tolist(),
                                                         np.asarray(step["beside"]).tolist(), strict=True)]

    def read(seed: int, ramp: Ramp | None) -> list[tuple[int, int]]:
        with contextlib.closing(opened(seed, ramp)(DataPartition())) as stream:
            return draws(stream)

    ramp = Ramp(start=4, increment=4, samples=8)
    dealt = [read(seed, ramp) for seed in range(4)]
    assert len(dealt[0]) == 48 and len({*dealt[0]}) == 6, dealt[0]
    assert all(len({*dealt[0][at:at + 8]}) == 1 for at in range(0, 48, 8)), dealt[0]
    assert all(each == dealt[0] for each in dealt), dealt
    moved = [read(seed, None) for seed in range(4)]
    assert all(sorted(each) == sorted(dealt[0]) for each in moved), moved
    assert any(each != dealt[0] for each in moved), moved
    train = opened(0, ramp)
    for at in (1, 3):
        with contextlib.closing(train(DataPartition())) as saving:
            given = draws(itertools.islice(saving, at))
            state = saving.get_state()
        with contextlib.closing(train(DataPartition())) as resumed:
            resumed.set_state(state)
            assert given + draws(resumed) == dealt[0], at


@pytest.mark.parametrize("main", ["0efc8f38f", "6dff56b2a"])
def test_a_position_main_saved_of_an_elastic_ramped_read_whose_batches_move_resumes_as_it_was_read(main):
    """A position main saved of an elastic balanced read ramped from 4 records a step, whose batches a
    shuffle moves with no count held there (`saved_positions_support.elastic_ramped_moved`): at 0efc8f38f,
    while its read gave the batches' rows on and batched them again before the shuffle, and at 6dff56b2a,
    which handed the batches on as they came: this Dew resumes either and reads what a read of the same chain
    stopped where it stopped reads after it (`dew.data.balance._WholeBatches`, row 17393: the first was
    refused, and the second once the first was read)."""
    from resumed_support import resumed_as_read
    from saved_positions_support import SAVED

    loader, steps = SAVED["elastic_ramped_moved"]
    saved = (Path(__file__).with_name("fixtures") / "positions" / f"main-{main}"
             / "elastic_ramped_moved.position")
    stopped, restored = resumed_as_read(loader, steps, saved.read_bytes(),
                                        lambda batch: np.asarray(batch["id"]).tolist(), 6)
    assert restored == stopped and stopped


@dataclasses.dataclass(frozen=True)
class FifthsRefused:
    """Every row but each fifth, which is refused (`Pipeline.filter_map`): its corpus counts each refusal
    under its reason."""

    def __call__(self, row):
        return Rejected("fifth") if int(row["index"]) % 5 == 0 else row


def test_an_elastic_ramped_read_whose_batches_move_resumes_where_its_filter_had_refused_rows():
    """An elastic balanced read ramped from 4 records a step, whose batches a shuffle moves, read past rows
    its filter refused, so the counts its position holds under the shuffle name the refusal's reason, which
    a fresh read's do not: it resumes at each step saved as it was read (`dew.data.balance._WholeBatches`,
    row 17393's review: a position's layout read off its whole shape refused this Dew's own position)."""
    from resumed_support import resumed_pass

    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    chain = (Pipeline(Memory(rows(64))).repeat().filter_map(FifthsRefused())
             .batch(8, balance=WorkBalance(steps=1)).shuffle(9, window=2).elastic())
    loader = ramped(compile(chain, loading=READ), Ramp(start=4, increment=4, samples=8))
    given = resumed_pass(loader, 8, (2, 3, 5), lambda batch: np.asarray(batch["index"]).tolist())
    assert not any(index % 5 == 0 for step in given for index in step), given


class GrowingRead(pygrain.DatasetIterator):
    """Its parent's batches as they come, its position gaining a field once it has read one, as a Grain
    stage of a chain's own may write it (`Pipeline.grain`)."""

    def __init__(self, parent: pygrain.DatasetIterator):
        super().__init__(parent)
        self._held, self._read = parent, 0

    def __next__(self):
        value = next(self._held)
        self._read += 1
        return value

    def get_state(self):
        return {"parent": self._held.get_state(), **({"read": self._read} if self._read else {})}

    def set_state(self, state):
        self._held.set_state(state["parent"])
        self._read = state.get("read", 0)


class Growing(pygrain.IterDataset):
    """Its parent read through `GrowingRead`."""

    def __init__(self, parent: pygrain.IterDataset):
        super().__init__(parent)
        self._held = parent

    def __iter__(self):
        return GrowingRead(self._held.__iter__())


def test_the_delivered_batches_resume_a_position_whose_batches_gained_a_field_as_they_read():
    """The delivered batches' cursor (`dew.data.balance._WholeBatches`) over batches whose own position
    gains a field once they have read one, as a Grain stage of a chain's own may: saved past a batch and
    restored on a fresh read, the read goes on with the batch after, its batches' position theirs to restore
    (row 17477: a position whose fields under the batches differed from those the read opened with was
    refused)."""
    from dew.data.balance import _WholeBatches

    delivered = _WholeBatches(Growing(pygrain.MapDataset.source(
        [[{"index": index}, {"index": index}] for index in range(6)]).to_iter_dataset()), 2, owned=False)
    read, again = delivered.__iter__(), delivered.__iter__()
    next(read)
    again.set_state(read.get_state())
    assert next(again) == next(read)


class BufferingRead(pygrain.DatasetIterator):
    """Its parent's batches as they come, its position naming where it stands in a buffer once it has read
    one, the fields Grain's flat map writes, as a Grain stage of a chain's own may (`Pipeline.grain`)."""

    def __init__(self, parent: pygrain.DatasetIterator):
        super().__init__(parent)
        self._held, self._read = parent, 0

    def __next__(self):
        value = next(self._held)
        self._read += 1
        return value

    def get_state(self):
        return {"parent": self._held.get_state(), **({"next_index_in_buffer": 2} if self._read else {})}

    def set_state(self, state):
        self._held.set_state(state["parent"])
        self._read = 1 if "next_index_in_buffer" in state else 0


class Buffering(pygrain.IterDataset):
    """Its parent read through `BufferingRead`."""

    def __init__(self, parent: pygrain.IterDataset):
        super().__init__(parent)
        self._held = parent

    def __iter__(self):
        return BufferingRead(self._held.__iter__())


@pytest.mark.parametrize("saved", ["enveloped", "buffered"])
def test_the_delivered_batches_refuse_an_untagged_flat_maps_position_over_a_chains_own_grain_stage(saved):
    """An untagged position at the delivered batches (`dew.data.balance._WholeBatches`) holding a flat map's
    fields, over batches a Grain stage of the chain's own reads (`Pipeline.grain`, the boundary owning none
    of their fields): the envelope a read that batched their rows again published, over batches whose own
    position gained a field once they had read one, or the batches' own, whose stage writes a flat map's
    fields once it has read. Nothing either holds tells it from the other, so each is refused as a position
    this Dew cannot read (`ValueError`), never moved on a guess, nor taken for another plan's (`PlanChanged`),
    which a relaxed resume would start the data again past (row 17497: each was told apart by its fields,
    and one taken for the other)."""
    from dew.data.balance import _WholeBatches
    from dew.data.plan import PlanChanged

    source = pygrain.MapDataset.source([[{"index": index}, {"index": index}] for index in range(6)])
    delivered = _WholeBatches((Growing if saved == "enveloped" else Buffering)(source.to_iter_dataset()), 2,
                              owned=False)
    read = delivered.__iter__()
    next(read)
    batches = read.get_state()["parent"]
    state = {"parent": batches, "next_index_in_buffer": 2} if saved == "enveloped" else batches
    with pytest.raises(ValueError) as refused:
        delivered.__iter__().set_state(state)
    assert not isinstance(refused.value, PlanChanged)


@pytest.mark.parametrize("keeps", [False, True], ids=["dropped", "kept"])
def test_an_elastic_ramped_balanced_read_moves_its_batches_whole(keeps):
    """An elastic balanced read of 20 records in batches of 8, shuffled three at a time after the batch and
    ramped: its batches move whole, their short one too, through every stage after the batch
    (`dew.data.balance._delivered_stream`). Dropping its remainder, it is dropped before the batches move,
    so the read trains the 16 records of its two whole batches whatever the shuffle draws (a short batch
    drawn first trained its rows and dropped four of a whole one); keeping it, a take of one batch takes one
    of the read's batches, the short one filled with its rows' repeats, marked, whichever the shuffle draws
    first (its rows were given row by row and batched again before the take, one batch of two)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(3).integers(1, 9, 20)
    records = [{"index": np.asarray(index), "length": np.asarray(length)}
               for index, length in enumerate(lengths)]
    for seed in range(6):
        chain = (Pipeline(Memory(records)).repeat(1).filter(kept).map(texted)
                 .batch(8, drop_remainder=not keeps, balance=WorkBalance(steps=1)).shuffle(seed, window=3))
        chain = chain.take(1) if keeps else chain
        train = ramped(compile(chain.elastic(), loading=READ), Ramp(start=4, increment=4, samples=8)).train
        with contextlib.closing(train(DataPartition())) as stream:
            steps = list(itertools.islice(stream, 5))
        given = [index for step in steps for index in np.asarray(step["index"]).tolist()]
        if not keeps:
            assert sorted(given) == list(range(16)), (seed, given)
            continue
        valid = np.concatenate([np.asarray(step[VALID_ROWS], bool) for step in steps])
        real = sorted(np.asarray(given)[valid].tolist())
        assert real in (list(range(8)), list(range(8, 16)), list(range(16, 20))), (seed, given, valid)
        assert int((~valid).sum()) == (4 if real[0] == 16 else 0), (seed, valid)


@pytest.mark.parametrize("moved", [True, False], ids=["moved", "in place"])
def test_an_elastic_ramped_balanced_read_counts_each_example_once_and_names_its_delivery_order(moved):
    """An elastic balanced read of 20 records bounded to them (`examples=20`), its short batch kept, ramped:
    where a shuffle after its batch moves the batches, each example is counted once whatever the shuffle
    draws first, none by the repeats filling the short batch out (`dew.data.balance.marked`, the row's
    private counts cleared), and its positions name the order its balance deals (`derived.balance_order`),
    so one an earlier dealing saved is refused; with no stage moving them, its read and positions are as
    they were, naming none (the review of 17112/17113: a repeat credited its row's example, and an elastic
    ramp's rows passed through the delivery's batches with no stage to move them)."""
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(3).integers(1, 9, 20)
    records = [{"index": np.asarray(index), "length": np.asarray(length)}
               for index, length in enumerate(lengths)]
    for seed in range(4 if moved else 1):
        # The bound reads the 20 records once (`examples=20`).
        chain = (Pipeline(Memory(records)).filter(kept).map(texted)
                 .batch(8, drop_remainder=False, balance=WorkBalance(steps=1)))
        chain = chain.shuffle(seed, window=3) if moved else chain
        data = compile(chain.elastic(), loading=READ, examples=20)
        train = ramped(data, Ramp(start=4, increment=4, samples=8)).train
        with contextlib.closing(train(DataPartition())) as stream:
            steps = list(itertools.islice(stream, 2))
            state = stream.get_state()
            steps += list(itertools.islice(stream, 4))
        named = any(held.get("balance_order") for held in plan_rules(state, "derived"))
        assert named == moved, (seed, state)
        if not moved:
            continue
        consumed = np.concatenate([np.asarray(step[EXAMPLES_CONSUMED]) for step in steps])
        valid = np.concatenate([np.asarray(step[VALID_ROWS], bool) for step in steps])
        assert int(consumed.sum()) == 20 and not consumed[~valid].any(), (seed, consumed, valid)

        # The position an earlier dealing saved, naming no order of delivery.
        earlier = json.loads(state, object_hook=lambda held: {name: value for name, value in held.items()
                                                                 if name != "balance_order"})
        with contextlib.closing(train(DataPartition())) as refused, pytest.raises(PlanChanged) as why:
            refused.set_state(json.dumps(earlier).encode())
        assert any("balance_order" in name for name in why.value.differs), why.value.differs


def restarted_twice_phases(*, finite: bool = False):
    """Two phases of one corpus, balanced and ramped from 4 records a step (the witnesses below): of 24 rows
    read pass after pass, or of 14 read twice (`finite`), the second phase ending with its second pass."""
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    count = 14 if finite else 24
    lengths = np.random.default_rng(11).integers(1, 9, count)
    corpus = Pipeline(Memory(rows(count, lengths)), name="docs")
    phased = [corpus.repeat(2) if finite else corpus.repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), (2, None))).batch(8, balance=WorkBalance(steps=1)),
                   read="memory", seed=0, loading=READ)
    return ramped(data, Ramp(start=4, increment=4, samples=8)).train


@pytest.mark.parametrize("finite", [False, True], ids=["endless", "finite"])
def test_a_phased_read_restarted_twice_continues_what_each_restarted_phase_trained(finite):
    """The phases below restarted at the run's step 1, in the first phase, and again at step 3, in the
    second (`PhasedStream.placed`): the first phase keeps the shift its restart opened it past, so the
    second, read again from its start, continues past the 4 rows the first trained after its restart, as it
    did after the first restart: on the stream itself, and on a fresh one restarted from the run's saved
    position (`dew.training._fit.restarted`), as a resume whose plan changed restarts it. Of a corpus read
    twice, the second phase, continuing past 4 rows and not 8, holds 24 and ends with them, its last step
    whole: its end is its reader's as the restart opened it (`PhasedStream.order_end`; at the unshifted
    reader's 20, its last step held 4 real rows and 4 repeats)."""
    train = restarted_twice_phases(finite=finite)
    with contextlib.closing(train(DataPartition())) as stream:
        stream.set_state(stream.restarted(1))
        batches = list(itertools.islice(stream, 4))
        whole = [sorted(np.asarray(batch["index"]).tolist()) for batch in batches]
        saved = stream.get_state()
        if finite:
            assert [len(step) for step in whole] == [4, 8, 8, 8], whole
            assert all(np.all(batch.get(VALID_ROWS, True)) for batch in batches)
            assert next(stream, None) is None
        stream.set_state(stream.restarted(3))
        assert [sorted(step) for step in indices(stream, 3)] == whole[1:]
    with contextlib.closing(train(DataPartition())) as fresh:
        fresh.set_state(fresh.restarted(3, saved))
        assert [sorted(step) for step in indices(fresh, 3)] == whole[1:]


def test_a_phase_ending_inside_a_filled_batch_leaves_the_next_its_untrained_rows():
    """A read of one corpus of 14 rows read once, in two phases, batched by 8 under a two-step balance and a
    shuffle of its batches, its short batch filled out with repeats of its own rows (`Filled`), ramped from
    4 records a step, its first phase one step long: over shuffles that deliver the filled batch first, the
    boundary falls inside it, and the second phase continues past the real rows the first trained alone,
    so the two train each row once, a repeat training no place (`_drawn_order`, row 17316: its twin of
    draws counted a repeat's place trained, and the second phase skipped rows no phase had trained)."""
    from collections import Counter

    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    def real(batch) -> list[int]:
        valid = np.broadcast_to(np.asarray(batch.get(VALID_ROWS, True)), np.shape(batch["index"]))
        return [index for index, kept in zip(np.asarray(batch["index"]).tolist(), valid.tolist(), strict=True)
                if kept]

    lengths = np.random.default_rng(13).integers(1, 9, 14)
    once = Pipeline(Memory(rows(14, lengths)), name="docs").repeat(1)
    for seed in range(12):
        written = Pipeline(Phases((once, once), (1, None))).batch(8, drop_remainder=False,
                                                                balance=WorkBalance(steps=2))
        data = compile(written.shuffle(seed, window=2), read="indexed", seed=0, loading=READ)
        train = ramped(data, Ramp(start=4, increment=4, samples=8)).train
        with contextlib.closing(train(DataPartition())) as stream:
            trained = Counter(index for batch in itertools.islice(stream, 32) for index in real(batch))
        assert trained == dict.fromkeys(range(14), 1), (seed, trained)


def test_a_finite_ramped_balanced_read_restarted_reads_its_reopened_order_whole():
    """A ramped balanced read of 24 rows read once, restarted at the run's step 2 (`RampedStream.restarted`),
    8 records in: its read reopens at its first row, so the run delivers every one of its 24 rows once past
    the records it stood at, in whole steps, and ends there (`RampedStream.order_end`, row 17318: the order's
    24 were counted from the run's record 0, and its last 8 rows never delivered)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(5).integers(1, 9, 24)
    data = compile(Memory(rows(24, lengths)).repeat(1).batch(8, balance=WorkBalance(steps=1)),
                   read="indexed", loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=8)).train
    with contextlib.closing(train(DataPartition())) as stream:
        stream.set_state(stream.restarted(2))
        batches = list(stream)
    delivered = [index for batch in batches
                 for index, real in zip(np.asarray(batch["index"]).tolist(), np.broadcast_to(
                     np.asarray(batch.get(VALID_ROWS, True)), np.shape(batch["index"])).tolist(), strict=True)
                 if real]
    assert sorted(delivered) == list(range(24)), delivered


@pytest.mark.parametrize("phased", [False, True], ids=["one order", "phases"])
def test_a_ramped_balanced_read_refusing_a_position_reads_on_as_it_stood(phased):
    """A ramped balanced read three steps in, asked to restore a position whose plan reads by another rule
    (its steps' identity renamed), one a restart shifted where it is phased: it refuses the position before
    any of its reads changes (`RampedStream.set_state`, `PhasedStream.set_state`), so its buffer, its count,
    its phases' readers and their shifts stand, and it reads on into the uninterrupted read's steps."""
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    if phased:
        train = restarted_twice_phases()
    else:
        lengths = np.random.default_rng(9).integers(1, 9, 48)
        chain = Memory(rows(48, lengths)).batch(8, balance=WorkBalance(steps=1)).shuffle(9, window=2)
        data = compile(chain, read="indexed", loading=READ)
        train = ramped(data, Ramp(start=4, increment=4, samples=12)).train
    with contextlib.closing(train(DataPartition())) as stream:
        whole = indices(stream, 6)
    with contextlib.closing(train(DataPartition())) as saving:
        if phased:
            saving.set_state(saving.restarted(1))
        indices(saving, 2)
        state = saving.get_state()

    def renamed(value):
        if isinstance(value, dict):
            rules = value.get("rules")
            if isinstance(rules, dict) and "identity" in rules:
                value = {**value, "rules": {**rules, "identity": "another"}}
            return {name: renamed(held) for name, held in value.items()}
        if isinstance(value, list):
            return [renamed(held) for held in value]
        return value

    refused = json.dumps(renamed(json.loads(state))).encode()
    assert refused != state
    with contextlib.closing(train(DataPartition())) as running:
        assert indices(running, 3) == whole[:3]
        with pytest.raises(PlanChanged):
            running.set_state(refused)
        assert indices(running, 3) == whole[3:]


def test_a_ramped_balanced_phased_read_restarted_in_its_first_phase_resumes_its_own_position_past_it():
    """Two phases of one corpus of 24 rows, balanced and ramped from 4 records a step, whose data a resume
    starts again at the run's step 1 (`PhasedStream.restarted`: the first phase's order at its start, the
    run's 4th record): the second phase continues the corpus past the 4 rows the first trained after the
    restart, not past its 8, so the run's first 28 rows after it hold all 24; and a position the run saves
    in its second phase names each phase's shift (`dew._position.Global.shifts`), so it resumes exactly
    into the rows the uninterrupted run gives (row 17112: the first phase was reopened unshifted, its plan
    refusing the run's own position, and the second skipped the rows it never trained)."""
    from dew.data.dataset import Ramp
    from dew.data.pipeline import Phases
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(11).integers(1, 9, 24)
    phased = [Pipeline(Memory(rows(24, lengths)), name="docs").repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), (2, None))).batch(8, balance=WorkBalance(steps=1)),
                   read="memory", seed=0, loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=8)).train

    def restarted(stream) -> None:
        stream.set_state(stream.restarted(1))

    with contextlib.closing(train(DataPartition())) as stream:
        restarted(stream)
        whole = indices(stream, 4)
    assert [len(step) for step in whole] == [4, 8, 8, 8], whole
    assert len({index for step in whole for index in step}) == 24, whole
    with contextlib.closing(train(DataPartition())) as saving:
        restarted(saving)
        assert indices(saving, 2) == whole[:2]
        state = saving.get_state()
    for partition in SHARDS:
        with contextlib.closing(train(partition)) as resumed:
            resumed.set_state(state)
            assert [sorted(step) for step in indices(resumed, 2)] == [sorted(step) for step in whole[2:]]


def test_a_ramped_balanced_position_dealt_by_other_steps_is_refused_naming_them():
    """A balanced global order ramped from 4 records a step names the steps its balance deals in its plan
    (`derived.balance_steps`): a position saved by a read whose plan named none (one that dealt the run's
    batch, which the ramp's steps cut part way) is refused naming them, not resumed into rows dealt into
    other steps."""
    from dew.data.plan import PlanChanged

    train = ramped_read(np.random.default_rng(8).integers(1, 9, 32), elastic=False)
    with contextlib.closing(train(DataPartition())) as saving:
        assert len(indices(saving, 2)) == 2
        state = json.loads(saving.get_state())
    found = []

    def undealt(value):
        if isinstance(value, dict):
            derived = value.get("derived")
            if isinstance(derived, dict) and "balance_steps" in derived:
                found.append(derived)
                value = {**value, "derived": {name: fact for name, fact in derived.items()
                                              if name != "balance_steps"}}
            return {name: undealt(held) for name, held in value.items()}
        if isinstance(value, list):
            return [undealt(held) for held in value]
        return value

    earlier = json.dumps(undealt(state)).encode()
    assert [derived["balance_steps"] for derived in found] == ["4@0,8@8"], found
    with contextlib.closing(train(DataPartition())) as resumed, pytest.raises(PlanChanged) as refused:
        resumed.set_state(earlier)
    assert "derived.balance_steps" in refused.value.differs, refused.value.differs


def _part(row: dict, kept: slice) -> dict:
    """`row`, a packed window, holding its `kept` slots alone, padding where the rest were."""
    size = len(np.asarray(row["id"]))
    mask = np.zeros(size, bool)
    mask[kept] = True
    return {name: np.where(mask, value, 0) if np.shape(value) == (size,) and np.issubdtype(
        np.asarray(value).dtype, np.number) else value for name, value in row.items()}


class Split:
    """A packed window as two rows, its first three quarters of slots and its last quarter, the examples it
    counts carried on the second (`dew.data.pipeline.CONSUMED`): a step making several rows of one
    (`Pipeline.flat_map`)."""

    def __call__(self, row: dict) -> list[dict]:
        cut = len(np.asarray(row["id"])) * 3 // 4
        return [_part(row, slice(0, cut)), _part(row, slice(cut, None))]


class SplitColumns:
    """`Split` as a batched step (`Pipeline.flat_map(batched=True)`): a window's columns in, its two rows'
    columns out."""

    def __call__(self, columns: dict) -> dict:
        (row,) = [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
        parts = Split()(row)
        return {name: [part[name] for part in parts] for name in parts[0]}


def credited(steps, lengths) -> int:
    """The documents (ids 1 on, of `lengths`) `steps`' batches credit, each batch's every share at once
    (a list of a step's shares' batches), asserted never to credit one before its every token is given:
    by each step, the examples consumed are no more than the documents whose tokens are all given."""
    delivered, consumed = collections.Counter(), 0
    for shares in steps:
        for batch in shares:
            tokens = np.asarray(batch["id"]).reshape(-1)
            delivered.update(int(identity) for identity in tokens[tokens > 0])
            consumed += int(np.sum(batch.get(EXAMPLES_CONSUMED, 0)))
        whole = sum(delivered[index + 1] == length for index, length in enumerate(lengths))
        assert consumed <= whole, (delivered, consumed, whole)
    return consumed


LENGTHS = [3, 5, 2, 7, 4, 6, 1, 8, 2, 3, 5, 4, 6, 2, 7, 3]
"""Documents' lengths, each at most a window, packed whole into windows of 8 tokens."""


@pytest.mark.parametrize("reorder", ["balance", "shuffle"])
@pytest.mark.parametrize("expansion", ["flat_map", "batched"])
def test_a_read_bounded_in_examples_counts_each_once_its_every_row_is_given_past_a_step_that_splits_its_rows(
        expansion, reorder):
    """A read bounded in examples whose windows a step after its bound splits into two rows each, the
    examples a window counts carried on its second (an expansion, a batched step making rows of its own),
    then dealt by a balance or drawn by a shuffle, which give the rows out of their order: by each batch it
    gives, it has consumed no document whose every token it has not given (`dew.data.completion`, row
    17109: a split row's count went out before its first row), and it consumes each once."""
    documents = [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(LENGTHS)]
    chain = Pipeline(Memory(documents)).pack(8, fields=("id",))
    chain = (chain.flat_map(Split()) if expansion == "flat_map"
             else chain.flat_map(SplitColumns(), batched=True, batch_size=1))
    chain = chain.batch(4, balance=WorkBalance(steps=2)) if reorder == "balance" else (
        chain.shuffle(3, window=8).batch(4))
    data = compile(chain, read="streamed", loading=READ, examples=len(LENGTHS))
    delivered, consumed = collections.Counter(), 0
    with contextlib.closing(data.train(DataPartition())) as stream:
        for batch in stream:
            tokens = np.asarray(batch["id"]).reshape(-1)
            delivered.update(int(identity) for identity in tokens[tokens > 0])
            consumed += int(np.sum(batch[EXAMPLES_CONSUMED]))
            whole = sum(delivered[index + 1] == length for index, length in enumerate(LENGTHS))
            assert consumed <= whole, (delivered, consumed, whole)
    assert consumed == len(LENGTHS), consumed


CUT = [3, 9, 5, 12, 2, 7, 11, 4, 6, 10, 8, 1, 5, 9, 3, 33]
"""Documents' lengths, which a concatenating pack of 4 tokens lays across windows."""


def documents(lengths) -> list[dict]:
    return [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(lengths)]


@pytest.mark.parametrize("reorder", ["balance", "shuffle"])
def test_a_concatenated_read_split_past_its_pack_credits_each_document_once_its_every_token_is_given(reorder):
    """A read bounded in examples whose concatenating pack lays documents across windows and whose windows a
    step then splits into rows, the count on the second, balanced or shuffled: its windows reach the
    reorder out of the pack's order, so each count waits for every row before its own
    (`dew.data.completion.held`, row 17109): no document is credited before its every token is given, and
    each once. A batch of one row credits a row at a time, so a count given ahead of any row of its document
    shows."""
    chain = Pipeline(Memory(documents(CUT))).pack(4, fields=("id",), policy="concat").flat_map(Split())
    chain = (chain.batch(1, balance=WorkBalance(steps=8)) if reorder == "balance"
             else chain.shuffle(3, window=8).batch(1))
    data = compile(chain, read="streamed", loading=READ, examples=len(CUT))
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert credited(([batch] for batch in stream), CUT) == len(CUT)


@pytest.mark.parametrize("reorder", ["balance", "global shuffle", "window shuffle"])
def test_an_indexed_read_split_and_reordered_credits_in_place_on_any_count_of_readers_and_resumes(reorder):
    """A memory read bounded in examples whose split windows are reordered (a balance's blocks, a global or
    a window shuffle by index) holds each count in place (`dew.data.completion.released_in_place`): its order
    stays indexed, so two readers' rows of each step are one reader's and credit no document early pool-wide,
    and a read saved part way resumes into the batches the uninterrupted read gives after it (row 17109: the
    counts were released by a stream the order's share cut and resume ignored)."""
    chain = Pipeline(Memory(documents(LENGTHS))).pack(8, fields=("id",)).flat_map(Split())
    chain = {"balance": lambda: chain.batch(4, balance=WorkBalance(steps=2)),
             "global shuffle": lambda: chain.shuffle(3).batch(4),
             "window shuffle": lambda: chain.shuffle(3, window=8).batch(4)}[reorder]()
    data = compile(chain, read="memory", loading=READ, examples=len(LENGTHS))

    def steps(partition: DataPartition) -> list[dict]:
        with contextlib.closing(data.train(partition)) as stream:
            return list(stream)

    def tokens(*batches: dict) -> list[int]:
        return sorted(token for batch in batches for token in np.asarray(batch["id"]).reshape(-1).tolist())

    whole = steps(DataPartition())
    halves = [steps(DataPartition(index, 2)) for index in (0, 1)]
    assert [tokens(batch) for batch in whole] == [tokens(*step) for step in zip(*halves, strict=True)]
    assert credited(([batch] for batch in whole), LENGTHS) == len(LENGTHS)
    assert credited(zip(*halves, strict=True), LENGTHS) == len(LENGTHS)
    with contextlib.closing(data.train(DataPartition())) as saving:
        assert len(list(itertools.islice(saving, 2))) == 2
        state = saving.get_state()
    with contextlib.closing(data.train(DataPartition())) as resumed:
        resumed.set_state(state)
        rest = [np.asarray(batch["id"]).tolist() for batch in resumed]
    assert rest == [np.asarray(batch["id"]).tolist() for batch in whole[2:]]


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_read_shuffling_its_batches_past_a_split_credits_each_document_once_its_every_batch_is_given(read):
    """A read bounded in examples whose rows a step splits, batched and then its batches shuffled: a batch
    is a unit of its own (`dew.data.completion.BATCHES`), so each batch's examples consumed wait for every
    batch holding a piece of them, and a memory read's order of batch sizes compiles as before (row 17109)."""
    chain = Pipeline(Memory(documents(LENGTHS))).pack(8, fields=("id",)).flat_map(Split()).batch(4)
    data = compile(chain.shuffle(3, window=2), read=read, loading=READ, examples=len(LENGTHS))
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert credited(([batch] for batch in stream), LENGTHS) == len(LENGTHS)


def test_a_ramped_read_shuffling_its_batches_past_a_split_credits_each_step_no_document_early():
    """A memory read bounded in examples whose split rows are batched 4 and its batches shuffled, ramped from
    2 records a step to 4 (`Ramp`), whose first steps each take half a batch: a batch's released counts sit
    on its last real row (`dew.data.completion.BATCHES`), so the step holding that row credits them and no
    step credits a document before its every token is given (a batch's first row carried them, which the
    first half's step credited ahead of the second's rows)."""
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    chain = Pipeline(Memory(documents(LENGTHS))).pack(8, fields=("id",)).flat_map(Split()).batch(4)
    data = compile(chain.shuffle(3, window=2), read="memory", loading=READ, examples=len(LENGTHS))
    with contextlib.closing(ramped(data, Ramp(start=2, increment=2, samples=8)).train(DataPartition())) as s:
        steps = list(s)
    assert {len(np.asarray(step["id"])) for step in steps[:4]} == {2}, steps[:4]
    assert credited(([step] for step in steps), LENGTHS) == len(LENGTHS)


def test_a_position_saved_under_another_completion_rule_is_refused_naming_it():
    """A read bounded in examples, split past its bound and shuffled, whose plan states how it holds each
    count until its example's every unit is drawn (`rules.completion`, `dew.data.completion.HOLDING`): a
    position saved by a read that held otherwise, whose plan named no such rule, is refused naming it, not
    restored into units it numbered otherwise."""
    from dew.data.completion import HOLDING
    from dew.data.plan import PlanChanged

    chain = (Pipeline(Memory(documents(LENGTHS))).pack(8, fields=("id",)).flat_map(Split())
             .shuffle(3, window=8).batch(4))
    data = compile(chain, read="streamed", loading=READ, examples=len(LENGTHS))
    with contextlib.closing(data.train(DataPartition())) as saving:
        assert len(list(itertools.islice(saving, 2))) == 2
        state = json.loads(saving.get_state())
    found = []

    def unruled(value):
        if isinstance(value, dict):
            rules = value.get("rules")
            if isinstance(rules, dict) and rules.get("completion") == HOLDING:
                found.append(rules)
                value = {**value, "rules": {name: rule for name, rule in rules.items()
                                            if name != "completion"}}
            return {name: unruled(held) for name, held in value.items()}
        if isinstance(value, list):
            return [unruled(held) for held in value]
        return value

    earlier = json.dumps(unruled(state)).encode()
    assert len(found) == 1, found
    with contextlib.closing(data.train(DataPartition())) as resumed, pytest.raises(PlanChanged) as refused:
        resumed.set_state(earlier)
    assert "rules.completion" in refused.value.differs, refused.value.differs


WHOLE = [*LENGTHS, 4]
"""Documents of 72 tokens, which a concatenating pack lays into nine whole windows of 8."""


def test_a_run_counting_its_passes_counts_them_through_a_balance_whether_it_holds_them_or_not():
    """A run bounded in steps that counts its data's passes (`compile`'s `count_passes`) counts them through
    a balanced batch of one row after a pack that keeps each document whole, whose counts travel with their
    own rows, and after a concatenating pack, whose counts the balance holds until each document's every
    row is drawn (`dew.data.completion.held`): held, a count is deferred and none lost, so a pass credits
    every one of its documents, each once (`dew.data.bounds._placement`; the read counted none there)."""
    for policy in ("first-fit", "concat"):
        packed = Pipeline(Memory(documents(WHOLE))).pack(8, fields=("id",), policy=policy).repeat(1)
        data = compile(packed.batch(1, balance=WorkBalance(steps=4)), read="streamed", count_passes=True,
                       steps=100, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            assert credited(([batch] for batch in stream), WHOLE) == len(WHOLE), policy


def plan_rules(state: bytes, field: str = "rules") -> list[dict]:
    """The rules every plan a saved position holds names (`dew.data.plan.Plan.rules`), or another of its
    records (`field`: its derived facts, `Plan.derived`)."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get(field), dict):
                found.append(value[field])
            for held in value.values():
                walk(held)
        elif isinstance(value, list):
            for held in value:
                walk(held)

    walk(json.loads(state))
    return found


def test_a_read_marking_its_examples_past_its_shuffle_holds_no_count_there_nor_names_the_rule():
    """A read bounded in examples whose expansion makes the examples it counts, shuffled and then packed,
    places its marks past the shuffle (`dew.data.bounds._one_example_until`): the shuffle's rows carry no
    count, so it holds none (`_Build.held`, the marks not reached) and its plan names no completion rule,
    which would refuse a position its read saved unchanged; each document is credited once."""
    chain = (Pipeline(Memory(documents(LENGTHS))).flat_map(Split()).shuffle(3, window=8)
             .pack(8, fields=("id",)).batch(4))
    data = compile(chain, read="streamed", loading=READ, examples=2 * len(LENGTHS))
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert len(list(itertools.islice(stream, 2))) == 2
        rules = plan_rules(stream.get_state())
    assert rules and all("completion" not in held for held in rules), rules


def same_rows(dataset):
    """A Grain step of its own (`Pipeline.grain`) keeping an indexed dataset indexed, each row as it was."""
    return dataset.map(lambda row: row)


def shaped(dataset):
    """A Grain step of its own that reads its dataset's first row to configure itself, as a real hook may."""
    width = np.asarray(dataset[0]["text"]).shape[0]
    return dataset.map(lambda row: {**row, "width": np.int32(width)})


def test_a_grain_step_reading_its_rows_before_a_window_shuffle_and_a_take_is_never_run_on_other_data():
    """A Grain step of its own that reads its dataset's first row, before a window shuffle and a take, runs on
    the read's own rows alone: no decision of the read's windows hands it other data (the read's lowered
    datasets decide them, `dew.data.plan.lowered_alike`), and each row holds the width it read."""
    rows_of = [{"index": np.asarray(index), "text": np.ones(8, np.int32)} for index in range(20)]
    chain = Pipeline(Memory(rows_of)).grain(shaped).shuffle(3, window=8).take(5).batch(1)
    with contextlib.closing(compile(chain, read="indexed", loading=READ).train(DataPartition())) as stream:
        widths = [int(np.asarray(batch["width"]).reshape(-1)[0]) for batch in stream]
    assert widths == [8] * 5, widths


def materialized(dataset):
    """A Grain step of its own that holds its rows in memory, indexed, however they reach it."""
    import grain.python as pygrain

    return pygrain.MapDataset.source(list(dataset))


@pytest.mark.parametrize(("read", "stepped", "count", "drawn"), [
    ("streamed", True, 20, True), ("indexed", True, 20, False), ("indexed", False, 20, True),
    ("streamed", True, 16, False), ("indexed", False, 16, False)],
    ids=["streamed", "in order", "global", "streamed, its window dividing", "global, its window dividing"])
def test_a_position_names_the_windows_its_own_read_draws_and_a_resume_compares_them(read, stepped, count,
                                                                                     drawn):
    """A window shuffle of `count` rows, past a Grain step holding them in memory (`stepped`) or read by index
    in one global order: streamed, or in one order, it draws them by index, each pass's windows its own
    (`PassWindows`); read by index in its inputs' order past the step, its loading hands them on as a
    stream, whose windows are as they were. Its positions name the rule as its read lowered it
    (`rules.windows`) where its windows are other than Grain's, a window that divides the order drawing
    alike and naming nothing, so a position an earlier Dew saved there resumes. A position two batches in
    resumes into the batches the read gives after it, a fresh read's round-trips; one naming otherwise is
    refused naming the rule (`dew.data.plan.lowered_alike`) before the reader changes: a running reader,
    per share or global, reads on from where it stood."""
    from dew.data.dataset import GlobalStream
    from dew.data.plan import PlanChanged

    rows_of = [{"index": np.asarray(index), "text": np.ones(8, np.int32)} for index in range(count)]
    chain = Pipeline(Memory(rows_of))
    chain = (chain.repeat(1).grain(materialized) if stepped else chain).shuffle(3, window=8).repeat().batch(4)
    data = compile(chain, read=read, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as fresh:
        state = fresh.get_state()
    with contextlib.closing(data.train(DataPartition())) as again:
        again.set_state(state)
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert isinstance(stream, GlobalStream) != stepped
        whole = indices(stream, 8)
    assert sorted(itertools.chain(*whole[:count // 4])) == list(range(count)), whole
    with contextlib.closing(data.train(DataPartition())) as saving:
        assert indices(saving, 2) == whole[:2]
        state = saving.get_state()
    assert any(held.get("windows") == "pass-remainder" for held in plan_rules(state)) == drawn

    def named(value, windows: bool):
        """`value`, a position, its rules naming the windows rule where `windows`, and none else."""
        if isinstance(value, dict):
            rules = value.get("rules")
            if isinstance(rules, dict) and "identity" in rules:
                held = {name: rule for name, rule in rules.items() if name != "windows"}
                value = {**value, "rules": {**held, "windows": "pass-remainder"} if windows else held}
            return {name: named(held, windows) for name, held in value.items()}
        if isinstance(value, list):
            return [named(held, windows) for held in value]
        return value

    with contextlib.closing(data.train(DataPartition())) as running:
        assert indices(running, 3) == whole[:3]
        with pytest.raises(PlanChanged) as why:
            running.set_state(json.dumps(named(json.loads(state), not drawn)).encode())
        assert "rules.windows" in why.value.differs, why.value.differs
        assert indices(running, 2) == whole[3:5]
        # The position as this read names it, or as an earlier Dew saved it where they are alike.
        running.set_state(json.dumps(named(json.loads(state), drawn)).encode())
        assert indices(running, 6) == whole[2:]


def test_a_phased_read_refusing_a_later_phases_windows_reads_on_in_the_phase_it_stands_in():
    """A run of two phases, the second's window shuffle drawing windows of its own (`rules.windows`), one
    step into the first and asked to restore a position in the second named by an earlier Dew (no windows
    rule): the second phase's reader refuses it (`dew.data.plan.lowered_alike`), and the run reads on from
    its own step, its first phase's reader never moved to the end the position gave it (row 17196: each phase
    took its saved place as it was compared, the first's before the second refused)."""
    from dew.data import Phase as DataPhase, Steps, phases
    from dew.data.plan import PlanChanged

    def corpus(first: int) -> list[dict]:
        return [{"index": np.asarray(index), "text": np.ones(8, np.int32)}
                for index in range(first, first + 20)]

    data = compile(phases(DataPhase(Pipeline(Memory(corpus(0)), name="a").repeat().batch(4), Steps(2)),
                          DataPhase(Pipeline(Memory(corpus(100)), name="b").shuffle(3, window=8).repeat()
                                    .batch(4))), read="indexed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        whole = indices(stream, 5)
    with contextlib.closing(data.train(DataPartition())) as saving:
        assert indices(saving, 3) == whole[:3]
        state = saving.get_state()
    assert any(held.get("windows") == "pass-remainder" for held in plan_rules(state))

    def earlier(value):
        if isinstance(value, dict):
            rules = value.get("rules")
            if isinstance(rules, dict) and "identity" in rules:
                value = {**value, "rules": {name: rule for name, rule in rules.items() if name != "windows"}}
            return {name: earlier(held) for name, held in value.items()}
        if isinstance(value, list):
            return [earlier(held) for held in value]
        return value

    with contextlib.closing(data.train(DataPartition())) as running:
        assert indices(running, 1) == whole[:1]
        with pytest.raises(PlanChanged) as why:
            running.set_state(json.dumps(earlier(json.loads(state))).encode())
        assert "rules.windows" in why.value.differs, why.value.differs
        assert indices(running, 4) == whole[1:]

    # A restart past a finished phase an earlier Dew saved under no windows rule, its phases one global order
    # (`Phases`, `PhasedStream.restarted`), carries no plan of that phase, whose lowering this run reads
    # otherwise (`reads_alike`), so the restart's own cursor restores and reads on (row 19276).
    from dew.data.pipeline import Phases

    ordered = compile(Pipeline(Phases((Pipeline(Memory(corpus(100)), name="b").shuffle(3, window=8).repeat(),
                                       Pipeline(Memory(corpus(0)), name="a").repeat()), (2, None))).batch(4),
                      read="indexed", loading=READ)
    with contextlib.closing(ordered.train(DataPartition())) as saving:
        indices(saving, 3)
        saved = saving.get_state()
    past = json.dumps(earlier(json.loads(saved))).encode()
    assert any(held.get("windows") == "pass-remainder" for held in plan_rules(saved))
    assert not any(held.get("windows") for held in plan_rules(past))
    with contextlib.closing(ordered.train(DataPartition())) as again:
        again.set_state(again.restarted(3, past))
        assert len(indices(again, 2)) == 2


class Stated(pygrain.MapDataset):
    """Rows of `count` records whose source states their spec, as an indexed source that exposes one does."""

    def __init__(self, count: int):
        super().__init__()
        self._count = count

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index):
        return {"index": np.asarray(index % self._count, np.int64)}

    @property
    def _element_spec(self) -> object:
        return {"index": jax.ShapeDtypeStruct((), np.int64)}


@pytest.mark.parametrize("kind", ["windows", "skipping", "delivered"])
def test_a_reorder_by_index_states_its_rows_spec_and_reads_them_batched(kind):
    """An order an indexed read draws its rows in (`dew.data.ordering.Placed`: a window shuffle's windows of
    their own, a phase's skips, a balance's order of delivery), over rows whose source states their spec: its
    spec is theirs (`grain.experimental.get_element_spec`, which a `Pipeline.grain` step reads), and a
    batched read gives the rows a read by each index does (row 17198: the window shuffle stated none)."""
    import grain.experimental as gx

    from dew.data import balance, ordering

    rows = Stated(20)
    placed = {"windows": lambda: ordering.PassWindows(rows, 8, 3),
              "skipping": lambda: ordering.Skipping(rows, 0, ordering.Places.of([(2, 5)])),
              "delivered": lambda: balance.Delivered(rows, pygrain.MapDataset.range(5).seed(1).shuffle(), 4),
              }[kind]()
    assert gx.get_element_spec(placed) == gx.get_element_spec(rows)
    batched = [int(row["index"]) for row in placed._getitems(list(range(len(placed))))]
    assert batched == [int(placed[index]["index"]) for index in range(len(placed))]
    assert len(set(batched)) == len(placed)


def test_a_window_shuffle_names_its_pass_windows_only_where_it_draws_its_order_by_index():
    """A window shuffle of an order that ends, of a length its window does not divide, read by index names
    its windows (`rules.windows`, the witness above); the same read filtered first reaches the shuffle as a
    stream, whose windows are as they were, and names none, nor does a streamed read. After a Grain step of
    its own that keeps its rows indexed, a pass of 20 rows draws each once (Grain's window shuffle drew its
    short last window as a whole one, wrapping into the first rows)."""
    from dew.data.compile import iterate

    rows_of = [{"index": np.asarray(index), "text": np.ones(8, np.int32)} for index in range(20)]

    def named(chain, read: str) -> bool:
        with contextlib.closing(compile(chain.batch(4), read=read, loading=READ).train(DataPartition())) as s:
            assert len(list(itertools.islice(s, 2))) == 2
            return any(held.get("windows") == "pass-remainder" for held in plan_rules(s.get_state()))

    filtered = Pipeline(Memory(rows_of)).filter(kept).shuffle(3, window=8).repeat()
    assert not named(filtered, "indexed")
    assert not named(Pipeline(Memory(rows_of)).shuffle(3, window=8).repeat(), "streamed")
    native = Pipeline(Memory(rows_of)).grain(same_rows).shuffle(3, window=8)
    drawn = [int(np.asarray(row["index"])) for row in iterate(native, read="indexed", seed=0)]
    assert sorted(drawn) == list(range(20)), drawn


def test_an_endless_counted_read_taken_past_its_window_shuffle_releases_each_window_as_it_is_drawn():
    """A run counting its passes over an endless memory read whose split rows a window shuffle reorders and a
    take after it ends: the shuffle's prefix never ends, so it holds each count as its window is drawn
    (`dew.data.completion.Completed`), not by reading its whole order first, which never ends."""
    chain = (Pipeline(Memory(documents(LENGTHS))).repeat().pack(8, fields=("id",)).flat_map(Split())
             .shuffle(3, window=8).take(40).batch(4))
    data = compile(chain, read="memory", count_passes=True, steps=3, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        batches = list(itertools.islice(stream, 3))
    assert len(batches) == 3 and all(EXAMPLES_CONSUMED in batch for batch in batches)
