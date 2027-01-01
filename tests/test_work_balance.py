"""A packed read's rows dealt among a step's row shards by their attention work (`dew.data.WorkBalance`), the
counts a reorder holds, and the rules a read's positions name."""

import base64
import collections
import contextlib
import dataclasses
import functools
import itertools
import json
import pickle
from pathlib import Path
from typing import ClassVar

import grain.experimental as gx
import grain.python as pygrain
import jax
import numpy as np
import pytest
import saved_balances
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from resumed_support import positioned, resumed_pass

from dew import _position
from dew.batch import EXAMPLES_CONSUMED, SEGMENTS_FIELD, VALID_ROWS
from dew.data import Loading, Memory, Phase, Steps, WorkBalance, balance, concat, ordering, phases, text
from dew.data.balance import _WholeBatches, balanced_order
from dew.data.compile import compile, iterate
from dew.data.dataset import DataPartition, GlobalStream, Ramp, closed
from dew.data.facts import removed
from dew.data.pipeline import LAID_DOCUMENTS, Mixture, Phases, Pipeline, Rejected
from dew.data.plan import PlanChanged
from dew.data.ramp import ramped
from dew.data.sources import Files
from dew.data.sources.base import Provider, _indexed_manifest
from dew.layout import coordinates
from dew.mesh import batch_axes
from dew.training.distributed import microbatch

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)
ONE = DataPartition()
SHARDS = (ONE, DataPartition(row_multiple=2))
"""A reader over one row shard and over two."""


def drawn(count: int, seed: int) -> list[int]:
    """`count` drawn lengths of 1 to 8."""
    return np.random.default_rng(seed).integers(1, 9, count).tolist()


def row(index: int, length: int) -> dict:
    """A row of 8 tokens: one document of `length` of them, the rest padding, its work that length squared."""
    return {"index": np.asarray(index), "text": np.ones(8, np.int32),
            "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}


def rows(lengths) -> list[dict]:
    return [row(index, length) for index, length in enumerate(lengths)]


def segmented(field: str, column: str | None = None) -> balance.RowWork:
    """A balance's reading of `field`'s work by the segment ids of its own it holds in `column`
    (`<field>_segment_ids` by default)."""
    return balance.RowWork(field, layout=((SEGMENTS_FIELD, column or f"{field}_{SEGMENTS_FIELD}"),))


def sized(field: str) -> balance.RowWork:
    """A balance's reading of `field`'s work by its size, no column of its own layout reaching the batch."""
    return balance.RowWork(field, layout=())


def laid(held: dict) -> dict:
    """`held` as a laid row of a coordinated batch reads: its documents in its `Coordinates`, its flat
    segment ids gone."""
    segments = held["text_segment_ids"][None]
    positions = np.where(segments > 0, np.arange(segments.shape[1]), 0).astype(np.int32)
    built = coordinates(segments=segments, positions=positions, max_segments=8, right_padded=True, xp=np)
    return {"index": held["index"], "text": held["text"],
            "text_coordinates": jax.tree.map(lambda leaf: leaf[0], built)}


@dataclasses.dataclass(frozen=True)
class Laid(pygrain.MapTransform):
    """A step laying each window out itself (`dew.data.pipeline.LaysOutWindows`), as a grouped decision
    window's (`dew.decision.rows.PackedRows`): its documents under `LAID_DOCUMENTS`, no token field's segment
    ids."""

    lays_out_windows: ClassVar[bool] = True

    def map(self, element: dict) -> dict:
        return {"index": element["index"], "text": element["text"],
                LAID_DOCUMENTS: element["text_segment_ids"]}


def made(record: dict) -> dict:
    """The row of a record of an index and a length, made by a map of it alone."""
    return row(int(record["index"]), int(record["length"]))


def kept(record: dict) -> bool:
    """Every record kept: a filter, which an elastic read's readers each run over its whole order."""
    return True


def corpus(lengths, *, elastic: bool = False, passes: int | None = None) -> Pipeline:
    """The rows of `lengths`, read by index; or elastically, past a filter and the map that makes them,
    `passes` times over (None without end; 0 stating no repeat, for a run to bound)."""
    if not elastic:
        return Pipeline(Memory(rows(lengths)))
    records = [{"index": np.asarray(index), "length": np.asarray(length)} for index,
               length in enumerate(lengths)]
    read = Pipeline(Memory(records))
    return (read if passes == 0 else read.repeat(passes)).filter(kept).map(made)


def opened(chain: Pipeline, *, elastic: bool = False, ramp: Ramp | None = None, **settings):
    """The training read's opener of `chain`, by index or elastic, a ramp's steps cut from its batches."""
    data = (compile(chain.elastic(), loading=READ, **settings) if elastic
            else compile(chain, read="indexed", loading=READ, **settings))
    return (data if ramp is None else ramped(data, ramp)).train


RAMP = Ramp(start=4, increment=4, samples=8)
"""Two steps of 4 records, then 8 a step."""


def ids(batch) -> list[int]:
    return np.asarray(batch["index"]).tolist()


def real(batch) -> list[int]:
    """The rows of `batch` but the repeats that fill it out."""
    valid = np.broadcast_to(np.asarray(batch.get(VALID_ROWS, True)), np.shape(batch["index"]))
    return np.asarray(batch["index"])[valid].tolist()


def indices(stream, count: int) -> list[list[int]]:
    """The rows (by index) of `stream`'s next `count` steps."""
    return [ids(batch) for batch in itertools.islice(stream, count)]


def steps_of(train, count: int, partition=ONE) -> list[list[int]]:
    with contextlib.closing(train(partition)) as stream:
        return indices(stream, count)


def saved_at(train, count: int, partition=ONE) -> bytes:
    """The position `train`'s read over `partition` saves after `count` steps."""
    with contextlib.closing(train(partition)) as stream:
        assert len(list(itertools.islice(stream, count))) == count
        return stream.get_state()


def alike(steps) -> list[list[int]]:
    """Each step's rows as one set, whatever places they were dealt."""
    return [sorted(step) for step in steps]


def assert_resumes_over_any_shards(train, count: int, stops) -> list[list[int]]:
    """The first `count` steps of `train`'s read over one row shard: each one set of rows over one or two,
    over two readers, and in a read resumed, over either, from a position either saved at any of `stops`."""
    whole = steps_of(train, count)
    halves = [steps_of(train, count, DataPartition(index, 2)) for index in (0, 1)]
    assert alike(left + right for left, right in zip(*halves, strict=True)) == alike(whole)
    for saver in SHARDS:
        assert alike(steps_of(train, count, saver)) == alike(whole)
        for at in stops:
            state = saved_at(train, at, saver)
            for resumer in SHARDS:
                with contextlib.closing(train(resumer)) as resumed:
                    resumed.set_state(state)
                    assert alike(indices(resumed, count - at)) == alike(whole[at:]), (at, saver, resumer)
    return whole


def assert_strata(step: list[int], lengths, shards: int = 1) -> None:
    """`step`, a share's rows over `shards` row shards (each its consecutive rows): each place on a shard
    holds a stratum of like work, the step's `shards` rows of that rank (one shard: its rows given by
    rank)."""
    works, places = sorted(lengths[index] for index in step), len(step) // shards
    for at in range(places):
        # Rows of like work are one stratum whichever of them a shard holds: compared by their work.
        assert sorted(lengths[step[shard * places + at]] for shard in range(shards)) == (
            works[at * shards:(at + 1) * shards]), (step, shards)


def assert_dealt(given: list[list[int]], lengths, steps: int, shards: int = 1) -> None:
    """Each whole window of `steps` steps of `given` cut into contiguous blocks of like-ranked rows, a block a
    step, and each step into strata (`assert_strata`; row 18905)."""
    for start in range(0, len(given), steps):
        window = given[start:start + steps]
        ranked = sorted(itertools.chain(*window), key=lambda index: (lengths[index], index))
        assert {frozenset(step) for step in window} == {
            frozenset(block) for block in itertools.batched(ranked, len(window[0]))}, window
        for step in window:
            assert_strata(step, lengths, shards)


# --- what a balance deals --------------------------------------------------------


@pytest.mark.parametrize("read", ["memory", "streamed", "lines"])
def test_a_balanced_read_resumes_from_any_step_into_the_batches_it_would_have_given(read, tmp_path):
    """A read batched with a balance and saved after any of its steps, inside a balance window or at its end,
    resumes into the uninterrupted read's batches: a stream from its window's start, an indexed read from its
    place in the order, and a line file's own window shuffle and its balance's windows on one cursor
    (`dew.data.ordering.Windowed`). Rows laid out as a coordinated batch's, and windows their own step laid
    out (`LAID_DOCUMENTS`), are dealt as their flat ones are, by the work of their documents
    (`dew.layout.token_layout`; row 20922: a grouped decision window's rows read as one document)."""
    lengths = [(index * 5) % 8 + 1 for index in range(40)]
    if read == "lines":
        lines = tmp_path / "rows.jsonl"
        lines.write_text("".join(json.dumps({"index": index, "length": length}) + "\n"
                                 for index, length in enumerate(lengths)))
        chain = Pipeline(Files(str(lines), format="jsonl")).map(made).shuffle(5, window=6)
        given = resumed_pass(compile(chain.batch(4, balance=WorkBalance(steps=2)), read="streamed",
                                     loading=READ), 12, range(1, 12), ids)
        assert set(itertools.chain(*given)) == set(range(40))
        return
    flat, coordinated, windows = (
        resumed_pass(compile(chain.batch(4, balance=WorkBalance(steps=3)), read=read, loading=READ),
                     9, range(1, 8), ids)
        for chain in (Pipeline(Memory(rows(lengths))),
                      Pipeline(Memory([laid(each) for each in rows(lengths)])),
                      Pipeline(Memory(rows(lengths))).map(Laid())))
    assert flat == coordinated == windows and sorted(itertools.chain(*flat)) == list(range(36))


def test_a_mix_of_windows_their_own_steps_lay_out_deals_and_states_them_by_their_documents():
    """A balanced batch over a mix whose members each lay their windows out (`Laid`: a grouped decision
    window's rows, their documents under `LAID_DOCUMENTS`, no token field's segment ids) reads each row's
    work from its documents, as what arrives from its members holds it (`balance.arriving_work`), deals
    every row once, and its plan states that work beside its dealing (row 21112: the mix's own stages named
    no step laying windows out, its rows read for token segment ids they lack and its plan stating no
    `balance_work`)."""
    lengths = [(index * 5) % 8 + 1 for index in range(40)]
    members = tuple(Pipeline(Memory(rows(lengths)[part::2])).map(Laid()) for part in (0, 1))
    mixed = Pipeline(Mixture(members, (1.0, 1.0))).batch(4, balance=WorkBalance(steps=3))
    assert balance.balance_rules(mixed) == {"balance": WorkBalance.DEALING, "balance_work": WorkBalance.LAID}
    given = resumed_pass(compile(mixed, read="memory", loading=READ), 9, range(1, 8), ids)
    assert sorted(itertools.chain(*given)) == list(range(36))
    # Chains packing the same fields in two orders arrive holding both: their batch reads the default's.
    documents = [{"text": np.ones(3, np.int32), "labels": np.ones(3, np.int32)}] * 4
    orders = tuple(Pipeline(Memory(documents)).pack(8, fields=fields)
                   for fields in (("labels", "text"), ("text", "labels")))
    assert balance.row_work_of(WorkBalance(steps=3), Pipeline(Mixture(orders, (1.0, 1.0)))) == sized("text")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("read", ["memory", "streamed", "ramped"])
def test_a_balanced_batch_holds_like_work_in_each_microbatch_on_every_device_at_any_split(read):
    """A balance, which names no split, read on a mesh of the run's row shards as a trainer reads it
    (`DataPartition.of`) and cut into microbatches as a step cuts it (`dew.training.distributed.microbatch`):
    at every split the devices' rows allow, each microbatch holds rows of like work on every device, in each
    step a ramp takes too (row 17113)."""
    shards = min(4, jax.device_count())
    mesh = jax.make_mesh((shards,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:shards])
    lengths, partition = drawn(64, 3), DataPartition.of(mesh)
    data = compile(Memory(rows(lengths)).batch(16, balance=WorkBalance(steps=2)),
                   read="streamed" if read == "streamed" else "memory", loading=READ)
    given = steps_of((ramped(data, Ramp(8, 8, 16)) if read == "ramped" else data).train, 4, partition)
    if read == "ramped":
        assert [len(step) for step in given] == [8, 8, 16, 16]
    else:
        assert_dealt(given, lengths, steps=2, shards=shards)
    sharding = NamedSharding(mesh, PartitionSpec(batch_axes(mesh)))
    for step in given:
        ranked = sorted(step, key=lambda index: (lengths[index], index))
        stratum = {index: at // shards for at, index in enumerate(ranked)}
        placed = {"index": jax.make_array_from_process_local_data(sharding, np.asarray(step, np.int32))}
        for split in (split for split in range(1, len(step) // shards + 1)
                      if len(step) // shards % split == 0):
            cut = jax.jit(functools.partial(microbatch, split=split), out_shardings={"index": sharding})
            for part in range(split):
                first, *others = (sorted(stratum[int(index)] for index in np.asarray(shard.data))
                                  for shard in cut(placed, part)["index"].addressable_shards)
                assert len(others) == shards - 1 and all(held == first for held in others), (step, split,
                                                                                             part)


def test_a_windows_steps_hold_like_work_on_every_rank_and_one_set_of_rows_over_any_layout():
    """Eight ranks of a row a step: contiguous strata hold the largest work of a step to 1.15 times its mean
    over a window (2.65 where they interleaved), a step's own to 1.3 but the lightest's, whose works of 1 and
    4 no dealing evens; and each step is one set of rows however many shares and row shards deal it (row
    18905)."""
    works = [(1 + index % 16) ** 2 for index in range(64)]
    over = [list(itertools.batched(balanced_order(works, 8, WorkBalance(steps=8, seed=7), 0, shares=shares,
                                                  shards=shards), 8))
            for shares, shards in ((1, 8), (1, 1), (2, 4))]
    assert alike(over[0]) == alike(over[1]) == alike(over[2])
    dealt = np.asarray([[works[place] for place in step] for step in over[0]])
    most, mean = dealt.max(axis=1), dealt.mean(axis=1)
    assert most.sum() / mean.sum() <= 1.15
    *others, lightest = sorted(most / mean)
    assert others[-1] <= 1.30 and lightest <= 1.65


@pytest.mark.parametrize("moved", [False, True], ids=["as read", "its batches shuffled"])
@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_ramped_balanced_read_deals_each_step_it_takes_and_resumes_at_any_over_any_shards(elastic, moved):
    """A balanced read ramped from 4 records a step to its batch of 8 deals each step the ramp takes
    (`dew.data.balance.Dealing`), in the order a shuffle after its batch delivers its batches
    (`dew.data.balance.delivered`): each step's places strata over its row shards, one set of rows over any
    readers and shards and resumed at any step (row 17113); and data started again at the run's step 1
    (`RampedStream.restarted`), inside the ramp's first stage, steps and deals from there alike."""
    lengths = drawn(48 if moved else 32, 9)
    chain = corpus(lengths, elastic=elastic).batch(8, balance=WorkBalance(steps=1))
    small = 3 if moved else 2
    train = opened(chain.shuffle(9, window=2) if moved else chain, elastic=elastic,
                   ramp=Ramp(4, 4, 4 * small))
    whole = assert_resumes_over_any_shards(train, small + 3, range(1, small + 3))
    assert [len(step) for step in whole] == [4] * small + [8] * 3
    for partition in SHARDS:
        for step in steps_of(train, small + 3, partition):
            assert_strata(step, lengths, partition.row_multiple)
    with contextlib.closing(train(SHARDS[1])) as stream:
        stream.set_state(stream.restarted(1))
        given = indices(stream, 2)
        state = stream.get_state()
        given += indices(stream, 2)
    assert [len(step) for step in given] == [4] * (small - 1) + [8] * (5 - small)
    for step in given:
        assert_strata(step, lengths, 2)
    with contextlib.closing(train(ONE)) as resumed:
        resumed.set_state(state)
        assert alike(indices(resumed, 2)) == alike(given[2:])


@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_balance_deals_a_step_one_set_of_rows_whatever_readers_cut_it(elastic):
    """A global order is balanced whole before its readers cut it, and an elastic read past the maps that make
    the field its balance reads: two readers' rows of a step are one reader's, over a row shard each or
    more."""
    lengths = drawn(32, 1)
    train = opened(corpus(lengths, elastic=elastic).batch(4, balance=WorkBalance(steps=2)), elastic=elastic)
    whole = steps_of(train, 8)
    assert_dealt(whole, lengths, steps=2)
    assert alike(steps_of(train, 8, DataPartition(row_multiple=4))) == alike(whole)
    for shards in (1, 2):
        halves = [steps_of(train, 8, DataPartition(index, 2, row_multiple=shards)) for index in (0, 1)]
        assert alike(left + right for left, right in zip(*halves, strict=True)) == alike(whole), shards


# --- phases of one corpus ----------------------------------------------------------


def two_phases(lengths, ends, batch: int = 8, steps: int = 1, ramp: Ramp | None = RAMP, passes=None,
               **batching):
    """The opener of two phases of one corpus read in one global order, balanced and ramped."""
    held = Pipeline(Memory(rows(lengths)), name="docs").repeat(passes)
    chain = Pipeline(Phases((held, held), ends)).batch(batch, balance=WorkBalance(steps=steps), **batching)
    return opened(chain, ramp=ramp, seed=0)


@pytest.mark.parametrize(("ends", "steps", "batch", "ramp"), [
    ((3, None), 2, 4, None), ((1, None), 1, 8, RAMP), ((1, None), 2, 8, RAMP), ((3, None), 1, 8, RAMP),
    ((3, None), 2, 8, RAMP)], ids=["unramped", "inside the ramp", "inside the ramp, two steps a window",
                                   "past the ramp", "past the ramp, two steps a window"])
def test_a_phase_continuing_a_balanced_corpus_trains_each_of_its_rows_once(ends, steps, batch, ramp):
    """The second of two phases of one corpus continues past the rows the first trained as the balance dealt
    them (`compile._drawn_order`), its boundary inside a balance window or a ramp's stage: no row trains
    twice, each step's places are strata over the reader's row shards, and a position of any step resumes
    over any (row 17112)."""
    lengths = drawn(64, 7)
    train = two_phases(lengths, ends, batch, steps, ramp)
    whole = assert_resumes_over_any_shards(train, 6, range(1, 6))
    trained = list(itertools.chain(*whole))
    assert len(trained) == len(set(trained)) == sum(map(len, whole)) == (24 if ramp is None else 40)
    for partition in SHARDS:
        for step in steps_of(train, 6, partition):
            assert_strata(step, lengths, partition.row_multiple)


@pytest.mark.parametrize("finite", [False, True], ids=["endless", "finite"])
def test_a_phased_read_restarted_continues_what_each_restarted_phase_trained(finite):
    """Two phases whose data a resume starts again at the run's step 1, in the first, and again at step 3, in
    the second (`PhasedStream.placed`): the first keeps the shift its restart opened it past
    (`dew._position.Global.shifts`), so the second continues past the 4 rows the first trained after it, on
    the stream itself, resumed from its own position over any row shards (row 17112), and on a fresh stream
    restarted from it. Of a corpus read twice, the second ends with its reader's 24 rows, its last step whole
    (`PhasedStream.order_end`)."""
    train = two_phases(drawn(14 if finite else 24, 11), (2, None), passes=2 if finite else None)
    with contextlib.closing(train(ONE)) as stream:
        stream.set_state(stream.restarted(1))
        batches = list(itertools.islice(stream, 2))
        inside = stream.get_state()
        batches += list(itertools.islice(stream, 2))
        whole, saved = [ids(batch) for batch in batches], stream.get_state()
        assert [len(step) for step in whole] == [4, 8, 8, 8]
        if finite:
            assert [real(batch) for batch in batches] == whole and next(stream, None) is None
        else:
            assert len(set(itertools.chain(*whole))) == 24
        stream.set_state(stream.restarted(3))
        assert alike(indices(stream, 3)) == alike(whole[1:])
    with contextlib.closing(train(ONE)) as fresh:
        fresh.set_state(fresh.restarted(3, saved))
        assert alike(indices(fresh, 3)) == alike(whole[1:])
    for partition in SHARDS:
        with contextlib.closing(train(partition)) as resumed:
            resumed.set_state(inside)
            assert alike(indices(resumed, 2)) == alike(whole[2:])


def test_a_phase_ending_inside_a_filled_batch_leaves_the_next_its_untrained_rows():
    """Two phases of one pass of 14 rows, their batches shuffled, the short one filled out with repeats
    (`Filled`), the first phase a step long: where the shuffle delivers the filled batch first, the second
    continues past the real rows the first trained alone, a repeat training no place (row 17316). A ramped
    read of one pass restarted 8 records in delivers its every row from there (row 17318)."""
    once = Pipeline(Memory(rows(drawn(14, 13))), name="docs").repeat(1)
    for seed in range(12):
        chain = Pipeline(Phases((once, once), (1, None))).batch(
            8, drop_remainder=False, balance=WorkBalance(steps=2)).shuffle(seed, window=2)
        with contextlib.closing(opened(chain, ramp=RAMP, seed=0)(ONE)) as stream:
            trained = collections.Counter(index for batch in stream for index in real(batch))
        assert trained == dict.fromkeys(range(14), 1), (seed, trained)
    whole = Memory(rows(drawn(24, 5))).repeat(1).batch(8, balance=WorkBalance(steps=1))
    with contextlib.closing(opened(whole, ramp=RAMP)(ONE)) as stream:
        stream.set_state(stream.restarted(2))
        assert sorted(index for batch in stream for index in real(batch)) == list(range(24))


READS: list[int] = []


class Counted:
    """96 rows, each read of one noted in `READS`."""

    held = rows([index % 8 + 1 for index in range(96)])

    def __len__(self) -> int:
        return len(self.held)

    def __getitem__(self, index: int) -> dict:
        READS.append(int(index))
        return self.held[index]


@dataclasses.dataclass(frozen=True)
class CountedSource(Provider):
    """`Counted` as an indexed source."""

    def label(self) -> str:
        return "docs"

    def describe(self) -> str:
        return "counted docs"

    def fingerprint(self):
        return {"store": "counted", "rows": 96}

    def supports(self, read) -> bool:
        return read == "indexed"

    def records(self, read):
        return Counted()

    def consumed(self, read):
        return self

    def manifest(self):
        return _indexed_manifest(self, self.describe(), 1024)

    def metadata(self):
        return {"rows": 96, "count_rules": {}}


def test_a_later_phases_handoff_reads_one_window_for_every_share():
    """Two phases of one corpus, balanced and ramped, over four shares: the second's start, past the rows the
    first trained as its shares were dealt them (row 17633), reads no row as the data compiles and one
    window's as the shares open; over them all no row trains twice, and each share resumes as it read."""
    held = Pipeline(CountedSource(), name="docs").repeat()
    READS.clear()
    train = opened(Pipeline(Phases((held, held), (1, None))).batch(8, balance=WorkBalance(steps=2)),
                   ramp=Ramp(4, 4, 16), seed=0)
    assert not READS
    shares = [DataPartition(share, 4) for share in range(4)]
    streams = [train(share) for share in shares]
    try:
        assert len(READS) == len(set(READS)) == 8, READS
        whole = [indices(stream, 6) for stream in streams]
    finally:
        for stream in streams:
            closed(stream)
    trained = [index for share in whole for step in share for index in step]
    assert len(trained) == len(set(trained)) == 32
    for share, given in zip(shares, whole, strict=True):
        for stop in (1, 2):
            with contextlib.closing(train(share)) as resumed:
                resumed.set_state(saved_at(train, stop, share))
                assert indices(resumed, 6 - stop) == given[stop:], (stop, share)


# --- the steps after a balanced batch -------------------------------------------------


def augmented(batch: dict, rng: np.random.Generator) -> dict:
    """A batch's own random step: a field of the batch's rows' count, which no number of a batch holds."""
    return {**batch, "augmented": np.full(len(batch["index"]), rng.integers(1, 9))}


@pytest.mark.parametrize("case", ["taken", "kept short", "tail taken", "mapped"])
def test_a_ramped_balanced_read_delivers_its_batches_through_the_steps_after_them_as_written(case):
    """The batches a delivered order holds are those the steps after the batch leave: the two of an endless
    order a take keeps; a pass's short batch filled as the read fills one, its repeats marked, each pass's
    real rows once; and a batch's own random step runs on each batch the balance deals, never on the batches'
    numbers its order is drawn over."""
    lengths = drawn(32 if case in ("taken", "mapped") else 20, 5)
    head, batching = Memory(rows(lengths)), {"balance": WorkBalance(steps=1)}
    chain = {"taken": lambda: head.repeat().batch(8, **batching).take(2),
             "kept short": lambda: head.batch(8, drop_remainder=False, **batching).repeat(),
             "tail taken": lambda: head.repeat(1).batch(8, drop_remainder=False, **batching).take(3),
             "mapped": lambda: head.batch(8, **batching).random_map(augmented).shuffle(9, window=2)}[case]()
    with contextlib.closing(opened(chain, ramp=RAMP)(ONE)) as stream:
        steps = list(itertools.islice(stream, 7))
    given = [ids(step) for step in steps]
    if case == "taken":
        assert [len(step) for step in given] == [4, 4, 8] and len(set(itertools.chain(*given))) == 16
    elif case == "mapped":
        assert all(len(step["augmented"]) == len(step["index"]) for step in steps)
        for step in given:
            assert_strata(step, lengths)
    else:
        passes = 2 if case == "kept short" else 1
        assert [len(step) for step in given] == [4, 4, 8, 8, 8, 8, 8][:1 + 3 * passes]
        held = collections.Counter(index for step in steps for index in real(step))
        assert held == dict.fromkeys(range(20), passes) and sum(map(len, given)) == 24 * passes


def drawn_per_batch(batch, rng):
    """`batch` with one draw of its own on every row."""
    return {**batch, "draw": np.full(len(batch["index"]), int(rng.integers(1 << 30)))}


def drawn_beside(batch, rng):
    """`batch` with a draw of its own mixed into the one the random step before it made."""
    return {**batch, "beside": np.asarray(batch["draw"]) ^ int(rng.integers(1 << 30))}


@pytest.mark.parametrize("elastic", [False, True], ids=["indexed", "elastic"])
def test_a_balanced_reads_payloads_run_in_written_order_on_the_batches_it_deals(elastic):
    """Two random steps after a balanced batch, the second reading the first's draw, and a shuffle of its
    batches, each step drawing once a batch (docs/design/data.md, the `balance` rule). Unramped, each draws
    for its batch where the balance dealt it, which the shuffle then moves. Ramped, the shuffle moves the
    read's batches before the balance deals the ramp's steps out of them, and the random steps draw at the
    dealt batches' places whatever rows it moved there, a resumed read's too (row 17317)."""
    head = corpus(drawn(48, 3), elastic=elastic, passes=1)
    head = head if elastic else head.repeat(1)

    def train(seed: int, ramp: Ramp | None):
        return opened(head.batch(8, balance=WorkBalance(steps=3)).random_map(drawn_per_batch)
                      .random_map(drawn_beside).shuffle(seed, window=2), elastic=elastic, ramp=ramp)

    def draws(steps) -> list[tuple[int, int]]:
        return [pair for step in steps for pair in zip(np.asarray(step["draw"]).tolist(),
                                                       np.asarray(step["beside"]).tolist(), strict=True)]

    def read(seed: int, ramp: Ramp | None) -> list[tuple[int, int]]:
        with contextlib.closing(train(seed, ramp)(ONE)) as stream:
            return draws(stream)

    first, *dealt = (read(seed, RAMP) for seed in range(4))
    assert len(first) == 48 and len(set(first)) == 6
    assert all(len(set(block)) == 1 for block in itertools.batched(first, 8))
    assert all(each == first for each in dealt)
    moved = [read(seed, None) for seed in range(4)]
    assert all(sorted(each) == sorted(first) for each in moved) and any(each != first for each in moved)
    for at in (1, 3):
        with contextlib.closing(train(0, RAMP)(ONE)) as saving:
            given = draws(itertools.islice(saving, at))
            state = saving.get_state()
        with contextlib.closing(train(0, RAMP)(ONE)) as resumed:
            resumed.set_state(state)
            assert given + draws(resumed) == first, at


@pytest.mark.parametrize("keeps", [False, True], ids=["dropped", "kept"])
def test_an_elastic_ramped_balanced_read_moves_its_batches_whole(keeps):
    """An elastic read of 20 records in batches of 8, shuffled three at a time and ramped: its batches move
    whole through every stage after the batch (`dew.data.balance._delivered_stream`). Dropping its remainder,
    it trains its two whole batches' 16 records whatever the shuffle draws; keeping it, a take of one batch
    takes one of the read's, the short one filled with marked repeats."""
    head = corpus(drawn(20, 3), elastic=True, passes=1)
    for seed in range(6):
        chain = head.batch(8, drop_remainder=not keeps, balance=WorkBalance(steps=1)).shuffle(seed, window=3)
        with contextlib.closing(opened(chain.take(1) if keeps else chain, elastic=True,
                                       ramp=RAMP)(ONE)) as stream:
            steps = list(itertools.islice(stream, 5))
        held = sorted(index for step in steps for index in real(step))
        if keeps:
            assert held in (list(range(8)), list(range(8, 16)), list(range(16, 20))), seed
            assert sum(len(ids(step)) for step in steps) == 8, seed
        else:
            assert held == list(range(16)), seed


def test_an_elastic_ramped_balanced_read_counts_each_example_once_and_names_its_delivery_order():
    """An elastic balanced read bounded to its 20 records, its short batch kept, ramped: where a shuffle moves
    its batches each example is counted once whatever is drawn first, none by the repeats
    (`dew.data.balance.marked`), and its positions name the order its balance deals (`derived.balance_order`),
    which a read no stage moves does not."""
    head = corpus(drawn(20, 3), elastic=True, passes=0).batch(
        8, drop_remainder=False, balance=WorkBalance(steps=1))
    for seed in range(4):
        train = opened(head.shuffle(seed, window=3), elastic=True, ramp=RAMP, examples=20)
        assert "balance_order" in stated(saved_at(train, 2), "derived")
        with contextlib.closing(train(ONE)) as stream:
            steps = list(itertools.islice(stream, 6))
        consumed = np.concatenate([np.asarray(step[EXAMPLES_CONSUMED]) for step in steps])
        valid = np.concatenate([np.asarray(step[VALID_ROWS], bool) for step in steps])
        assert int(consumed.sum()) == 20 and not consumed[~valid].any(), seed
    assert "balance_order" not in stated(saved_at(opened(head, elastic=True, ramp=RAMP, examples=20), 2),
                                         "derived")


@dataclasses.dataclass(frozen=True)
class FifthsRefused:
    """Every row but each fifth, which is refused (`Pipeline.filter_map`) and counted under its reason."""

    def __call__(self, held):
        return Rejected("fifth") if int(held["index"]) % 5 == 0 else held


def test_an_elastic_ramped_read_whose_batches_move_resumes_where_its_filter_had_refused_rows():
    """The counts such a read's position holds under the shuffle name the refusal's reason, which a fresh
    read's do not: it resumes at each step as it was read (row 17393's review)."""
    chain = (Pipeline(Memory(rows([index % 8 + 1
                                   for index in range(64)]))).repeat().filter_map(FifthsRefused())
             .batch(8, balance=WorkBalance(steps=1)).shuffle(9, window=2).elastic())
    given = resumed_pass(ramped(compile(chain, loading=READ), RAMP), 8, (2, 3, 5), ids)
    assert not any(index % 5 == 0 for step in given for index in step), given


class GrowingRead(pygrain.DatasetIterator):
    """Its parent's batches, its position gaining a field once it has read one, as a Grain stage of a chain's
    own may write it (`Pipeline.grain`)."""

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


def test_the_delivered_batches_resume_their_own_position_and_no_other():
    """The delivered batches' cursor (`dew.data.balance._WholeBatches`) restores its batches' position,
    whatever field their stages gained as they read (row 17477); one without its tag, the batches' own or a
    flat map's around them, is damage it refuses, never another plan's a relaxed resume starts again past
    (row 17497)."""
    delivered = _WholeBatches(Growing(pygrain.MapDataset.source(
        [[{"index": index}, {"index": index}] for index in range(6)]).to_iter_dataset()))
    read, again = delivered.__iter__(), delivered.__iter__()
    next(read)
    state = read.get_state()
    again.set_state(state)
    assert next(again) == next(read)
    for untagged in (state["parent"], {"parent": state["parent"], "next_index_in_buffer": 2}):
        with pytest.raises(ValueError) as refused:
            delivered.__iter__().set_state(untagged)
        assert not isinstance(refused.value, PlanChanged)


# --- the examples a reorder holds ------------------------------------------------------


def _part(held: dict, slots: slice) -> dict:
    """`held`, a packed window, keeping its `slots` alone, padding where the rest were."""
    size = len(np.asarray(held["id"]))
    mask = np.zeros(size, bool)
    mask[slots] = True
    return {name: np.where(mask, value, 0) if np.shape(value) == (size,) and np.issubdtype(
        np.asarray(value).dtype, np.number) else value for name, value in held.items()}


class Split:
    """A packed window as two rows, its first three quarters of slots and its last quarter, the examples it
    counts carried on the second (`dew.data.pipeline.CONSUMED`)."""

    def __call__(self, held: dict) -> list[dict]:
        cut = len(np.asarray(held["id"])) * 3 // 4
        return [_part(held, slice(0, cut)), _part(held, slice(cut, None))]


class SplitColumns:
    """`Split` as a batched step: a window's columns in, its two rows' columns out."""

    def __call__(self, columns: dict) -> dict:
        (held,) = [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
        parts = Split()(held)
        return {name: [part[name] for part in parts] for name in parts[0]}


LENGTHS = [3, 5, 2, 7, 4, 6, 1, 8, 2, 3, 5, 4, 6, 2, 7, 3]
"""Documents' lengths, each at most a window, packed whole into windows of 8 tokens."""
CUT = [3, 9, 5, 12, 2, 7, 11, 4, 6, 10, 8, 1, 5, 9, 3, 33]
"""Documents' lengths, which a concatenating pack of 4 tokens lays across windows."""
WHOLE = [*LENGTHS, 4]
"""Documents of 72 tokens, which a concatenating pack lays into nine whole windows of 8."""


def packed(lengths, size: int = 8, policy: str = "first-fit", passes: int | None = 1) -> Pipeline:
    """Documents of `lengths`, their ids 1 on, packed into windows of `size` tokens."""
    documents = [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(lengths)]
    held = Pipeline(Memory(documents))
    return (held if passes else held.repeat()).pack(size, fields=("id",), policy=policy)


def credited(steps, lengths) -> int:
    """The documents `steps`, each its shares' batches, credit: by each step no more than those whose every
    token is given."""
    delivered, consumed = collections.Counter(), 0
    for shares in steps:
        for batch in shares:
            tokens = np.asarray(batch["id"]).reshape(-1)
            delivered.update(tokens[tokens > 0].tolist())
            consumed += int(np.sum(batch.get(EXAMPLES_CONSUMED, 0)))
        assert consumed <= sum(delivered[index + 1] == length for index, length in enumerate(lengths))
    return consumed


def balance_of(steps: int) -> dict:
    return {"balance": WorkBalance(steps=steps)}


BOUNDED = {
    # A document laid across rows, its rows dealt out of their order.
    "a concatenating pack, balanced": (lambda: packed(CUT, 4, "concat").batch(4, **balance_of(2)), CUT),
    # A step making two rows of a window, whose count is on the second (row 17109).
    "split rows, balanced": (lambda: packed(LENGTHS).flat_map(Split()).batch(4, **balance_of(2)), LENGTHS),
    "split rows, shuffled": (
        lambda: packed(LENGTHS).flat_map(Split()).shuffle(3, window=8).batch(4), LENGTHS),
    "rows a batched step splits, balanced": (lambda: packed(LENGTHS).flat_map(
        SplitColumns(), batched=True, batch_size=1).batch(4, **balance_of(2)), LENGTHS),
    "rows a batched step splits, shuffled": (lambda: packed(LENGTHS).flat_map(
        SplitColumns(), batched=True, batch_size=1).shuffle(3, window=8).batch(4), LENGTHS),
    # Windows that reach the reorder out of the pack's order, a row a batch, so an early count shows.
    "a concatenating pack's split rows, balanced": (
        lambda: packed(CUT, 4, "concat").flat_map(Split()).batch(1, **balance_of(8)), CUT),
    "a concatenating pack's split rows, shuffled": (
        lambda: packed(CUT, 4, "concat").flat_map(Split()).shuffle(3, window=8).batch(1), CUT),
    # A batch a unit of its own (`dew.data.completion.BATCHES`).
    "split rows, their batches shuffled": (
        lambda: packed(LENGTHS).flat_map(Split()).batch(4).shuffle(3, window=2), LENGTHS),
}


@pytest.mark.parametrize("case", BOUNDED)
def test_a_bounded_read_credits_each_document_once_its_every_token_is_given(case):
    """A read bounded in examples that lays a document over several rows and gives them out of their order has
    consumed by each batch no document whose every token it has not given (`dew.data.completion.held`), and
    consumes each once; so does one counting its passes over a bounded run, through a balance that holds
    counts or passes them on."""
    chain, lengths = BOUNDED[case]
    reads = [(compile(chain(), read="streamed", loading=READ, examples=len(lengths)).train, lengths)]
    if case == "split rows, their batches shuffled":
        indexed = compile(chain(), read="memory", loading=READ, examples=len(lengths))
        # A ramp's first steps take half a batch: its counts sit on its last real row.
        reads += [(indexed.train, lengths), (ramped(indexed, Ramp(2, 2, 8)).train, lengths)]
    if case == "a concatenating pack, balanced":
        reads += [(compile(packed(WHOLE, policy=policy).repeat(1).batch(1, **balance_of(4)), read="streamed",
                           count_passes=True, steps=100, loading=READ).train, WHOLE)
                  for policy in ("first-fit", "concat")]
    for train, documents in reads:
        with contextlib.closing(train(ONE)) as stream:
            assert credited(([batch] for batch in stream), documents) == len(documents)


@pytest.mark.parametrize("reorder", ["balance", "global shuffle", "window shuffle"])
def test_an_indexed_read_split_and_reordered_credits_in_place_on_any_count_of_readers_and_resumes(reorder):
    """A memory read whose split windows are reordered holds each count in place
    (`dew.data.completion.released_in_place`): its order stays indexed, so two readers' rows of each step are
    one reader's, credit no document early between them, and a read saved part way resumes into the rest (row
    17109)."""
    chain = packed(LENGTHS).flat_map(Split())
    chain = {"balance": lambda: chain.batch(4, **balance_of(2)),
             "global shuffle": lambda: chain.shuffle(3).batch(4),
             "window shuffle": lambda: chain.shuffle(3, window=8).batch(4)}[reorder]()
    data = compile(chain, read="memory", loading=READ, examples=len(LENGTHS))

    def steps(partition) -> list[dict]:
        with contextlib.closing(data.train(partition)) as stream:
            return list(stream)

    def tokens(*batches) -> list[int]:
        return sorted(np.concatenate([np.asarray(batch["id"]).reshape(-1) for batch in batches]).tolist())

    whole, halves = steps(ONE), [steps(DataPartition(index, 2)) for index in (0, 1)]
    assert [tokens(batch) for batch in whole] == [tokens(*step) for step in zip(*halves, strict=True)]
    for read in ([[batch] for batch in whole], zip(*halves, strict=True)):
        assert credited(read, LENGTHS) == len(LENGTHS)
    resumed_pass(data, len(whole), (2,), lambda batch: np.asarray(batch["id"]).tolist())


def test_a_read_holds_no_count_past_its_marks_and_an_endless_one_releases_each_window_as_it_is_drawn():
    """A read whose expansion makes the examples it counts places its marks past its shuffle, whose rows then
    carry no count: it holds none, and its positions name no completion rule. An endless read counting its
    passes, a take after its window shuffle, holds each count as its window is drawn, never by reading its
    whole order first."""
    documents = [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(LENGTHS)]
    chain = (Pipeline(Memory(documents)).flat_map(Split()).shuffle(3, window=8).pack(8,
                                                                                     fields=("id",)).batch(4))
    marked = compile(chain, read="streamed", loading=READ, examples=2 * len(LENGTHS))
    assert "completion" not in stated(saved_at(marked.train, 2))
    endless = packed(LENGTHS, passes=None).flat_map(Split()).shuffle(3, window=8).take(40).batch(4)
    with contextlib.closing(compile(endless, read="memory", count_passes=True, steps=3,
                                    loading=READ).train(ONE)) as stream:
        batches = list(itertools.islice(stream, 3))
    assert len(batches) == 3 and all(EXAMPLES_CONSUMED in batch for batch in batches)


# --- the rules a position names ----------------------------------------------------------


def stated(state: bytes, field: str = "rules") -> dict:
    """The `field` (its rules, its derived facts) of every plan the position `state` holds, together."""
    return {name: fact for plan in _position.plans(state) for name, fact in dict(plan[field]).items()}


def restated(state: bytes, field: str, name: str, value=None) -> bytes:
    """The position `state`, each plan in it stating `value` under `name` of its `field`, or no `name`."""
    def walk(held):
        if isinstance(held, dict):
            if _position.STEP_PHASES in held:  # Its phase's own reader's position, as bytes.
                phase = held[_position.STEP_PHASES]
                own = restated(base64.b64decode(phase["position"]), field, name, value)
                return {_position.STEP_PHASES: {**phase, "position": base64.b64encode(own).decode()}}
            held = {key: walk(entry) for key, entry in held.items()}
            if isinstance(held.get("rules"), dict) and "identity" in held["rules"]:
                rest = {key: fact for key, fact in held[field].items() if key != name}
                held[field] = rest if value is None else {**rest, name: value}
        return [walk(entry) for entry in held] if isinstance(held, list) else held

    return json.dumps(walk(json.loads(state))).encode()


def refusal(stream, state: bytes) -> tuple[str, ...]:
    """What `stream` says differs as it refuses the position `state`."""
    with pytest.raises(PlanChanged) as refused:
        stream.set_state(state)
    return refused.value.differs


def bounded(chain: Pipeline):
    return compile(chain, read="streamed", loading=READ, examples=len(LENGTHS)).train


NAMED = {
    "a laid window's work, another": (
        lambda: compile(Pipeline(Memory(rows(drawn(40, 2)))).map(Laid()).batch(
            4, balance=WorkBalance(steps=3)), read="streamed", loading=READ).train, "rules", "balance_work",
        "first-document"),
    "a balance's dealing, unstated": (
        lambda: compile(Memory(rows(drawn(40, 2))).batch(4, balance=WorkBalance(steps=3)), read="streamed",
                        loading=READ).train, "rules", "balance", None),
    "an earlier dealing": (
        lambda: opened(corpus(drawn(40, 2)).batch(4, balance=WorkBalance(steps=3))), "rules",
        "balance",
        "row-shard-strata"),
    "an earlier dealing's finished phase": (
        lambda: two_phases(drawn(64, 2), (1, None), ramp=None), "rules", "balance", "row-shard-strata"),
    "an earlier dealing's active phase": (
        lambda: compile(Pipeline(Phases((Pipeline(Memory(rows(drawn(40, 2))), name="a").repeat(),
                                         Pipeline(Memory(rows(drawn(48, 4))), name="b").repeat()), (1, None)))
                        .batch(4, balance=WorkBalance(steps=2)), read="streamed", seed=0, loading=READ).train,
        "rules", "balance", "row-shard-strata"),
    "the steps a ramp deals": (
        lambda: opened(corpus(drawn(32, 8)).batch(8, balance=WorkBalance(steps=1)), ramp=RAMP),
        "derived", "balance_steps", None),
    "the order a balance delivers": (
        lambda: opened(corpus(drawn(20, 3), elastic=True).batch(8, balance=WorkBalance(steps=1))
                       .shuffle(0, window=3), elastic=True, ramp=RAMP), "derived", "balance_order", None),
    "how a reorder holds its counts": (
        lambda: bounded(packed(LENGTHS).flat_map(Split()).shuffle(3, window=8).batch(4)), "rules",
        "completion", None),
}


@pytest.mark.parametrize("case", NAMED)
def test_a_position_read_by_another_rule_is_refused_by_the_rules_name(case):
    """A position a read saved by another rule than this Dew's, or whose plan stated none, is refused naming
    the rule, never resumed into rows its windows would now give in another order; and the reader it was
    given to, a step into its read and in its first phase where the position is in the second, reads on as it
    stood, its own position unchanged."""
    make, field, name, value = NAMED[case]
    train = make()
    whole, state = steps_or_tokens(train, 5), saved_at(train, 2)
    assert name in stated(state, field)
    with contextlib.closing(train(ONE)) as running:
        assert value_of(next(running)) == whole[0]
        stood = running.get_state()
        assert any(name in differs for differs in refusal(running, restated(state, field, name, value)))
        assert running.get_state() == stood
        assert [value_of(batch) for batch in itertools.islice(running, 4)] == whole[1:]


def test_a_balance_reads_packed_rows_work_by_the_names_they_reach_the_batch_holding():
    """A balance naming no field reads its rows' work along the token field by the name the batch holds it,
    or its layout, under, past every column step: two corpora joined, one packed along `ids` and renamed to
    `text` with its layout, the other packed along `text`, read along `text`, where the join was refused as
    holding no field in common, and a read restored to a position it saved reads on the batches it would have
    given; a join renamed to `ids` read along `ids`, where it read the `text` its rows no longer hold; a pack
    whose `text` column was dropped and its layout kept still read along `text`. A field renamed away whose
    earlier name a second field took is read by the name it arrives under, the plan saying so, and by the
    earlier name where a position names no such rule, as the Dew that saved it read it."""
    from saved_share_reads import (
        apart_join,
        inventoried,
        masked_apart,
        overwritten,
        overwritten_validity,
        renamed_join,
        renamed_overwritten,
        renamed_packs,
        seen,
        two_fields,
    )

    assert balance.arriving_work(renamed_join()) == segmented("text")
    # Joined chains whose layouts were renamed apart, `text` held by both, read along `text` as an earlier
    # Dew read them, no rule stated (row 21342: each chain's renamed layout alone was offered, none common,
    # and the plan refused); a pack whose first field's layout was renamed reads that layout, the plan saying
    # so, and `text`, by its size, where a position names no such rule, the second field surviving beside it.
    apart, both = apart_join(), two_fields()
    assert balance.arriving_work(apart) == sized("text")
    assert "balance_fields" not in balance.balance_rules(apart)
    assert balance.row_work_of(WorkBalance(steps=2), both) == segmented("x")
    unnamed = frozenset({"balance_fields"})
    assert balance.row_work_of(WorkBalance(steps=2), both, unnamed) == balance.RowWork("text")
    # Segment ids renamed over another field's are that field's alone: `text`, whose own were overwritten, is
    # read by its size, no rule stated, or by its validity, renamed, the projected rule stated; a position
    # naming the carried names as the Dew that first recorded them read them reads `x`, as that Dew did.
    from dew.data.plan import earlier

    landed = frozenset({earlier("balance_fields", WorkBalance.ARRIVING)})
    validity = balance.RowWork("v", layout=(("attention_mask", "v_attention_mask"),))
    for chain, work in ((overwritten(), sized("text")), (overwritten_validity(), validity)):
        assert balance.arriving_work(chain) == work
        stated = WorkBalance.CARRIED if work.field == "v" else None
        assert balance.balance_rules(chain).get("balance_fields") == stated
        assert balance.row_work_of(WorkBalance(steps=2), chain, landed) == balance.RowWork("x")
    # No column of `text` left by that name, a position naming no rule reads `x`, as the Dew that saved it
    # carried it and named none (Code-12's review: it read `tokens`, unmarked); a fresh read reads `tokens`
    # and says so.
    moved = renamed_overwritten()
    assert balance.arriving_work(moved) == sized("tokens")
    assert balance.balance_rules(moved)["balance_fields"] == WorkBalance.CARRIED
    assert balance.row_work_of(WorkBalance(steps=2), moved, unnamed) == balance.RowWork("x")
    # Segment ids another field's rename gave the name of a later packed field's are read as that field's by
    # a position naming the carried names as the Dew that first recorded them read them, which took a pack's
    # windows to hold its every field's (row 21373), and as no field's own fresh; a mask renamed apart from
    # its segment ids beside another's renamed after them is `text`'s own, and a position naming the
    # projected names reads the other's, by the name (`WorkBalance.PROJECTED`).
    arriving, projected = ({earlier("balance_fields", reading)}
                           for reading in (WorkBalance.ARRIVING, WorkBalance.PROJECTED))
    assert balance.arriving_work(inventoried()) == sized("tokens")
    assert balance.row_work_of(WorkBalance(steps=2), inventoried(), frozenset(arriving)) == (
        balance.RowWork("ids"))
    apart_masks = masked_apart()
    assert balance.arriving_work(apart_masks) == balance.RowWork(
        "x", layout=((SEGMENTS_FIELD, "x_segment_ids"), ("attention_mask", "v_attention_mask")))
    assert balance.balance_rules(apart_masks)["balance_fields"] == WorkBalance.CARRIED
    assert balance.row_work_of(WorkBalance(steps=2), apart_masks, frozenset(projected)) == (
        balance.RowWork("x"))
    train = renamed_packs().train
    with positioned(train) as stream:
        given = [seen(batch) for batch in itertools.islice(stream, 5)]
    held = saved_at(train, 2)
    with positioned(train, state=held) as stream:
        assert [seen(batch) for batch in itertools.islice(stream, 3)] == given[2:]

    def documents(field: str, origin: int) -> Pipeline:
        return Pipeline(Memory([{field: np.full(3 + index % 5, origin + index, np.int32)}
                                for index in range(12)]))

    layout = ("segment_ids", "positions")
    renamed = concat([documents("text", 100).pack(16, fields=("text",)),
                      documents("text", 200).pack(16, fields=("text",))]).rename_columns(
        {f"text{part}": f"ids{part}" for part in ("", *(f"_{name}" for name in layout))})
    balanced = renamed.batch(4, balance=WorkBalance(steps=2))
    assert balance.arriving_work(balanced) == segmented("ids")
    with positioned(compile(balanced, seed=0, loading=READ).train) as stream:
        assert len(list(itertools.islice(stream, 2))) == 2
    unlaid = (Pipeline(Memory([{"text": np.full(4, 1, np.int32), "labels": np.full(4, 2, np.int32)}] * 6))
              .pack(16, fields=("text", "labels")).remove_columns("text")
              .remove_columns(*(f"labels_{name}" for name in layout)))
    assert balance.arriving_work(unlaid.batch(4, balance=WorkBalance())) == segmented("text")
    swapped = (Pipeline(Memory([{"text": np.full(4, 1, np.int32), "ids": np.full(4, 2, np.int32)}] * 6))
               .pack(16, fields=("text", "ids")).rename_columns(
                   {f"{old}{part}": f"{new}{part}" for old, new in (("text", "foo"), ("ids", "text"))
                    for part in ("", *(f"_{name}" for name in layout))}))
    chain, balanced_by = swapped.batch(4, balance=WorkBalance()), WorkBalance()
    assert balance.row_work_of(balanced_by, chain) == segmented("foo")
    assert balance.row_work_of(balanced_by, chain, frozenset({"balance_fields"})) == balance.RowWork("text")
    assert balance.balance_rules(chain)["balance_fields"] == WorkBalance.CARRIED


@dataclasses.dataclass(frozen=True)
class Unpickled(pygrain.MapTransform):
    """A row held as its pickled bytes, read back: a transform of the element as it is, which a record
    step of named fields is not."""

    def map(self, element: bytes) -> dict:
        return pickle.loads(element)


@pytest.mark.parametrize("held", ["missing", "bytes"])
def test_a_balanced_memory_read_whose_first_slot_states_no_columns_deals_its_rows(held):
    """Rows of one document each, unequal, held in memory, the first slot missing, which an indexed read
    leaves out, or every row held as bytes, which a step of the read decodes: the first slot says nothing of
    the columns, so the balance reads their work along `text` by its own name, its plan's rules stated without
    reading the first slot as a record of named fields, dealing each window of steps by those lengths, and a
    read restored to a position it saved reads on alike (row 21341: the first slot was read as the columns'
    record, and the read refused)."""
    lengths = drawn(32, 3)
    read = (Pipeline(Memory([None, *rows(lengths)])) if held == "missing" else Pipeline(
        Memory([pickle.dumps(each) for each in rows(lengths)])).map(Unpickled()))
    balanced = read.batch(4, balance=WorkBalance(steps=2))
    assert balance.arriving_work(balanced) == balance.RowWork("text")
    assert balance.balance_rules(balanced) == {"balance": WorkBalance.DEALING}
    train = opened(balanced)
    whole = steps_of(train, 8)
    assert_dealt(whole, lengths, steps=2)
    with positioned(train, state=saved_at(train, 2)) as stream:
        assert indices(stream, 6) == whole[2:]


@pytest.mark.parametrize("renamed", [{"text": "tokens", "text_segment_ids": "tokens_segment_ids"},
                                     {"text": "tokens"}], ids=["with_layout", "alone"])
def test_a_balanced_memory_read_whose_first_slot_is_missing_reads_text_by_the_name_a_rename_gives_it(renamed):
    """Rows of one document each, unequal, held in memory, the first slot missing, `text` renamed to `tokens`
    with its segment ids or alone: the columns unknown, the balance reads `text` by the name the rename gives
    it, its layout by that name, dealing each window by the segment ids renamed with it, or, where they kept
    their name, by each row's size, and a read restored to a position it saved reads on alike (row 21374: the
    rename was not followed, and the `text` the rows no longer held was read)."""
    lengths = drawn(32, 4)
    balanced = Pipeline(Memory([None, *rows(lengths)])).rename_columns(renamed).batch(
        4, balance=WorkBalance(steps=2))
    assert balance.arriving_work(balanced) == balance.RowWork("tokens")
    train = opened(balanced)
    whole = steps_of(train, 8)
    if "text_segment_ids" in renamed:
        assert_dealt(whole, lengths, steps=2)
    else:
        assert sorted(itertools.chain(*whole)) == list(range(32))
    with positioned(train, state=saved_at(train, 2)) as stream:
        assert indices(stream, 6) == whole[2:]


@pytest.mark.parametrize("joined", ["apart", "removed"])
def test_a_join_whose_chains_lay_text_out_apart_under_one_name_reads_the_text_they_share_by_its_size(joined):
    """Two chains joined whose rows hold the same columns, `text`, `x_segment_ids` and `x_attention_mask`: one
    lays its own `text` out in the segment ids and holds another field's mask beside them, the other lays it
    out in the mask and holds another's segment ids (`apart`). Their work under `x` shares no column of
    either's layout and no column holds `x`, so the balance reads the `text` both hold, by its size, and
    deals every row (row 21372's review: the join read its work under `x`, found no layout of it and
    refused). Two chains laying `text` out alike in `x_segment_ids`, which the join then removes
    (`removed`), leave `x` nothing too, and are read by their `text` alike (the review of that fix: the
    fallback was chosen before the join's own stages, and the join refused)."""
    if joined == "removed":
        lengths = drawn(16, 6)
        halves = [Pipeline(Memory(rows(lengths)[at:at + 8])).rename_columns(
            {"text_segment_ids": "x_segment_ids"}) for at in (0, 8)]
        balanced = concat(halves).remove_columns("x_segment_ids").batch(4, balance=WorkBalance(steps=2))
        assert balance.arriving_work(balanced) == balance.RowWork("text", layout=())
        assert sorted(itertools.chain(*steps_of(opened(balanced), 4))) == list(range(16))
        return
    lengths = drawn(16, 5)
    laid = [np.asarray([1] * length + [0] * (8 - length), np.int32) for length in lengths]
    segmented = Pipeline(Memory([{**row(index, lengths[index]), "other_attention_mask": np.ones(8, np.int32)}
                                 for index in range(8)])).rename_columns(
        {"text_segment_ids": "x_segment_ids", "other_attention_mask": "x_attention_mask"})
    masked = Pipeline(Memory([{"index": np.asarray(index), "text": np.ones(8, np.int32),
                               "text_attention_mask": laid[index], "other_segment_ids": np.ones(8, np.int32)}
                              for index in range(8, 16)])).rename_columns(
        {"text_attention_mask": "x_attention_mask", "other_segment_ids": "x_segment_ids"})
    balanced = concat([segmented, masked]).batch(4, balance=WorkBalance(steps=2))
    assert balance.arriving_work(balanced) == balance.RowWork("text", layout=())
    assert sorted(itertools.chain(*steps_of(opened(balanced), 4))) == list(range(16))


@dataclasses.dataclass(frozen=True)
class Masked(pygrain.MapTransform):
    """Each window's loss mask over `text`, a step that states the field it adds."""

    def declared(self, facts):
        fields = dict(facts.get("fields", {}))
        return {**facts, "fields": {**fields, "loss_mask": fields.get("text")}}

    def map(self, element: dict) -> dict:
        return {**element, "loss_mask": np.asarray(element["text"]) > 0}


def documents_in(batch, field: str) -> list[list[int]]:
    """Each row's documents along `field`, in order, each document's tokens one value of its own."""
    return [[int(token) for token in dict.fromkeys(row.tolist()) if token]
            for row in np.asarray(batch[field])]


@pytest.mark.parametrize("case", ["overwritten", "in_place", "declared"])
def test_a_pack_whose_columns_moved_deals_as_the_read_of_the_layout_it_holds(case):
    """A pack beside an `extra` field, `text`'s segment ids renamed and `extra`'s renamed over them (row
    21343: the overwritten ones' origin was kept, and `extra`'s documents read as `text`'s), or `extra`'s
    renamed over `text`'s where they stand (row 21372: the batch's `text_segment_ids`, `extra`'s, were read as
    `text`'s by their name), dealt as the pack holding no segment ids of `text`, by its size, the plan saying
    so where a position naming no rule reads otherwise; one packed, a step stating the loss mask it adds,
    then `text` and its layout renamed to `ids` (row 21344: past that step no rename was followed, and the
    `text` the rows no longer held was read), dealt as the pack balanced along `text`. A read restored to a
    position it saved reads on alike."""
    from saved_share_reads import overwritten

    if case in ("overwritten", "in_place"):
        packed = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                                   "extra": np.full(1 + index % 3, 300 + index, np.int32)}
                                  for index in range(12)])).pack(16, fields=("text",), along=(("extra", 16),))
        balanced = overwritten() if case == "overwritten" else packed.rename_columns(
            {"extra_segment_ids": "text_segment_ids"}).batch(4, balance=WorkBalance(steps=2))
        reference, field, read = packed.remove_columns("text_segment_ids", "text_positions"), "text", "text"
        stated = None if case == "overwritten" else WorkBalance.CARRIED
        assert balance.balance_rules(balanced).get("balance_fields") == stated
    else:
        reference = Pipeline(Memory([{"text": np.full(1 + index % 7, 100 + index, np.int32)}
                                     for index in range(32)])).pack(16, fields=("text",))
        balanced = reference.map(Masked()).rename_columns(
            {f"text{part}": f"ids{part}" for part in ("", "_segment_ids", "_positions")}).batch(
                4, balance=WorkBalance(steps=2))
        field, read = "text", "ids"

    def given(chain: Pipeline, name: str, state: bytes | None = None, count: int = 6) -> list:
        loader = compile(chain, seed=0, loading=READ)
        with positioned(loader.train, state=state) as stream:
            return [documents_in(batch, name) for batch in itertools.islice(stream, count)]

    assert balance.arriving_work(balanced) == (sized(read) if field == read else segmented(read))
    expected = given(reference.batch(4, balance=WorkBalance(steps=2, field=field)), field)
    assert given(balanced, read) == expected
    held = saved_at(compile(balanced, seed=0, loading=READ).train, 2)
    assert given(balanced, read, held, 4) == expected[2:]


@pytest.mark.parametrize(("columns", "field"), [
    ({"rename_columns": {"text": "ids"}}, "text"), ({"remove_columns": ("text",)}, "text"),
    ({"rename_columns": {"text": "ids", "text_segment_ids": "ids_segment_ids"}}, "ids")],
    ids=["renamed", "removed", "moved"])
def test_an_unpacked_corpus_whose_columns_moved_is_dealt_by_the_layout_it_holds(columns, field):
    """Rows of one document each, unequal, held in memory, their token column renamed or dropped and their
    segment ids kept, or both renamed: the balance reads their work from the segment ids they hold, under the
    name they hold them by, dealing each window of steps by those lengths, and a read restored to a position
    it saved reads on alike."""
    (step, argument), = columns.items()
    lengths = drawn(32, 2)
    held = corpus(lengths)
    chain = (held.rename_columns(argument) if step == "rename_columns" else held.remove_columns(*argument))
    balanced = chain.batch(4, balance=WorkBalance(steps=2))
    assert balance.arriving_work(balanced) == segmented(field)
    train = opened(balanced)
    whole = steps_of(train, 8)
    assert_dealt(whole, lengths, steps=2)
    with positioned(train, state=saved_at(train, 2)) as stream:
        assert indices(stream, 6) == whole[2:]


@pytest.mark.parametrize("name", saved_balances.SAVED)
def test_a_balance_of_laid_windows_a_main_saved_reads_on_as_that_main_dealt_it(name):
    """A balanced read of windows a step lays out, saved by a main that read each as one document and named no
    work in its positions (`saved_balances`: one global order, a share's own stream, phases of one order and
    of streams of their own, a grouped decision run's), reads on exactly the batches that main read next, and
    saves positions that name none and read on alike. Phases of one corpus follow what the earlier trained by
    the work it was dealt by, so no window of the pass is lost or trained twice; a phase the saved run had not
    begun is a new read. A new read is dealt by the documents, which its positions name (row 21133: every such
    position was refused)."""
    make, steps = saved_balances.SAVED[name]
    expected = saved_balances.NEXT[name]
    # The batches of the phase it stands in; those of a phase it had not begun are a new read's.
    own = 1 if name == "balanced_phases" else len(expected)
    saved = (Path(__file__).parent / f"fixtures/positions/v20/{name}.position").read_bytes()
    with positioned(make().train, state=saved) as reader:
        first, held = saved_balances.told(next(reader)), reader.get_state()
        rest = [saved_balances.told(batch) for batch in itertools.islice(reader, len(expected) - 1)]
    given = [first, *rest]
    assert given[:own] == expected[:own] and "balance_work" not in stated(held)
    assert sorted(itertools.chain(*given)) == sorted(itertools.chain(*expected))
    with positioned(make().train, state=held) as again:
        assert [saved_balances.told(batch) for batch in itertools.islice(again, len(rest))] == rest
    with positioned(make().train) as fresh:
        dealt = [saved_balances.told(batch) for batch in itertools.islice(fresh, steps + len(expected))]
        assert dealt[steps:][:own] != expected[:own]
        assert stated(fresh.get_state())["balance_work"] == WorkBalance.LAID


def value_of(batch) -> list:
    return np.asarray(batch["index" if "index" in batch else "id"]).tolist()


def steps_or_tokens(train, count: int) -> list:
    with contextlib.closing(train(ONE)) as stream:
        return [value_of(batch) for batch in itertools.islice(stream, count)]


@pytest.mark.parametrize("restart", [False, True], ids=["ramped", "phased, past a restart"])
def test_a_ramped_balanced_read_refusing_a_position_reads_on_as_it_stood(restart):
    """A ramped read asked to restore a position whose plan reads by another rule, one a restart shifted where
    it is phased, refuses it before any of its reads changes: its buffer, its count, its phases' readers and
    their shifts stand (`RampedStream.set_state`, `PhasedStream.set_state`)."""
    train = (two_phases(drawn(24, 11), (2, None)) if restart else
             opened(Memory(rows(drawn(48, 9))).batch(8, balance=WorkBalance(steps=1)).shuffle(9, window=2),
                    ramp=Ramp(4, 4, 12)))
    whole = steps_of(train, 6)
    with contextlib.closing(train(ONE)) as saving:
        if restart:
            saving.set_state(saving.restarted(1))
        indices(saving, 2)
        state = saving.get_state()
    with contextlib.closing(train(ONE)) as running:
        assert indices(running, 3) == whole[:3]
        refusal(running, restated(state, "rules", "identity", "another"))
        assert indices(running, 3) == whole[3:]


def plain(count: int, first: int = 0) -> list[dict]:
    return [{"index": np.asarray(index), "text": np.ones(8, np.int32)}
            for index in range(first, first + count)]


def materialized(dataset):
    """A Grain step of its own that holds its rows in memory, indexed, however they reach it."""
    return pygrain.MapDataset.source(list(dataset))


@pytest.mark.parametrize(("read", "stepped", "count", "names"), [
    ("streamed", True, 20, True), ("indexed", True, 20, False), ("indexed", False, 20, True),
    ("streamed", True, 16, False), ("indexed", False, 16, False)],
    ids=["streamed", "in order", "global", "streamed, its window dividing", "global, its window dividing"])
def test_a_position_names_the_windows_its_own_read_draws_and_a_resume_compares_them(read, stepped, count,
                                                                                     names):
    """A window shuffle drawn by index over an order that ends takes each pass's windows its own
    (`PassWindows`), and its positions name the rule (`rules.windows`) where its last window is short; one
    handed on as a stream, or whose window divides the order, draws as Grain's and names nothing. A position
    resumes into the batches after it, a fresh read's round-trips, and one naming otherwise is refused before
    the reader changes (`dew.data.plan.lowered_alike`)."""
    chain = Pipeline(Memory(plain(count)))
    chain = (chain.repeat(1).grain(materialized) if stepped else chain).shuffle(3, window=8).repeat().batch(4)
    data = compile(chain, read=read, loading=READ)
    whole = resumed_pass(data, 8, (2,), ids)
    assert sorted(itertools.chain(*whole[:count // 4])) == list(range(count))
    state = saved_at(data.train, 2)
    assert ("windows" in stated(state)) == names
    with contextlib.closing(data.train(ONE)) as running:
        assert isinstance(running, GlobalStream) != stepped
        running.set_state(running.get_state())
        assert indices(running, 3) == whole[:3]
        otherwise = restated(state, "rules", "windows", None if names else "pass-remainder")
        assert "rules.windows" in refusal(running, otherwise)
        assert indices(running, 2) == whole[3:5]
        running.set_state(state)
        assert indices(running, 6) == whole[2:]


def test_a_phased_read_refusing_a_later_phases_windows_reads_on_in_the_phase_it_stands_in():
    """One step into its first phase and asked to restore a position in the second naming no windows, a run
    reads on from its own step, its first phase's reader never moved to the end the position gave it (row
    17196). A restart past a finished phase read by other windows carries nothing of it, so its own cursor
    restores and reads on."""
    data = compile(phases(Phase(Pipeline(Memory(plain(20)), name="a").repeat().batch(4), Steps(2)),
                          Phase(Pipeline(Memory(plain(20, 100)), name="b").shuffle(3, window=8).repeat()
                                .batch(4))), read="indexed", loading=READ)
    whole = steps_of(data.train, 5)
    with contextlib.closing(data.train(ONE)) as running:
        assert indices(running, 1) == whole[:1]
        assert "rules.windows" in refusal(running, restated(saved_at(data.train, 3), "rules", "windows"))
        assert indices(running, 4) == whole[1:]
    ordered = opened(Pipeline(Phases((Pipeline(Memory(plain(20, 100)), name="b").shuffle(3,
                                                                                         window=8).repeat(),
                                      Pipeline(Memory(plain(20)), name="a").repeat()), (2, None))).batch(4))
    past = restated(saved_at(ordered, 3), "rules", "windows")
    with contextlib.closing(ordered(ONE)) as again:
        again.set_state(again.restarted(3, past))
        assert len(indices(again, 2)) == 2


def test_a_window_shuffle_names_its_pass_windows_only_where_it_draws_its_order_by_index():
    """A read filtered before its window shuffle, or streamed, hands it a stream and names no windows; past a
    Grain step that keeps its rows indexed a pass draws each row once; and a Grain step that reads its first
    row to configure itself is run on the read's own rows alone (`dew.data.plan.lowered_alike`)."""
    def shaped(dataset):
        width = np.asarray(dataset[0]["text"]).shape[0]
        return dataset.map(lambda held: {**held, "width": np.int32(width)})

    held = Pipeline(Memory(plain(20)))
    for chain, read in ((held.filter(kept), "indexed"), (held, "streamed")):
        data = compile(chain.shuffle(3, window=8).repeat().batch(4), read=read, loading=READ)
        assert "windows" not in stated(saved_at(data.train, 2))
    native = held.grain(lambda dataset: dataset.map(lambda each: each)).shuffle(3, window=8)
    assert sorted(int(each["index"]) for each in iterate(native, read="indexed", seed=0)) == list(range(20))
    with contextlib.closing(opened(held.grain(shaped).shuffle(3, window=8).take(5).batch(1))(ONE)) as stream:
        assert [np.asarray(batch["width"]).tolist() for batch in stream] == [[8]] * 5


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


@pytest.mark.parametrize("reorder", [
    lambda held: ordering.PassWindows(held, 8, 3),
    lambda held: ordering.Skipping(held, 0, ordering.Places.of([(2, 5)])),
    lambda held: balance.Delivered(held, pygrain.MapDataset.range(5).seed(1).shuffle(), 4),
], ids=["windows", "skipping", "delivered"])
def test_a_reorder_by_index_states_its_rows_spec_and_reads_them_batched(reorder):
    """An order an indexed read draws its rows in (`dew.data.ordering.Placed`) states its rows' spec, which a
    `Pipeline.grain` step reads, and a batched read gives the rows a read by each index does (row 17198)."""
    held = Stated(20)
    placed = reorder(held)
    assert gx.get_element_spec(placed) == gx.get_element_spec(held)
    batched = [int(each["index"]) for each in placed._getitems(list(range(len(placed))))]
    assert batched == [int(placed[index]["index"]) for index in range(len(placed))]
    assert len(set(batched)) == len(placed)


@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_a_balanced_read_gives_a_step_of_the_programs_own_its_fields_as_their_facts_state_them(packed):
    """A step of the program's own that states its facts (`Declares`), reading each shape in `fields` as a
    shape, before a batch balanced by its rows' work, over rows held in memory, which state no shapes, or
    packed into windows, which state theirs: the balance gives it each field it carries as the rows' facts
    state it, one of no stated shape held of none (`dew.data.facts.seeded`), never None for a shape; a
    fresh plan names the current reading (`WorkBalance.CARRIED`), weighing no earlier one, which gave a step
    None for each field's shape; and the read stacks every row (row 21559's review)."""
    from test_chain import TupleShapes

    rows = Memory([{"text": np.full(2 + index % 3, 200 + index, np.int32) if packed
                    else np.arange(4, dtype=np.int32) + index} for index in range(8)])
    shaped = (rows.pack(8, fields=("text",)) if packed else rows).map(TupleShapes())
    chain = shaped.batch(4, balance=WorkBalance(steps=2))
    assert balance.balance_rules(chain)["balance_fields"] == WorkBalance.CARRIED
    data = compile(chain, read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        read = [np.asarray(batch["text"]) for batch in itertools.islice(stream, 2)]
    assert [batch.shape for batch in read] == [(4, 8 if packed else 4)] * 2, read


def test_a_fresh_read_past_a_step_that_drops_a_packed_field_by_its_facts_balances_the_field_left():
    """A pack of `text` and `x`, then a step of the program's own that drops `text` and its layout, saying so
    by filtering the fields its facts map (`saved_share_reads.DropText`), in batches balanced by their
    windows' work, read afresh: the balance gives the step the pack's fields as the pack states them, so it
    drops `text`, and deals the windows by `x`, as the main that saved a position of it did, naming the
    current reading (row 21559's review: given `text` apart from that mapping, the step could not drop it,
    and the balance read the dropped field)."""
    import saved_share_reads

    chain = saved_share_reads.dropped_text()
    assert balance.balance_rules(chain)["balance_fields"] == WorkBalance.CARRIED
    data = compile(chain, seed=0, loading=saved_share_reads.READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        read = [saved_share_reads.seen(batch) for batch in itertools.islice(stream, 3)]
    assert read == saved_share_reads.NEXT["dropped_text"], read


@pytest.mark.parametrize("field", ["text", "txt", "caption"])
def test_a_tokenized_reads_work_is_balanced_alike_whether_its_first_slot_holds_a_record_or_none(field):
    """Rows of one document each under `field`, a name the tokenizer reads text by (`text.tokenize`), each
    of one length so they stack, in batches of four balanced by their work: held in memory with a first slot
    missing, which says nothing of the columns, they read exactly as the same rows held whole, the work read
    along the tokens `text` holds past the tokenizer, whose ids have no fixed shape (row 21559: the
    tokenizer's leaving `text` of no fixed shape was read as removing the column, and the read refused; its
    review: ids it made under `text` from another field were of no origin, and the read refused where the
    first slot held a record)."""
    documents = [{field: f"document {index:02d}"} for index in range(16)]

    def read(rows: list) -> list[list[int]]:
        chain = Memory(rows).map(text.tokenize()).batch(4, balance=WorkBalance(steps=2))
        data = compile(chain, read="indexed", seed=0, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return [np.asarray(batch["text"]).tolist() for batch in itertools.islice(stream, 4)]

    whole = read(documents)
    assert read([None, *documents]) == whole and len(whole) == 4, whole


class _Counted(Memory):
    """Rows held in memory whose count the read states (`dew.data.pipeline.Stated`), as a store does."""

    def stated(self):
        return {"rows": len(self.values)}


@dataclasses.dataclass(frozen=True)
class TextKeptAt(pygrain.MapTransform):
    """A step that says it keeps `text` of rows stated `rows`, and drops it of rows stated otherwise, whatever
    shape it holds (`dew.data.facts.removed`)."""

    rows: int

    def declared(self, stated):
        return stated if stated.get("rows") == self.rows else removed(stated, "text")

    def map(self, element: dict) -> dict:
        return element


@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_a_balanced_join_gives_the_steps_past_it_its_members_counts_added(read):
    """A join of two chains, each a read stating eight rows (a join of chains, not of stores, which one store
    joins), past it a step keeping `text` only of rows stated sixteen, balanced by its rows' work: the
    balance gives the step the join's sixteen rows, its members' counts added, so its work is read along
    `text` and every row is dealt once; the step keeping it only of rows stated eight, a member's count, keeps
    none, and no work is read (row 21657: the balance merged a join's facts as a mixture's, its counts not
    added; row 21712: its witness read the facts alone, not what the balanced read gave the step; row 21739:
    its step dropped `text` of a fixed shape alone, which the rows held of none, and kept it of any count);
    read by index or as a stream (row 21788: a stream's join was given none of its stores' stated rows)."""
    rows = [[{"index": np.asarray(start + index), "text": np.full(4, start + index + 1, np.int32)}
             for index in range(8)] for start in (0, 8)]

    def balanced(kept: int) -> Pipeline:
        joined = concat([Pipeline(_Counted(rows[0])), Pipeline(_Counted(rows[1]))]).map(TextKeptAt(kept))
        return joined.batch(4, balance=WorkBalance(steps=2))

    with pytest.raises(ValueError):
        balance.arriving_work(balanced(8))
    assert balance.arriving_work(balanced(16)).field == "text"
    data = compile(balanced(16), read=read, loading=READ)
    assert sorted(itertools.chain(*steps_of(data.train, 4))) == list(range(16))


def test_a_balanced_join_of_caption_chains_tokenized_past_it_is_read_along_the_text_it_makes():
    """A join of two chains of captions, tokenized past the join, balanced by its rows' work: read along the
    `text` the tokenizer makes past the join, as a single chain tokenized so is, every row dealt once (row
    21707: the join's candidates were read before the tokenizer made `text`, and the read refused)."""
    captions = [[{"caption": f"caption {start + index:02d}"} for index in range(8)] for start in (0, 8)]
    joined = concat([Pipeline(Memory(captions[0])), Pipeline(Memory(captions[1]))]).map(text.tokenize())
    data = compile(joined.batch(4, balance=WorkBalance(steps=2)), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        read = [np.asarray(batch["text"]).tolist() for batch in itertools.islice(stream, 4)]
    assert len(read) == 4 and all(len(batch) == 4 for batch in read), read
    assert len({tuple(row) for batch in read for row in batch}) == 16, read
