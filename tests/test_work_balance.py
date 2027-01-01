"""A packed read's rows dealt among a step's row shards by their attention work (`dew.data.WorkBalance`), the
counts a reorder holds, and the rules a read's positions name."""

import collections
import contextlib
import dataclasses
import functools
import itertools
import json
from typing import ClassVar

import grain.python as pygrain
import jax
import numpy as np
import pytest
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from resumed_support import resumed_pass

from dew import _position
from dew.batch import EXAMPLES_CONSUMED, VALID_ROWS
from dew.data import Loading, Memory, WorkBalance, balance, concat, text
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Ramp
from dew.data.pipeline import LAID_DOCUMENTS, Phases, Pipeline
from dew.data.ramp import ramped
from dew.data.sources import Files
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


# --- the steps after a balanced batch -------------------------------------------------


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


# --- the rules a position names ----------------------------------------------------------


def stated(state: bytes, field: str = "rules") -> dict:
    """The `field` (its rules, its derived facts) of every plan the position `state` holds, together."""
    return {name: fact for plan in _position.plans(state) for name, fact in dict(plan[field]).items()}
