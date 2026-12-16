"""A packed read's rows dealt among a step's row shards by their attention work (`dew.data.WorkBalance`)."""

import collections
import contextlib
import functools
import itertools
import json

import jax
import numpy as np
import pytest

from dew.batch import EXAMPLES_CONSUMED
from dew.data import Loading, Memory, WorkBalance
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline
from dew.data.sources import Files

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def rows(count: int, lengths=None) -> list[dict]:
    """`count` rows of 8 tokens, row `i` one document of `lengths[i]` of them (`i % 8 + 1` where None), the
    rest padding: its work that length squared."""
    held = [index % 8 + 1 for index in range(count)] if lengths is None else [int(each) for each in lengths]
    return [{"index": np.asarray(index), "text": np.ones(8, np.int32),
             "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}
            for index, length in enumerate(held)]


def assert_dealt(given: list[list[int]], length, steps: int, shards: int = 1) -> None:
    """`given`, the rows (by index) of each step a share's balanced read gave over `shards` row shards (each
    its consecutive rows), its windows of `steps` steps whole, of rows whose work grows with
    `length(index)`: each step takes one row of each `steps` of like rank in its window, and each place on
    a shard holds a stratum of like work, the step's `shards` rows of that rank (one shard: the step's rows
    given by rank)."""

    def ranked(held):
        return sorted(held, key=lambda index: (length(index), index))

    for start in range(0, len(given), steps):
        window = given[start:start + steps]
        whole = ranked([index for step in window for index in step])
        blocks = [set(whole[at:at + steps]) for at in range(0, len(whole), steps)]
        for step in window:
            assert all(len(block & set(step)) == 1 for block in blocks), (window, blocks)
            order, places = ranked(step), len(step) // shards
            assert all({step[shard * places + at] for shard in range(shards)}
                       == set(order[at * shards:(at + 1) * shards]) for at in range(places)), (step, shards)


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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balanced_batch_holds_like_work_in_each_microbatch_on_every_device_at_any_split(read):
    """A read batched with a balance, which names no split, read on a mesh of the run's row shards (four
    devices where it has them, two GPUs on a pair's node) as a trainer reads it (its partition the mesh's,
    `DataPartition.of`), each step placed on the devices as a step takes its batch and cut into microbatches
    as a step cuts it (`dew.training.distributed.microbatch`): at every split the devices' rows allow, each
    microbatch holds rows of like work on every device, the same strata of its step's ranked rows; each
    window's steps hold like work (`assert_dealt`), whether the read reads its rows by index or as a
    stream."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.mesh import batch_axes
    from dew.training.distributed import microbatch

    shards = min(4, jax.device_count())
    lengths = np.random.default_rng(3).integers(1, 9, 64)
    mesh = jax.make_mesh((shards,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:shards])
    partition = DataPartition.of(mesh)
    assert (partition.count, partition.row_multiple) == (1, shards), partition
    data = compile(Memory(rows(64, lengths)).batch(16, balance=WorkBalance(steps=2)), read=read, loading=READ)
    with contextlib.closing(data.train(partition)) as stream:
        given = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]
    assert_dealt(given, lambda index: lengths[index], steps=2, shards=shards)
    sharding = NamedSharding(mesh, PartitionSpec(batch_axes(mesh)))
    places = 16 // shards
    for step in given:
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


def test_a_phase_continuing_a_balanced_corpus_trains_each_of_its_rows_once():
    """Two phases of one corpus read in one global order and batched with a balance, the first ending inside
    a balance window: the second continues the corpus past the rows the first trained as the balance dealt
    them (`compile._drawn_order`), so no row trains twice."""
    from dew.data.pipeline import Phases

    phased = [Pipeline(Memory(rows(64)), name="docs").repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), (3, None))).batch(4, balance=WorkBalance(steps=2)),
                   read="memory", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        trained = [index for batch in itertools.islice(stream, 8)
                   for index in np.asarray(batch["index"]).tolist()]
    assert len(trained) == len(set(trained)) == 32, trained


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


@pytest.mark.parametrize("elastic", [False, True], ids=["global", "elastic"])
def test_a_ramped_balanced_read_resumes_inside_a_batch_only_over_the_row_shards_that_dealt_it(elastic):
    """A balanced read ramped from 4 records a step to its batch of 8 (`Ramp`), whose first steps each read
    half a batch its balance dealt over the reader's row shards: saved inside that batch, it resumes into
    the rows the uninterrupted read gives over the same row shards, and over others it is refused naming the
    topology (`topology.balance`), which deal the rest of that batch's rows otherwise; saved at a batch's
    end, it resumes over other row shards into the rows of the steps the uninterrupted read gives, a step's
    rows one set over any (`dew.data.ramp.RampedStream`)."""
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    lengths = np.random.default_rng(5).integers(1, 9, 32)
    balance = WorkBalance(steps=1)
    if elastic:
        records = [{"index": np.asarray(index), "length": np.asarray(length)}
                   for index, length in enumerate(lengths)]
        data = compile((Pipeline(Memory(records)).repeat().filter(kept).map(texted).batch(8, balance=balance)
                        .elastic()), loading=READ)
    else:
        data = compile(Memory(rows(32, lengths)).batch(8, balance=balance), read="indexed", loading=READ)
    train = ramped(data, Ramp(start=4, increment=4, samples=8)).train
    one, two = DataPartition(), DataPartition(row_multiple=2)

    def given(stream, count):
        return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, count)]

    with contextlib.closing(train(one)) as stream:
        whole = given(stream, 5)
    assert [len(step) for step in whole] == [4, 4, 8, 8, 8], whole
    for at in (1, 2):
        with contextlib.closing(train(one)) as saving:
            assert given(saving, at) == whole[:at]
            state = saving.get_state()
        with contextlib.closing(train(one)) as resumed:
            resumed.set_state(state)
            assert given(resumed, 5 - at) == whole[at:], at
        with contextlib.closing(train(two)) as other:
            if at == 1:
                with pytest.raises(PlanChanged) as refused:
                    other.set_state(state)
                assert "topology.balance" in refused.value.differs, refused.value.differs
            else:
                other.set_state(state)
                assert [sorted(step) for step in given(other, 3)] == [sorted(step) for step in whole[2:]]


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


def plan_rules(state: bytes) -> list[dict]:
    """The rules every plan a saved position holds names (`dew.data.plan.Plan.rules`)."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("rules"), dict):
                found.append(value["rules"])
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


def indices(stream, count: int) -> list[list[int]]:
    """The rows (by index) of `stream`'s next `count` steps."""
    return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, count)]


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
