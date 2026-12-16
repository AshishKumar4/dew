"""A packed read's rows dealt among a step's microbatches by their attention work (`dew.data.WorkBalance`)."""

import collections
import contextlib
import itertools
import json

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


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balanced_read_resumed_from_any_of_its_saved_states_gives_the_batches_it_would_have(read):
    """A read batched with a balance, saved after any of its batches, inside a balance window or at its end,
    and resumed from that state, gives the batches the uninterrupted read gives after it: a streamed read
    from the window's start, the rows given of it and the window's count (`dew.data.balance`), an indexed
    one from its place in the order."""
    data = compile(Memory(rows(40)).batch(4, balance=WorkBalance(split=2, steps=3)), read=read, loading=READ)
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
        4, balance=WorkBalance(split=2, steps=2))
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
    data = compile(Memory(rows(40)).batch(4, balance=WorkBalance(split=2, steps=3)), read="streamed",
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
    import jax

    from dew.batch import coordinates

    segments = np.asarray(row["text_segment_ids"])[None]
    positions = np.where(segments > 0, np.arange(segments.shape[1]), 0).astype(np.int32)
    built = coordinates(segments=segments, positions=positions, max_segments=8, right_padded=True, xp=np)
    rest = {name: value for name, value in row.items() if name != "text_segment_ids"}
    return {**rest, "text_coordinates": jax.tree.map(lambda leaf: leaf[0], built)}


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balance_reads_a_laid_rows_documents_as_it_reads_a_flat_rows(read):
    """Rows laid out as a coordinated batch holds them (`text_coordinates`, as a prepared packed read's are
    rebatched) are balanced by the work their documents hold, as the same rows with flat segment ids are
    (`row_work` through `dew.batch.token_layout`): one order, each row once over whole balance windows, and
    a laid read saved part way resumes into the rest of it."""
    flat = rows(40, [(index * 5) % 8 + 1 for index in range(40)])

    def read_of(records):
        chain = Memory(records).batch(4, balance=WorkBalance(split=2, steps=3))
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


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_balanced_batch_deals_each_steps_rows_among_its_microbatches_by_their_work(read):
    """A read batched with a balance (`Pipeline.batch(balance=...)`) gives each window of two steps its own
    rows, each step's two microbatches (its even rows and its odd ones) each of one stratum of the window's
    work, whether it reads its rows by index or as a stream."""
    data = compile(Memory(rows(16)).batch(4, balance=WorkBalance(split=2, steps=2)), read=read, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        steps = [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]
    for window in range(2):
        held = sorted(range(window * 8, window * 8 + 8), key=lambda index: (index % 8, index))
        stratum = {index: at // 2 for at, index in enumerate(held)}
        dealt = steps[window * 2:window * 2 + 2]
        assert sorted(itertools.chain(*dealt)) == list(range(window * 8, window * 8 + 8)), steps
        assert all(stratum[step[0]] == stratum[step[2]] and stratum[step[1]] == stratum[step[3]]
                   for step in dealt), steps


def test_a_balanced_read_bounded_in_examples_counts_each_once_its_every_row_is_given():
    """A read bounded in examples whose concatenating pack lays documents across rows, its batch balanced:
    by each batch it gives, it has consumed no document whose every row it has not given
    (`dew.data.completion`), and it consumes each once."""
    lengths = [3, 9, 5, 12, 2, 7, 11, 4, 6, 10, 8, 1, 5, 9, 3, 33]
    documents = [{"id": np.full(length, index + 1, np.int32)} for index, length in enumerate(lengths)]
    chain = Pipeline(Memory(documents)).pack(4, fields=("id",), policy="concat")
    data = compile(chain.batch(4, balance=WorkBalance(split=2, steps=2)), read="streamed", loading=READ,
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
    (`WorkBalancedRows`): each step holds one set of rows whether one reader reads it or two, so a run
    saved on two readers resumes on one training the steps it would have."""
    # Lengths of no order of the rows', so no reader's share ranks its rows as the whole order ranks them.
    lengths = np.random.default_rng(1).integers(1, 9, 32)
    data = compile(Memory(rows(32, lengths)).batch(4, balance=WorkBalance(split=2, steps=2)), read="indexed",
                   loading=READ)

    def steps(partition: DataPartition) -> list[list[int]]:
        with contextlib.closing(data.train(partition)) as stream:
            return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 8)]

    whole = [sorted(step) for step in steps(DataPartition())]
    first, second = steps(DataPartition(0, 2)), steps(DataPartition(1, 2))
    assert [sorted(left + right) for left, right in zip(first, second, strict=True)] == whole


def test_a_phase_continuing_a_balanced_corpus_trains_each_of_its_rows_once():
    """Two phases of one corpus read in one global order and batched with a balance, the first ending inside
    a balance window: the second continues the corpus past the rows the first trained as the balance dealt
    them (`compile._drawn_order`), so no row trains twice."""
    from dew.data.pipeline import Phases

    phased = [Pipeline(Memory(rows(64)), name="docs").repeat() for _ in range(2)]
    data = compile(Pipeline(Phases(tuple(phased), (3, None))).batch(4, balance=WorkBalance(split=2, steps=2)),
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
    the maps run before the rows' work is read, each step's two microbatches (its even rows and its odd
    ones) each one stratum of its window's work, and two readers' rows of a step are the step one reader
    reads."""
    records = [{"index": np.asarray(index), "length": np.asarray(index % 8 + 1)} for index in range(32)]
    # A filter makes the read one of a stream its readers each read whole (`Pipeline.elastic`); the map after
    # it runs on each reader's own rows unless the balance reads what it makes.
    chain = (Pipeline(Memory(records)).repeat().filter(kept).map(texted)
             .batch(4, balance=WorkBalance(split=2, steps=2)))

    def steps(partition: DataPartition) -> list[list[int]]:
        with contextlib.closing(compile(chain.elastic(), loading=READ).train(partition)) as stream:
            return [np.asarray(batch["index"]).tolist() for batch in itertools.islice(stream, 4)]

    read = steps(DataPartition())
    for window in range(2):
        held = sorted(range(window * 8, window * 8 + 8), key=lambda index: (index % 8, index))
        stratum = {index: at // 2 for at, index in enumerate(held)}
        assert all(stratum[step[0]] == stratum[step[2]] and stratum[step[1]] == stratum[step[3]]
                   for step in read[window * 2:window * 2 + 2]), read
    first, second = steps(DataPartition(0, 2)), steps(DataPartition(1, 2))
    assert [sorted(left + right) for left, right in zip(first, second, strict=True)] == [
        sorted(step) for step in read]
