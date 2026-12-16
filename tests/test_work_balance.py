"""A packed read's rows dealt among a step's microbatches by their attention work (`dew.data.WorkBalance`)."""

import collections
import contextlib
import itertools

import grain.python as pygrain
import numpy as np
import pytest

from dew.batch import EXAMPLES_CONSUMED
from dew.data import Loading, Memory, WorkBalance
from dew.data.balance import WorkBalanced, balanced_order
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def rows(count: int, lengths=None) -> list[dict]:
    """`count` rows of 8 tokens, row `i` one document of `lengths[i]` of them (`i % 8 + 1` where None), the
    rest padding: its work that length squared."""
    held = [index % 8 + 1 for index in range(count)] if lengths is None else [int(each) for each in lengths]
    return [{"index": np.asarray(index), "text": np.ones(8, np.int32),
             "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}
            for index, length in enumerate(held)]


def test_a_balanced_window_gives_each_microbatch_one_stratum_and_each_step_alike_work():
    """Over a window of three steps of eight rows in two microbatches, each step's microbatch holds the
    rows of one stratum of the window's work, on each of two shares alike, and the steps' work is alike: a
    light stratum paired with a heavy one."""
    works = [int(work) for work in np.random.default_rng(0).permutation(24)]
    stratum = {place: works[place] // 4 for place in range(24)}
    for shares in (1, 2):
        order = balanced_order(works, 8, WorkBalance(split=2, steps=3), 0, shares=shares)
        assert sorted(order) == list(range(24))
        for step in range(3):
            dealt = order[step * 8:(step + 1) * 8]
            # Global row `at` is share `at % shares`'s row `at // shares`, of microbatch `(at // shares) % 2`.
            held = [{stratum[place] for at, place in enumerate(dealt) if (at // shares) % 2 == part}
                    for part in range(2)]
            assert all(len(strata) == 1 for strata in held), (shares, step, held)
        assert {sum(works[place] for place in order[step * 8:(step + 1) * 8]) for step in range(3)} == {92}


def test_a_balanced_stream_resumed_from_any_of_its_states_gives_the_rows_it_would_have():
    """A balanced stream's windows each give their own rows reordered, its last rows short of a step in
    order; resumed from the state it saved before any of its rows, it gives the rows it would have."""
    source = pygrain.MapDataset.source(rows(19)).to_iter_dataset()
    balanced = WorkBalanced(source, WorkBalance(split=2, steps=2), 4, "text")
    whole = [int(row["index"]) for row in balanced]
    assert sorted(whole[:8]) == list(range(8)) and sorted(whole[8:16]) == list(range(8, 16))
    assert whole[16:] == [16, 17, 18] and whole[:16] != list(range(16)), whole
    for at in range(len(whole) + 1):
        given = iter(balanced)
        head = [int(row["index"]) for row in itertools.islice(given, at)]
        resumed = iter(balanced)
        resumed.set_state(given.get_state())
        assert head + [int(row["index"]) for row in resumed] == whole, at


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
    # A filter makes the read one of a stream its readers each read whole (`Pipeline.elastic`); the map after it
    # runs on each reader's own rows unless the balance reads what it makes.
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
