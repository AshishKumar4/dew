"""The chain surface: stores carry the verbs, mix reads members of every kind, holdout splits by identity."""

import collections
import contextlib
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest
from data_support import Questioned
from resumed_support import positioned

from dew.data import Dataset, Loading, Memory, concat, mix
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import ObjectiveData, Rejected

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


def rows(origin: str, count: int = 64) -> list[dict]:
    return [{"origin": origin, "i": index} for index in range(count)]


class ThirdQuestionRefused:
    """An objective's step after `Questioned` that refuses each record's third question's row."""

    identity = "third-question-refused@1"
    rejects = True

    def __call__(self, row):
        return Rejected("third question") if int(row["question"]) == 2 else row


def _same(row):
    return row


def _kept_rows(rows):
    """A Grain step of a mixture's own that keeps every row."""
    return rows.map(_same)


def _members_asked(read: str, *, native: bool = False) -> Dataset:
    """Two corpora named left and right, 12 records each (ids 1 to 12 and 101 to 112), mixed alike (a
    stream's mix shuffled), each record's `id % 3 + 1` questions refused at the third (`Questioned`,
    `ThirdQuestionRefused`) after the mix, as `read` reads them; behind a Grain step of the mixture's own
    that keeps every row (`native`)."""
    corpora = [Memory([{"id": np.int32(start + index)} for index in range(12)], shard_rows=4).named(name)
               for name, start in (("left", 1), ("right", 101))]
    chain = mix(corpora)
    if native:
        chain = chain.grain(_kept_rows, identity="kept@1")
    return (chain.shuffle(seed=5, window=8) if read == "streamed" else chain).batch(2)


def _member_counts(batches, statistics) -> dict[str, tuple[int, int, int, int]]:
    """Each member's examples read, the rows its counters say it delivered and refused, and the examples
    whose last row was refused, by the ids of the rows its batches delivered: every record delivers its
    first question, so the records read are the ids delivered, those of three questions refused at the
    third."""
    seen = {int(identity) for batch in batches for identity in np.asarray(batch["id"])}
    counts = {}
    for name, members in (("left", range(1, 13)), ("right", range(101, 113))):
        read = {identity for identity in members if identity in seen}
        refused = sum(identity % 3 == 2 for identity in read)
        counts[name] = (len(read), statistics.get(f"data/rows/{name}", 0),
                        statistics.get(f"data/rejected/{name}/third question", 0), refused)
    return counts


@pytest.mark.parametrize(("read", "workers", "native"), [
    ("indexed", 0, False), ("indexed", 2, True), ("streamed", 0, True), ("streamed", 2, False)])
def test_a_bounded_mixture_counts_each_members_examples_where_its_rows_are_delivered(read, workers, native):
    """A mixture of two named corpora read bounded to 18 of their records, behind a Grain step of its own
    or not, through an objective's questions and a step after the mix that refuses each record's third
    question: each member's rows (data/rows) are its own source examples whose last rows were delivered by
    each batch, and its rejections the third questions refused of its own records, under its name, so its
    rows and the examples it counts refused are the records it read; no refusal is the mixture's (row
    3312). Its position saved after three batches, restored, delivers the batches after them and ends with
    the same counts."""
    objective = ObjectiveData(train=(Questioned(), ThirdQuestionRefused()))
    data, resuming = (compile(_members_asked(read, native=native), objective=objective, read=read,
                              loading=dataclasses.replace(READ, workers=workers), examples=18)
                      for _ in range(2))
    batches, states = [], []
    with positioned(data.train) as stream:
        for batch in stream:
            batches.append(batch)
            states.append(stream.get_state() if len(batches) == 3 else None)
            # By each batch, no member is counted a record whose last row is not yet delivered.
            for name, (_, rows, _, _) in _member_counts(batches, data.statistics()).items():
                assert rows <= _completed(batches, name), name
        statistics = data.statistics()
    counts = _member_counts(batches, statistics)
    for name, (examples, rows, rejected, refused) in counts.items():
        assert (rows, rejected) == (examples - refused, refused), name
    assert sum(examples for examples, *_ in counts.values()) == 18
    assert not [name for name in statistics if name.startswith("data/rejected/mixture")]
    with positioned(resuming.train, state=states[2]) as restored:
        again = [np.asarray(batch["id"]).tolist() for batch in restored]
        resumed = resuming.statistics()
    assert again == [np.asarray(batch["id"]).tolist() for batch in batches[3:]]
    assert {name: value for name, value in resumed.items() if name.startswith("data/r")} == {
        name: value for name, value in statistics.items() if name.startswith("data/r")}


def _completed(batches, name: str) -> int:
    """The records of member `name` whose every question the batches delivered, none refused: each record
    of `id % 3 + 1` questions, the third of three refused."""
    delivered = collections.Counter(int(identity) for batch in batches
                                    for identity in np.asarray(batch["id"]))
    members = range(1, 13) if name == "left" else range(101, 113)
    return sum(identity % 3 != 2 and delivered[identity] == identity % 3 + 1 for identity in members)


def _kept(row) -> bool:
    return True


def group_firsts(columns: dict[str, list]) -> dict[str, list]:
    """A batched step that keeps its rows, each row given its group's first `i`: what it makes of a row
    depends on the group it is read in."""
    return {"group": [columns["i"][0]] * len(columns["i"])}


def group_rows(loader, partition=None):
    with contextlib.closing(loader.train(partition or DataPartition())) as reader:
        return [(int(i), int(group)) for batch in itertools.islice(reader, 12)
                for i, group in zip(np.ravel(batch["i"]), np.ravel(batch["group"]), strict=True)]


@pytest.mark.parametrize(("read", "workers", "shuffled"), [
    ("indexed", 0, {}), ("memory", 0, {}), ("indexed", 1, {}), ("indexed", 2, {}),
    ("indexed", 0, {"window": 8}), ("memory", 0, {"window": 8}), ("memory", 0, {"window": None})])
def test_a_batched_map_that_keeps_its_rows_groups_the_order_whatever_reads_it(read, workers, shuffled):
    """A batched map that keeps its rows groups the order's own consecutive records, so its rows are the
    same read by one share or by two, each share's rows a part of the one read's, every row its own group's,
    and an unshuffled read stays a global order (row 9007: grouped after the share cut, each share grouped its
    own records); read through worker processes, each making its own groups (row 10781: the groups' lock and
    cached futures failed to pickle), and under a shuffle after it, in a window or whole over a memory read
    (row 9784: the shuffle made each share group its own strided records)."""
    grouped = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4)
    chain = (grouped.shuffle(seed=1, **shuffled) if shuffled else grouped).batch(2)
    loader = compile(chain, read=read, loading=dataclasses.replace(READ, workers=workers))
    expected = [(index, index // 4 * 4) for index in range(24)]
    whole = group_rows(loader)
    assert (sorted(whole) if shuffled else whole) == expected
    parts = [group_rows(loader, DataPartition(rank, 2)) for rank in range(2)]
    assert all(len(part) == 12 for part in parts) and sorted(parts[0] + parts[1]) == expected
    assert shuffled or (loader.plan is not None and loader.plan.lowering == "global")


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_read_cut_per_share_draws_each_row_of_a_share_once_a_pass_in_an_order_of_its_own(read):
    """A training read cut per share (a filter after its shuffle) whose chain repeats nowhere repeats each
    share past the whole shuffle it begins with: each pass draws each of the share's rows once, in an order
    of its own, as `shuffle(seed).repeat()` reads them; so does each shuffled member of a mix, and a
    concatenation shuffled whole. A shuffle of the share's endless repeat drew them with replacement, 24
    to 28 of 40 rows a pass."""
    def corpus(origin: int, count: int) -> Memory:
        return Memory([{"i": np.int64(100 * origin + index)} for index in range(count)])

    one, two = DataPartition(), DataPartition(1, 2)
    chains = ((corpus(0, 12).shuffle(seed=1), {0: 12}, (one, two)),
              (concat([corpus(0, 12), corpus(1, 12)]).shuffle(seed=1), {0: 12, 1: 12}, (one, two)),
              (mix([corpus(0, 12).shuffle(seed=1), corpus(1, 12).shuffle(seed=2)]), {0: 12, 1: 12}, (one,)))
    for chain, held, partitions in chains:
        data = compile(chain.filter(_kept).batch(4), read=read, loading=READ)
        for partition in partitions:
            seen = collections.defaultdict(list)
            with contextlib.closing(data.train(partition)) as stream:
                for batch in itertools.islice(stream, 18):
                    for index in np.asarray(batch["i"]).tolist():
                        seen[index // 100].append(index)
            for origin, count in held.items():
                size = count // partition.count
                passes = [seen[origin][at:at + size] for at in range(0, 3 * size, size)]
                assert all(len(set(each)) == size for each in passes)
                assert len({*passes[0], *passes[2]}) == size and passes[0] != passes[1] != passes[2]
    # Rows a stream before the shuffle, which then shuffles in its window, repeat at their root and read on
    # past their first pass: made so by a step on a pool of its own, or joined from a mix cut per share.
    pooled = corpus(0, 12).map(_same, identity="same@1", pool="threads")
    nested = concat([mix([corpus(0, 4), corpus(1, 4)]), corpus(2, 4)])
    for streamed in (pooled, nested):
        data = compile(streamed.shuffle(seed=1, streamed=4).filter(_kept).batch(4), read=read, loading=READ)
        with contextlib.closing(data.train(one)) as stream:
            assert len(list(itertools.islice(stream, 9))) == 9


@pytest.mark.parametrize("name", ["cut_share", "renamed_packs", "apart_join", "two_fields",
                                  "two_fields_carried", "overwritten", "overwritten_validity",
                                  "renamed_overwritten", "inventoried", "masked_apart", "run_packed",
                                  "renamed_alone", "labels_left", "dropped_text", "unmasked", "drawn_stream",
                                  "drawn_grain_stream"])
def test_a_read_an_earlier_main_saved_reads_on_as_that_main_read_it(name):
    """Reads restored exactly to positions an earlier main saved (`saved_share_reads`): a read cut per share,
    whose share that main repeated under its shuffle (`dew.data.plan.PASSES`), and the balanced join of a
    pack renamed to `text` with one packed along it, whose rows' work that main read along `text`; a join of
    layouts renamed apart and a pack of two fields, its first's layout renamed, both of whose fields survive,
    each read along `text` by its size where no rule was named (row 21342); that pack, and segment ids renamed
    over others', which main 6d8bbaa51 read by the names it carried them under and named so
    (`WorkBalance.ARRIVING`), one of them a rule's name this Dew names over another reading, and one it read
    so naming no rule, as no column of `text` was left by that name (`unmarked_field`); segment ids renamed to
    a later packed field's, which 6d8bbaa51 read as that field's, taking a pack to hold its every field's
    (row 21373), and a mask renamed beside another's segment ids, which main 117412657 read by the name it
    carried them under (`WorkBalance.PROJECTED`), and `text` renamed alone over rows whose first slot is
    missing, which it read by `text`'s segment ids, naming no rule (row 21374's review), and a pack's last
    field alone left of three, which it read in the columns its packs made, naming no rule (row 21470: read
    as an earlier Dew took a pack's columns to be, its second field's segment ids); a run's packed stream
    repeated before its batch, each pass of which main 32634ba0f read in its first's order
    (`dew.data.plan.STREAM_PASSES`, row 21235); and a pack whose `text` a step of the program's own drops,
    filtering the fields its facts map, which main 117412657 read by `x` and named so
    (`WorkBalance.PROJECTED`; row 21559's review: the restored reading gave the step its fields apart from
    that mapping, and read the dropped `text`); and rows whose mask a step of the program's own leaves of no
    fixed shape, which main 517d5a7d0 read as gone, dealing the rows by the size of `tokens`, and named so
    (`WorkBalance.LAYOUTS`; row 21559's review: the facts-aware reading kept the mask under that name); and a
    stream given a draw a row and repeated as written, each pass of which main 7cb5d7ee3 drew as its first
    (`dew.data.plan.STREAM_DRAWS`, row 21652); and a stream given a draw by a program's Grain step and one by
    Dew's random step, each pass of which main f708a04cd drew the Grain step's as its first and Dew's anew,
    through the pass boundary (`dew.data.plan.NATIVE_DRAWS`; the review of row 21676's fix: the Grain step's
    count was carried, and the resumed rows changed). Each
    reads on the batches that main read next, whole where it
    recorded them (`WHOLE`), and a position it saves past the first reads on the rest alike, naming the rule
    it was read by."""
    import saved_share_reads

    load, _ = saved_share_reads.SAVED[name]
    expected = saved_share_reads.NEXT[name]
    saved = (Path(__file__).parent / f"fixtures/positions/v20/{name}.position").read_bytes()
    with positioned(load().train, state=saved) as reader:
        given = [next(reader)]
        again = reader.get_state()
        given += list(itertools.islice(reader, len(expected) - 1))
    with positioned(load().train, state=again) as reader:
        resumed = list(itertools.islice(reader, len(expected) - 1))
    assert [saved_share_reads.seen(batch) for batch in given] == expected
    if (whole := saved_share_reads.WHOLE.get(name)) is not None:
        assert [saved_share_reads.whole(batch) for batch in given] == whole
    assert [saved_share_reads.whole(batch) for batch in resumed] == [
        saved_share_reads.whole(batch) for batch in given[1:]]
