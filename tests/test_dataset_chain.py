"""The chain surface: stores carry the verbs, mix reads members of every kind, holdout splits by identity."""

import collections
import contextlib
import dataclasses
import hashlib
import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import grain.python as pygrain
import numpy as np
import pytest
from data_support import Questioned, WideDraw
from resumed_support import positioned

from dew.data import Dataset, Loading, Memory, concat, mix, text
from dew.data.compile import compile, fitted
from dew.data.dataset import DataPartition
from dew.data.pipeline import Configured, ObjectiveData, Pipeline, Rejected

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


def rows(origin: str, count: int = 64) -> list[dict]:
    return [{"origin": origin, "i": index} for index in range(count)]


def add_draw(row, rng):
    draw = np.int64(rng.integers(1, 2**16))
    return {**row, "value": row["value"] + draw, "draw": draw}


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


def _asked(read: str, *, shuffled: bool = True) -> Dataset:
    """12 records, ids 1 to 12, each with `id % 3 + 1` pairs of tokens, as `read` reads them: in one
    order or each share its own, shuffled where `shuffled`."""
    ids = np.arange(1, 13, dtype=np.int32)
    tokens = [np.arange(2 * (int(record) % 3 + 1), dtype=np.int32) for record in ids]
    chain = Memory([{"id": record, "tokens": held} for record, held in zip(ids, tokens, strict=True)],
                   shard_rows=4).named("asked")
    if not shuffled:
        return chain
    return chain.shuffle(seed=3, window=12) if read == "streamed" else chain.shuffle(seed=3)


@pytest.mark.parametrize(("read", "workers", "expansion"), [
    ("memory", 0, "questions"), ("memory", 2, "chunks"), ("indexed", 0, "chunks"),
    ("indexed", 2, "questions"), ("streamed", 0, "questions"), ("streamed", 2, "chunks")])
def test_a_corpus_counts_the_source_examples_an_objective_makes_its_rows_of(read, workers, expansion):
    """A training read bounded to its 12 records, in one order or each share its own, read alone or by
    loading workers, through an objective's step that makes 24 rows of them, a question's each
    (`Questioned`) or a chunk of two tokens each (`text.Chunks`), and one that refuses 4 of those
    (`ThirdQuestionRefused`) where it asks: the corpus's rows (data/rows) are the source examples whose last
    rows it delivered, each once (`CONSUMED`), the 12 or, where the 4 whose last row is refused are counted
    refused (`REFUSED`), the 8 left, and not the rows it delivers; its rejections are the rows refused
    after it, so the examples it counts as rows or refused are the 12 it read (row 1944)."""
    steps = ((Questioned(), ThirdQuestionRefused()) if expansion == "questions"
             else (text.Chunks(2, fields=("tokens",)),))
    data = compile(_asked(read).batch(2), objective=ObjectiveData(train=steps), read=read,
                   loading=dataclasses.replace(READ, workers=workers), examples=12)
    with contextlib.closing(data.train(DataPartition())) as stream:
        rows = sum(len(batch["id"]) for batch in stream)
        counts = data.statistics()
    if expansion == "questions":
        assert rows == 24 - 4 == 20
        assert (counts["data/rows/asked"], counts["data/rejected/asked/third question"]) == (8, 4)
    else:
        assert rows == 24
        assert counts["data/rows/asked"] == 12


def wide_draw(metadata):
    return WideDraw()


def questioned(metadata):
    return Questioned()


@pytest.mark.parametrize("then", ["draw", "configured draw", "configured expansion"])
@pytest.mark.parametrize("workers", [0, 2])
def test_a_memory_read_that_makes_its_rows_as_it_holds_them_counts_its_source_examples(workers, then):
    """A memory read of the 12 records, in their order and unbounded, read alone or by loading workers,
    whose objective makes 24 rows of them (`Questioned`), then draws (`WideDraw`, written, or configured
    for the run, which a memory read binds between two passes that each hold the corpus) or makes rows of
    those rows in turn (a `Questioned` configured for the run), and refuses rows of the third question
    (`ThirdQuestionRefused`): it makes the rows as it holds the corpus, before the reader opens, which
    reads them on, and the corpus's rows (data/rows) are its 12 source examples, as many as it held,
    however many rows the reader has read (row 1944)."""
    step = {"draw": WideDraw(), "configured draw": Configured(wide_draw, needs=(), scope="run", random=True),
            "configured expansion": Configured(questioned, needs=(), scope="run", expands=True)}[then]
    data = compile(_asked("memory", shuffled=False).batch(2), read="memory",
                   loading=dataclasses.replace(READ, workers=workers),
                   objective=ObjectiveData(train=(Questioned(), step, ThirdQuestionRefused())))
    with contextlib.closing(data.train(DataPartition())) as stream:
        for read in (3, 12):
            for _ in range(read):
                next(stream)
            assert data.statistics()["data/rows/asked"] == 12


@dataclasses.dataclass(frozen=True)
class Twice:
    """Each record of a group twice, as columns."""

    def __call__(self, columns):
        return {name: [value for value in values for _ in range(2)] for name, values in columns.items()}


@dataclasses.dataclass(frozen=True)
class Keep:
    """Keeps every record, though it may drop one."""

    rejects = True

    def __call__(self, row):
        return row


def test_show_leaves_a_reader_where_it_was():
    """`show` of a chain, a preset's expanded steps and a verb that drops or expands records among them,
    reads its first records from a reader of its own: a reader open beside it reads on as one never shown
    would (18:00 audit, row 4644: what it prints is for a person, not a contract)."""
    from dew.data import presets

    pictures = Memory([{"image": np.full((8, 8, 3), index, np.uint8), "label": index % 2}
                       for index in range(6)])
    chain = pictures.pipe(presets.images, 4, batch=2, augment=True).loading(READ)
    data = compile(chain, read="indexed", loading=READ)
    reader, untouched = data.train(DataPartition()), data.train(DataPartition())
    try:
        next(reader)
        chain.show(count=1)
        Memory(rows("a", 4)).named("a").flat_map(Twice(), batched=True, batch_size=2).filter_map(
            Keep()).loading(READ).show(count=1)
        rest, expected = next(reader), (next(untouched), next(untouched))[1]
        for name in expected:
            np.testing.assert_array_equal(np.asarray(rest[name]), np.asarray(expected[name]))
    finally:
        reader.close()
        untouched.close()


def test_a_character_filter_and_caption_dropout_keep_and_empty_their_records():
    """A filter of texts of at least five characters keeps those, and text.Dropped empties a kept record's
    caption by the record's own draw: none at p=0, every one at p=1, and at any p the same captions on
    every pass."""
    records = [{"text": "x" * size, "caption": f"a photo {size}", "id": size} for size in range(12)]

    def captions(p):
        chain = (Memory(records).filter(lambda row: len(str(row["text"])) >= 5, reason="too_short")
                 .random_map(text.Dropped(p=p)))
        return {int(row["id"]): str(row["caption"]) for row in chain}

    assert captions(0.0) == {size: f"a photo {size}" for size in range(5, 12)}
    assert captions(1.0) == dict.fromkeys(range(5, 12), "")
    halved = captions(0.5)
    assert halved == captions(0.5)
    assert all(caption in ("", f"a photo {size}") for size, caption in halved.items())


def test_a_nested_records_numbers_stack_beside_its_opaque_messages():
    """A nested record whose mapping holds an opaque message list beside numbers and strings batches field by
    field: the messages a list of each record's, the numbers and strings stacked with a batch axis (row
    9054: the opaque list kept the whole mapping a list of records)."""
    from dew.data.dataset import record_batch

    rows = [{"meta": {"id": np.int32(index), "lang": "en", "messages": [{"role": "user", "content": "hi"}]},
             "x": np.float32(index)} for index in range(3)]
    batch = record_batch(rows)
    assert batch["meta"]["id"].tolist() == [0, 1, 2] and batch["meta"]["lang"].tolist() == ["en"] * 3
    assert batch["meta"]["messages"] == [row["meta"]["messages"] for row in rows]

    # A numeric column crossing a loading-worker boundary is written in place. Its first row's
    # storage cannot narrow later rows, even when no single signed dtype covers the input types.
    ids = np.full(8192, 2**63 + 7, np.uint64)
    values = record_batch([{"ids": ids}, {"ids": np.ones(ids.shape, np.int32)}], shared=True)["ids"]
    values.unlink_on_del()
    assert int(values[0, -1]) == 2**63 + 7 and int(values[1, -1]) == 1


def test_a_token_holdouts_spans_are_resolved_by_one_scan_of_its_order():
    """A token holdout's spans are resolved once, by one scan of the order before it, which the plan's
    fingerprint and the reader's split share: a document the trained branch takes none of is mapped once,
    by that scan (row 9011: the plan and each reader scanned it, three maps of it)."""
    mapped: collections.Counter[int] = collections.Counter()

    @dataclass(frozen=True)
    class Counted:
        def __call__(self, row):
            mapped[int(row["text"][0])] += 1
            return row

    documents = [{"text": np.arange(100 * index, 100 * index + size, dtype=np.int32)}
                 for index, size in enumerate((5, 3, 8, 2, 6, 4, 7, 1))]
    counted = Pipeline(Memory(documents)).map(Counted(), identity="counted@1")
    train, _ = counted.shuffle(0).holdout(tokens=0.25)
    loader = compile(train.batch(1), read="indexed", loading=Loading(workers=0))
    with contextlib.closing(loader.train(DataPartition())) as stream:
        rows = [next(stream) for _ in range(loader.records)]
        stream.get_state()
    read = {int(row["text"][0][0]) // 100 * 100 for row in rows}
    held = [start for start in range(0, 800, 100) if start not in read]
    assert held and all(mapped[start] == 1 for start in held), (mapped, read)


def drop_lasts_of_threes(row: dict) -> dict:
    """Drop the last row of every three, so no share of the rows read rejects more than a third."""
    from dew.data import Rejected

    return Rejected("third") if row["i"] % 3 == 2 else row


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_reads_rejection_warning_is_its_loadings_warn_over(read, caplog):
    """A read warns of a corpus that rejects more of its records than its loading's `warn_over` (1% by
    default), a memory read's preparation as a streamed read's counter does, and not of one a higher
    `warn_over` allows (row 9057: the share was fixed at 1%, and a memory read warned of none)."""
    def warned(warn_over: float) -> bool:
        caplog.clear()
        loading = dataclasses.replace(READ, warn_over=warn_over)
        chain = Memory(rows("a", 30)).named("sample").filter_map(drop_lasts_of_threes).repeat().batch(2)
        with contextlib.closing(compile(chain, read=read, loading=loading).train(DataPartition())) as stream:
            for _ in range(8):
                next(stream)
        return any(record.name == "dew.data.mixing" and record.levelname == "WARNING"
                   for record in caplog.records)

    assert warned(0.01) and not warned(0.5)


@dataclass(frozen=True)
class Pids:
    """A step that notes, in `path`, the process each record is mapped in."""

    path: str

    def __call__(self, row):
        import os

        with open(self.path, "a") as noted:
            noted.write(f"{os.getpid()}\n")
        return row


def _kept(row) -> bool:
    return True


class TablesHeld:
    """A step that writes, in each row, the bytes of decoded tables its reading process keeps
    (`dew.data.concurrent.TABLES`)."""

    def __call__(self, row):
        from dew.data import concurrent

        return {**row, "tables": np.int64(concurrent.TABLES)}


def test_a_pooled_mixtures_workers_keep_one_share_of_its_tables_budget():
    """Each loading worker of a mixture whose corpora read in shares of one pool keeps its share of the
    read's memory budget for decoded tables (`Loading.tables_share`) over every worker of the read: each
    corpus's share of the pool sized its own over its workers alone, so K corpora held about K budgets (row
    20173)."""
    # A filter's possible drops cut the read per share, each corpus read in its share of the pool.
    corpora = [Memory(rows(name, 16), shard_rows=4).named(name).filter(_kept, reason="none")
               .map(TablesHeld(), identity="tables-held@1") for name in ("left", "right")]
    data = compile(mix(corpora).batch(4), read="indexed",
                   loading=dataclasses.replace(READ, workers=2, ram_budget_mb=64))
    with positioned(data.train) as stream:
        held = {int(value) for batch in itertools.islice(stream, 4) for value in np.asarray(batch["tables"])}
    assert held == {64 * 2**20 // 2}


def test_an_in_process_validation_pass_keeps_its_reads_tables_budget():
    """A validation pass read in its process keeps the budget its loading gives the decoded tables of the
    sources it reads by index (`Loading.tables_share`), as every read's stream is made (`_Build.made`): a
    pass no training reader made held none, so after a run's first evaluation its process kept one table
    (its train's review)."""
    from dew.data import concurrent

    data = compile(Memory(rows("a", 16), shard_rows=4).batch(4), validation=Memory(rows("b", 8)).batch(4),
                   read="indexed", loading=dataclasses.replace(READ, ram_budget_mb=64))
    with positioned(data.val) as passed:
        assert len(list(passed)) == 2
    assert concurrent.TABLES == 64 * 2**20


def test_stats_reads_with_the_loading_its_chain_states(tmp_path):
    """`stats` over a chain that states its loading reads as it states (worker processes here), and over one
    that states none reads serially, in this process (row 9058: a stated loading was read serially too)."""
    import os

    def mapped_in(chain) -> set[int]:
        noted = tmp_path / f"pids-{len(list(tmp_path.iterdir()))}"
        counts = chain.map(Pids(str(noted)), identity="pids@1").stats(4)
        assert counts["data/rows/sample"] == 4
        return {int(line) for line in noted.read_text().split()}

    plain = Memory(rows("a", 16)).named("sample").read("indexed")
    assert mapped_in(plain) == {os.getpid()}
    assert os.getpid() not in mapped_in(plain.loading(Loading(workers=2)))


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


GROUPS_MADE: list[int] = []
"""Each group a `counted_group_firsts` step made, by its first `i`."""


def counted_group_firsts(columns: dict[str, list]) -> dict[str, list]:
    """`group_firsts`, noting each group it makes (`GROUPS_MADE`)."""
    GROUPS_MADE.append(int(columns["i"][0]))
    return group_firsts(columns)


@pytest.mark.parametrize("threads", [0, 16])
def test_a_batched_map_that_keeps_its_rows_makes_each_group_once_however_its_rows_are_read(threads):
    """A batched map that keeps its rows makes each of its groups once, read by one thread or by many
    sharing its groups, every row its own group's (row 9711: one slot every read thread wrote, so a row
    could read another group's). Followed by a shuffle it reads as a stream, a window shuffling it, and a
    global shuffle is refused as after any step that does not keep its rows one for one, where each
    shuffled read made a row's whole group again."""
    def read(chain) -> list[tuple[int, int]]:
        GROUPS_MADE.clear()
        data = compile(chain, read="indexed", loading=dataclasses.replace(READ, threads=threads))
        return group_rows(data)

    grouped = Memory(rows("a", 24)).map(counted_group_firsts, batched=True, batch_size=4)
    ordered = read(grouped.batch(2))
    assert ordered == [(index, index // 4 * 4) for index in range(24)]
    assert sorted(GROUPS_MADE) == list(range(0, 24, 4)), GROUPS_MADE
    shuffled = read(grouped.shuffle(seed=1, window=8).batch(2))
    assert sorted(shuffled) == ordered and sorted(GROUPS_MADE) == list(range(0, 24, 4)), GROUPS_MADE
    # Refused as the chain compiles, before any reader opens (train 1109's review, F1), and so is a memory
    # read's whose eager pass a random step ends before the map, which leaves it to the reader; a memory read
    # that runs the map over the source's own records shuffles its rows whole.
    with pytest.raises(ValueError):
        compile(grouped.shuffle(seed=1).batch(2), read="indexed", loading=READ)
    drawn = (Memory([{**row, "value": 0} for row in rows("a", 24)]).random_map(add_draw)
             .map(group_firsts, batched=True, batch_size=4))
    with pytest.raises(ValueError):
        compile(drawn.shuffle(seed=1).batch(2), read="memory", loading=READ)
    compile(grouped.shuffle(seed=1).batch(2), read="memory", loading=READ)


@pytest.mark.parametrize("join", [mix, concat], ids=["mix", "concat"])
def test_a_join_whose_members_leave_no_order_over_its_rows_is_refused_as_it_compiles(join):
    """A global shuffle over two corpora, one filtered: a memory read filters it over the whole source, and
    shuffles what the two hold; an indexed read filters it as it reads, so no order over both is known, and
    the chain is refused as it compiles, not at its first batch. A memory read of a mix by tokens measures
    its members' targets and shuffles it whole."""
    joined = join([Memory(rows("a", 6)).filter(lambda row: row["i"] % 2 == 0), Memory(rows("b", 3))])
    held = compile(joined.shuffle(seed=1).batch(6), read="memory", loading=READ)
    assert len(next(iter(held.train(DataPartition())))["i"]) == 6
    compile(joined.batch(6), read="indexed", loading=READ)
    with pytest.raises(ValueError):
        compile(joined.shuffle(seed=1).batch(6), read="indexed", loading=READ)
    if join is mix:
        tokens = [Memory([{"text": np.full(4, 3, np.int32)} for _ in range(6)]) for _ in "ab"]
        weighed = compile(mix(tokens, by="tokens").shuffle(seed=1).batch(2), read="memory", loading=READ)
        assert len(next(iter(weighed.train(DataPartition())))["text"]) == 2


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


def _halves(row) -> list[dict]:
    """Each row's two halves, `10 i` and `10 i + 1`."""
    return [{"i": row["i"] * 10}, {"i": row["i"] * 10 + 1}]


def _even(row) -> bool:
    """Rows whose first value is even."""
    return int(np.asarray(row["text"] if "text" in row else row["i"]).ravel()[0]) % 2 == 0


def _held(batch) -> list[int]:
    """The documents a packed batch holds in order, each document's tokens one value of its own, or each
    row's index."""
    if "text" in batch:
        return [token for row in np.asarray(batch["text"]) for token in dict.fromkeys(row.tolist()) if token]
    return np.asarray(batch["i"]).tolist()


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_runs_stream_repeated_before_its_batch_reads_each_pass_of_its_shuffle_as_its_own(read):
    """A run's read (`fitted`) of a chain that repeats nowhere, cut per share by a filter past its whole
    shuffle, then a pack (which ends each pass with what it holds) or an expansion, repeats that stream
    before its batch: each pass reads its own pass of the shuffled rows, each kept row once in an order of
    its own, as a repeat of indexed rows draws them, and a read restored inside a later pass reads on alike
    (row 21235: each pass replayed the first's order, Grain's repeat of a stream restoring the pass's
    start)."""
    from saved_share_reads import whole

    documents = Memory([{"text": np.full(2 + index % 3, 10 + index, np.int32)} for index in range(16)])
    packed = documents.shuffle(seed=7).filter(_even, reason="odd", identity="even@1").pack(8).batch(1)
    halved = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=7).filter(
        _even, reason="odd", identity="even@1").flat_map(_halves, identity="halves@1").batch(2)
    for chain, size in ((packed, 8), (halved, 16)):
        data, _ = fitted(chain.read(read).loading(READ), None, objective=ObjectiveData())
        with contextlib.closing(data.train(DataPartition())) as stream:
            batches = list(itertools.islice(stream, 5))
            state = stream.get_state()
            batches += list(itertools.islice(stream, 19))
        held = [item for batch in batches for item in _held(batch)]
        passes = [held[at:at + size] for at in range(0, 3 * size, size)]
        assert all(len(set(each)) == size == len(set(passes[0]) | set(each)) for each in passes)
        assert passes[0] != passes[1] != passes[2] != passes[0]
        with positioned(data.train, state=state) as reader:
            resumed = [whole(batch) for batch in itertools.islice(reader, 19)]
        assert resumed == [whole(batch) for batch in batches[5:]]


@pytest.mark.parametrize("join", ["mix", "concat"])
def test_a_repeated_join_read_in_turn_reads_each_pass_of_its_shuffled_member_as_its_own(join):
    """A join of shuffled indexed rows and an expansion, which streams, read in turn and repeated: a
    concatenation's members, each opened as the one before ends, the shuffled member read whole, each pass
    reading it afresh at its own pass of those rows (`mixing.opened`), each row once in an order of its own;
    a seeded mix cut short, whose members a training read repeats endlessly, each pass drawing as the first
    drew, each member read on where the last pass left it (`ENDLESS`), as the mix uncut reads them. The
    repeat's three passes and no more, and a read restored inside the second pass reads on alike (row 21235's
    review: a member a pass opened afresh read the first pass's order; a cut mix's member, its places a pass
    of its endless rows on, read the first's again)."""
    from saved_share_reads import whole

    shuffled = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3)
    halved = Memory([{"i": np.int64(100 + index)} for index in range(32)]).flat_map(_halves,
                                                                                    identity="halves@1")
    if join == "mix":
        size, joined = 24, mix([shuffled, halved], seed=5).take(24)
    else:
        size, joined = 16 + 64, concat([shuffled, halved])
    rows = 3 * size
    data = compile(joined.repeat(3).batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        batches, states = [], []
        for batch in itertools.islice(stream, rows + 1):
            states.append(stream.get_state())
            batches.append(batch)
    read = [_held(batch)[0] for batch in batches]
    passes = [[row for row in read[at:at + size] if row < 16] for at in range(0, rows, size)]
    assert len(read) == rows, read
    assert all(len(each) == len(passes[0]) > 0 for each in passes), passes
    assert passes[0] != passes[1] != passes[2] != passes[0], passes
    if join == "concat":
        assert all(sorted(each) == list(range(16)) for each in passes), passes
    else:
        uncut = compile(mix([shuffled, halved], seed=5).take(6 * size).batch(1), read="indexed", seed=0,
                        loading=READ)
        with contextlib.closing(uncut.train(DataPartition())) as stream:
            straight = [_held(batch)[0] for batch in itertools.islice(stream, 6 * size)]
        for rows_of in (range(16), range(1000, 1320)):
            member = [row for row in read if row in rows_of]
            drawn = [row for row in straight if row in rows_of]
            assert member == drawn[:len(member)], (member, drawn)
    # Inside the second pass: past its shuffled member's third row.
    at = [index for index, row in enumerate(read) if row < 16][len(passes[0]) + 2]
    with positioned(data.train, state=states[at]) as reader:
        resumed = [whole(batch) for batch in itertools.islice(reader, rows)]
    assert resumed == [whole(batch) for batch in batches[at + 1:]]


def test_a_repeated_concatenation_cutting_its_endless_member_reads_on_what_the_cut_holds_each_pass():
    """A concatenation of an expansion of four documents and an expansion of shuffled rows repeated endlessly,
    cut to its first five rows, itself cut past the first and three rows of the second and repeated three
    times: each pass reads the expansion whole and three rows of the cut member, its count restarting each
    pass and what it cuts read on where the last pass left it, each document's two halves in turn and none
    read twice, and a read restored inside the second pass reads on alike (the review of row 21235's fix: the
    cut member, reopened whole, began its next pass at the count the last left, and read two rows)."""
    _cut_reads_on(concat([_halved(100), _cut()]), prefix=8)


def test_a_repeated_concatenation_nesting_one_that_cuts_an_endless_member_reads_on_what_the_cut_holds():
    """A concatenation of an expansion of four documents and another concatenation, mapped, of a second
    expansion and the cut member above, cut past both expansions and three rows of the cut member and
    repeated three times: each pass reads both expansions whole and three rows of the cut member, what it
    cuts read on where the last pass left it, each document's two halves in turn and none read twice, and a
    read restored inside the second pass reads on alike (the review of row 21235's fix: the inner
    concatenation, reopened past its frontier alone, found no position for the member it held)."""
    _cut_reads_on(concat([_halved(200), concat([_halved(100), _cut()]).map(_same)]), prefix=16)


def _halved(first: int) -> Pipeline:
    """An expansion of four documents, `first` on, each read as its two halves (`_halves`)."""
    return Memory([{"i": np.int64(first + index)} for index in range(4)]).flat_map(_halves,
                                                                                   identity="halves@1")


def _cut() -> Pipeline:
    """An expansion of sixteen shuffled rows repeated endlessly, cut to its first five rows."""
    return Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3).repeat().flat_map(
        _halves, identity="halves@1").take(5)


def _cut_reads_on(joined: Pipeline, *, prefix: int) -> None:
    """`joined` cut to its first `prefix` rows and three of its cut member (`_cut`) and repeated three times:
    each pass's first `prefix` rows as the first pass's, the cut member's rows across the passes each
    document's two halves in turn, none read twice, and a read restored inside the second pass's cut rows
    reads on alike, by whole digest."""
    from saved_share_reads import whole

    size = prefix + 3
    data = compile(joined.take(size).repeat(3).batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        batches, states = [], []
        for batch in itertools.islice(stream, 3 * size + 1):
            states.append(stream.get_state())
            batches.append(batch)
    read = [_held(batch)[0] for batch in batches]
    passes = [read[at:at + size] for at in range(0, 3 * size, size)]
    member = [row for each in passes for row in each[prefix:]]
    documents = [row // 10 for row in member]
    assert len(read) == 3 * size, read
    assert all(each[:prefix] == passes[0][:prefix] for each in passes), passes
    assert [row % 10 for row in member] == [0, 1] * 4 + [0], member
    assert documents[1::2] == documents[0:-1:2] and len(set(documents[0::2])) == 5, member
    at = size + prefix + 1
    with positioned(data.train, state=states[at]) as reader:
        resumed = [whole(batch) for batch in itertools.islice(reader, 3 * size)]
    assert resumed == [whole(batch) for batch in batches[at + 1:]]


def test_a_repeat_inside_a_joined_member_reads_on_past_the_passes_it_reached():
    """A concatenation whose first member repeats a shuffled expansion twice, itself repeated twice: the
    member reopened by the outer repeat reads on past the passes its own repeat reached, four passes of its
    rows, each in an order of its own, never one read again (row 21235's review: the member reopened at the
    outer repeat's pass, which read its own second pass again)."""
    shuffled = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3).flat_map(
        _halves, identity="halves@1")
    other = Memory([{"i": np.int64(100 + index)} for index in range(4)]).flat_map(
        _halves, identity="halves@1")
    data = compile(concat([shuffled.repeat(2), other]).repeat(2).batch(1), read="indexed", seed=0,
                   loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        read = [_held(batch)[0] for batch in stream]
    # The member's documents in the order each pass read them: a document's halves read together.
    documents = [row // 10 for row in read if row < 1000 and row % 10 == 0]
    passes = [tuple(documents[at:at + 16]) for at in range(0, 64, 16)]
    assert len(documents) == 64 and all(sorted(each) == list(range(16)) for each in passes), read
    assert len(set(passes)) == 4, passes


@pytest.mark.parametrize("shape", ["cut", "nested"])
def test_a_repeated_concatenation_reads_its_shuffled_member_on_where_a_cut_or_a_join_holds_it(shape):
    """A concatenation of shuffled indexed rows beside an expansion, repeated: cut above it to its first four
    rows, which leaves its first member open as each pass ends (`cut`), or itself the first member of
    another such concatenation (`nested`). Each pass reads the shuffled member on in an order of its own, the
    member it held open or a lazy reader it opened afresh reading past what it last read (`mixing.READ`;
    row 21235's review: a member a cut held open, and a concatenation's within one, replayed the first
    pass)."""
    shuffled = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3)
    halved = Memory([{"i": np.int64(100 + index)} for index in range(4)]).flat_map(
        _halves, identity="halves@1")
    joined = concat([shuffled, halved])
    chain = joined.take(4) if shape == "cut" else concat([joined, halved])
    data = compile(chain.repeat(3).batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream:
        read = [_held(batch)[0] for batch in stream]
    member = [row for row in read if row < 16]
    size = 4 if shape == "cut" else 16
    passes = [tuple(member[at:at + size]) for at in range(0, 3 * size, size)]
    assert len(member) == 3 * size and len(set(passes)) == 3, read


def test_a_repeated_pack_past_a_shuffle_reads_on_past_an_empty_pass_a_later_pack_fills():
    """Shuffled indexed documents packed into windows of 16 tokens, filtered of every window whose documents
    some window of the first pass holds together, repeated endlessly: the first pass is empty, and the next,
    packing its own pass's order of the documents, groups some otherwise, which the repeat reads on to (row
    21596's review: a pack groups its documents in their order, so a filter past it may drop every window
    of a pass and keep a later one's)."""
    lengths = [4 + index % 5 for index in range(16)]
    packed = Memory([{"text": np.full(length, 10 + index, np.int32)}
                     for index, length in enumerate(lengths)]).shuffle(seed=3).pack(16, fields=("text",))

    def held(batch) -> tuple[frozenset[int], int]:
        tokens = [int(each) for each in np.asarray(batch["text"])[0] if 10 <= int(each) < 26]
        return frozenset(tokens), len(tokens)

    def read(chain: Pipeline, count: int) -> list[tuple[frozenset[int], int]]:
        data = compile(chain.repeat().batch(1), read="indexed", seed=0, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return [held(batch) for batch in itertools.islice(stream, count)]

    # The first two passes' windows, each pass all the documents' tokens.
    passes: list[set[frozenset[int]]] = [set(), set()]
    tokens = 0
    for documents, count in read(packed, 64):
        if tokens < 2 * sum(lengths):
            passes[tokens // sum(lengths)].add(documents)
        tokens += count
    first, later = passes
    assert later - first, passes
    named = hashlib.sha256(repr(sorted(map(sorted, first))).encode()).hexdigest()[:12]
    kept = packed.filter(lambda row: held({"text": np.asarray(row["text"])[None]})[0] not in first,
                         reason="first", identity=f"other-than-{named}@1")
    ((documents, _),) = read(kept, 1)
    assert documents in later - first, (documents, passes)


def test_a_repeated_batched_expansion_past_a_shuffle_reads_on_past_a_pass_whose_groups_it_empties():
    """Shuffled indexed rows read two at a time by a batched expansion (`flat_map(batched=True)`), which
    makes one row of a pair no group of the first pass held and none of one it did, repeated endlessly: the
    first pass makes none, and the next, grouping its own pass's order of the rows, makes some, which the
    repeat reads on to (row 21596's review: the expansion's groups are its rows' order's, so one may make
    none of a pass's and some of a later one's)."""
    rows = Memory([{"i": np.int64(index)} for index in range(8)]).shuffle(seed=3)

    def read(banned: frozenset[frozenset[int]], count: int) -> list[frozenset[int]]:
        named = hashlib.sha256(repr(sorted(map(sorted, banned))).encode()).hexdigest()[:12]

        def paired(columns: dict) -> dict:
            pair = frozenset(int(each) for each in columns["i"])
            return {"i": [] if pair in banned else [sum(int(each) << (8 * at) for at, each in
                                                          enumerate(sorted(pair)))]}

        chain = rows.flat_map(paired, batched=True, batch_size=2, identity=f"paired-{named}@1")
        data = compile(chain.repeat().batch(1), read="indexed", seed=0, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return [frozenset({int(value) & 0xFF, int(value) >> 8})
                    for value in (_held(batch)[0] for batch in itertools.islice(stream, count))]

    held = read(frozenset(), 8)
    first, later = set(held[:4]), set(held[4:])
    assert later - first, held
    assert read(frozenset(first), 1)[0] in later - first, held


def test_an_endless_join_whose_shuffled_member_is_cut_to_none_is_refused_at_its_first_empty_pass():
    """A concatenation of shuffled indexed rows cut to none and an expansion filtered of every row, filtered
    past the join and repeated endlessly: no pass holds a row, whatever order the shuffle reads the rows in,
    so every pass is as empty as the first, and the repeat refuses it there (row 21617: the shuffle's order,
    read past the cut to none as other rows each pass, left the repeat uncertain, and the read went on for
    ever)."""
    shuffled = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3).take(0)
    halved = Memory([{"i": np.int64(100 + index)} for index in range(4)]).flat_map(
        _halves, identity="halves@1").filter(lambda row: False, reason="none", identity="none@1")
    joined = concat([shuffled, halved]).filter(lambda row: True, reason="valid", identity="valid@1")
    data = compile(joined.repeat().batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream, pytest.raises(ValueError):
        next(stream)


def test_a_repeated_native_step_past_a_cut_to_none_reads_on_past_an_empty_pass_its_shuffle_fills():
    """Shuffled indexed rows cut to none, then a Grain step of the program's own that makes rows of its own
    whatever it reads, shuffling them itself (`Pipeline.grain`), cut to their first and filtered of the first
    pass's row, repeated endlessly: the first pass is empty, and a later one, reading the native step's rows
    on their next pass, keeps another, which the repeat reads on to (row 21617's review: the cut to none was
    read as leaving every pass past it empty, the native step's rows among them, and the repeat refused the
    read at its first empty pass)."""
    def made(rows):
        own = pygrain.MapDataset.source([{"i": np.int64(100 + index)} for index in range(8)]).shuffle(seed=5)
        return own if isinstance(rows, pygrain.MapDataset) else own.to_iter_dataset()

    def read(dropped: int | None, count: int) -> list[int]:
        chain = (Memory([{"i": np.int64(index)} for index in range(8)]).shuffle(seed=3).take(0)
                 .grain(made, identity="made@1").take(1))
        if dropped is not None:
            chain = chain.filter(lambda row: int(row["i"]) != dropped, reason="first",
                                 identity=f"other-than-{dropped}@1")
        data = compile(chain.repeat().batch(1), read="indexed", seed=0, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return [_held(batch)[0] for batch in itertools.islice(stream, count)]

    passes = read(None, 8)
    later = [row for row in passes[1:] if row != passes[0]]
    assert later and read(passes[0], 1) == later[:1], passes


@pytest.mark.parametrize("repeat", ["written", "unwritten"])
def test_an_endless_join_dropping_every_row_before_its_cut_is_refused_at_its_first_empty_pass(repeat):
    """A concatenation of shuffled indexed rows and an expansion, which streams, each filtered of every row,
    cut to its first row and repeated endlessly, its repeat written or the training read's own: every pass
    drops the same rows before the cut, whatever order the shuffle reads them in, so every pass is as empty
    as the first, and the repeat refuses it there (row 21596: the member's shuffle and filter, read with the
    cut past the join, left the repeat uncertain, and the read went on for ever past its empty passes)."""
    def none(chain: Pipeline) -> Pipeline:
        return chain.filter(lambda row: False, reason="none", identity="none@1")

    shuffled = none(Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3))
    halved = none(Memory([{"i": np.int64(100 + index)} for index in range(4)]).flat_map(
        _halves, identity="halves@1"))
    joined = concat([shuffled, halved]).take(1)
    chain = joined.repeat() if repeat == "written" else joined
    data = compile(chain.batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream, pytest.raises(ValueError):
        next(stream)


def test_an_endless_stream_whose_window_shuffle_a_cut_follows_is_refused_at_its_first_empty_pass():
    """A stream (an expansion) shuffled in a window, cut to its first row and filtered of every row, repeated
    endlessly: its window draws each pass as it drew the first, and no step under it reads the indexed rows'
    pass, so every pass is empty and the repeat refuses it at the first (`dew.data.passes.moving`), as a
    repeat that reads every pass as the first does (row 21235's review: any shuffle a cut follows was read as
    varying by the pass, and the read went on forever)."""
    rows = Memory([{"i": np.int64(index)} for index in range(8)]).flat_map(_halves, identity="halves@1")
    chain = rows.shuffle(seed=3, window=4).take(1).filter(lambda row: False, reason="none", identity="none@1")
    data = compile(chain.repeat().batch(1), read="indexed", seed=0, loading=READ)
    with contextlib.closing(data.train(DataPartition())) as stream, pytest.raises(ValueError):
        next(stream)


@pytest.mark.parametrize("filtered", ["after", "within", "within_unwritten"])
def test_a_repeated_join_reads_on_past_an_empty_pass_its_shuffled_member_fills(filtered):
    """A concatenation of shuffled indexed rows and an expansion, which streams, repeated endlessly, and
    filtered of the row its first pass reads first: past the join, cut to that one row (`after`), or within
    the shuffled member, cut to its first row, the expansion filtered of every row (`within`), its repeat
    written or the training read's own (`within_unwritten`). The first pass is empty, and the next, reading
    its own pass of the shuffled rows, keeps another, which the repeat reads on to (row 21532: the shuffle,
    inside the joined member, was no step of the chain the cut and the repeat were written in, and the
    repeat refused the read at its empty first pass; its review: a member's filter, no step of that chain,
    left the repeat, written or not, certain every pass would be as empty as the first)."""
    shuffled = Memory([{"i": np.int64(index)} for index in range(16)]).shuffle(seed=3)
    halved = Memory([{"i": np.int64(100 + index)} for index in range(4)]).flat_map(_halves,
                                                                                   identity="halves@1")

    def joined(dropped: int | None) -> Pipeline:
        def kept(chain: Pipeline) -> Pipeline:
            return chain if dropped is None else chain.filter(
                lambda row: int(row["i"]) != dropped, reason="first", identity=f"other-than-{dropped}@1")

        if filtered == "after":
            return kept(concat([shuffled, halved]).take(1))
        return concat([kept(shuffled.take(1)), halved.filter(lambda row: False, reason="none",
                                                            identity="none@1")])

    def read(dropped: int | None, count: int) -> list[int]:
        chain = joined(dropped) if filtered == "within_unwritten" else joined(dropped).repeat()
        data = compile(chain.batch(1), read="indexed", seed=0, loading=READ)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return [_held(batch)[0] for batch in itertools.islice(stream, count)]

    first, second = read(None, 2)
    assert first != second and read(first, 1) == [second], (first, second)


def _drawn(row, rng):
    return {**row, "draw": np.int64(rng.integers(0, 1 << 30))}


def _drawn_rows(batches) -> list[tuple[int, int]]:
    """Each batch's row and its draw (`_drawn`)."""
    return [(int(np.asarray(batch["i"])[0]), int(np.asarray(batch["draw"])[0])) for batch in batches]


def test_a_written_repeat_of_a_stream_draws_each_pass_anew_as_the_reads_own_repeat_does():
    """Two rows given a draw each (`random_map`), repeated, read as a stream and by index, the repeat written
    or the read's own: each read draws each pass anew, every one alike, the rows' places counted on through
    the passes, and the stream, its repeat written or the read's own, restored to a position it saved in its
    first pass reads on through the next pass as though it never stopped (row 21652: a written repeat of a
    stream drew every pass's rows as its first pass drew them; its review: the read's own repeat refused the
    draws' rule its position named)."""
    def chain(written: bool) -> Pipeline:
        drawn = Memory([{"i": np.int64(index)} for index in range(2)]).random_map(_drawn, identity="drawn@1")
        return (drawn.repeat() if written else drawn).batch(1)

    def read(mode: str, *, written: bool) -> list[tuple[int, int]]:
        with contextlib.closing(compile(chain(written), read=mode, seed=0, loading=READ).train(
                DataPartition())) as stream:
            return _drawn_rows(itertools.islice(stream, 6))

    streamed = read("streamed", written=True)
    assert streamed[2:4] != streamed[:2], streamed
    assert streamed == read("streamed", written=False) == read("indexed", written=True), streamed
    for written in (True, False):
        data = compile(chain(written), read="streamed", seed=0, loading=READ)
        with positioned(data.train) as stream:
            next(stream)
            saved = stream.get_state()
        with positioned(data.train, state=saved) as resumed:
            assert _drawn_rows(itertools.islice(resumed, 5)) == streamed[1:], written


def _streamed_draws(rows):
    """A stream's rows given a draw each, under a `map`."""
    return rows.random_map(_drawn).map(dict)


def _indexed_draws(rows):
    """Indexed rows made a stream (`to_iter_dataset`), given a draw each, under a `map`."""
    return rows.to_iter_dataset().random_map(_drawn).map(dict)


def _converted_draws(rows):
    """Indexed rows given a draw each, which Grain keys by each row's place, then made a stream
    (`to_iter_dataset`), under a `map`."""
    return rows.random_map(_drawn).to_iter_dataset().map(dict)


@dataclasses.dataclass(frozen=True)
class _Cursor:
    """A program's own iterator's position, exactly the fields it states (`_StrictRows`)."""

    parent: object
    seen: int


class _StrictRows(pygrain.IterDataset):
    """A program's own stream over `rows`, whose iterator restores its position by exactly the fields it
    states, refusing any other (`_Cursor`)."""

    def __init__(self, rows: pygrain.IterDataset):
        super().__init__(rows)
        self._rows = rows

    def __iter__(self) -> pygrain.DatasetIterator:
        return _StrictIterator(self._rows.__iter__())


class _StrictIterator(pygrain.DatasetIterator):
    def __init__(self, rows: pygrain.DatasetIterator):
        super().__init__(rows)
        self._rows, self._seen = rows, 0

    def __next__(self):
        self._seen += 1
        return next(self._rows)

    def get_state(self):
        return {"parent": self._rows.get_state(), "seen": self._seen}

    def set_state(self, state) -> None:
        cursor = _Cursor(**state)
        self._rows.set_state(cursor.parent)
        self._seen = cursor.seen


def _strict_draws(rows):
    """A stream's rows given a draw each, read through a program's own iterator of a strict position."""
    return _StrictRows(rows.random_map(_drawn).map(dict))


@pytest.mark.parametrize("mode, step", [("streamed", _streamed_draws), ("indexed", _indexed_draws),
                                        ("indexed", _converted_draws), ("streamed", _strict_draws)],
                         ids=["stream", "indexed", "converted", "strict"])
def test_a_written_repeat_of_a_programs_grain_step_draws_each_pass_anew_and_resumes_on(mode, step):
    """Two rows a program's own Grain step gives a draw each, deeper than the last dataset it makes (Grain's
    `random_map`, then a `map`), over a stream it reads or one it makes of indexed rows, repeated as written:
    each pass draws anew, and the read restored to a position it saved in its first pass reads on through the
    next as though it never stopped, a program's own iterator handed exactly the position it stated, at each
    pass's rewind and at the restore (row 21676: the step's draws were counted nowhere past a pass, and each
    pass replayed the first's; its review: so they were where the step made its stream of indexed rows, which
    an elastic order opened afresh each pass, and a program's iterator was handed the draws' mark; row
    21695: indexed rows drawn before the step made them a stream, which Grain keys by each row's place, were
    read from their first place each pass)."""
    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    chain = rows.grain(step, identity=f"drawn-grain-{step.__name__}@1").repeat().batch(1)
    data = compile(chain, read=mode, seed=0, loading=READ)
    with positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 6))
    assert read[2:4] != read[:2] and read[4:6] != read[2:4], read
    with positioned(data.train) as stream:
        next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 5)) == read[1:]


@dataclasses.dataclass(frozen=True)
class _LazyCursor:
    """A program's own lazy iterator's position, exactly the field it states (`_LazyRows`)."""

    stream: object


class _LazyRows(pygrain.IterDataset):
    """A program's own stream over `rows`, which it opens at its first row: its position names them `stream`,
    None before it opens them, and it restores exactly the field it states (`_LazyCursor`)."""

    def __init__(self, rows: pygrain.IterDataset):
        super().__init__(rows)
        self._rows = rows

    def __iter__(self) -> pygrain.DatasetIterator:
        return _LazyIterator(self._rows)


class _LazyIterator(pygrain.DatasetIterator):
    def __init__(self, rows: pygrain.IterDataset):
        super().__init__()
        self._dataset, self._rows = rows, None

    def _opened(self) -> pygrain.DatasetIterator:
        if self._rows is None:
            self._rows = self._dataset.__iter__()
        return self._rows

    def __next__(self):
        return next(self._opened())

    def get_state(self):
        return {"stream": None if self._rows is None else self._rows.get_state()}

    def set_state(self, state) -> None:
        cursor = _LazyCursor(**state)
        if cursor.stream is None:
            self._rows = None
        else:
            self._opened().set_state(cursor.stream)


def test_a_programs_lazy_iterator_over_a_grain_steps_draws_is_handed_its_own_position_at_each_pass():
    """A program's own iterator opening its rows at its first row, its position naming them `stream`, None
    before (`_LazyRows`), a Grain step of its own over the stream another Grain step gives a draw a row,
    whose count that step's mark carries within the lazy iterator's `stream`, repeated as written: each
    pass's rewind and a restore hand it its position as it stated it, and the read restored to a position it
    saved in its first pass reads on as though it never stopped, each pass drawing anew: the lazy iterator's
    input, opened afresh, draws on from the counts the rewind handed it (the review of row 21676's fix: the
    carry of an elastic order's draws to its stream's start was read into a program's position naming its
    rows `stream`; row 21691: each pass replayed the first's draws, and the read restored replayed them
    alike)."""
    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    drawn = rows.grain(lambda read: read.random_map(_drawn).map(dict), identity="drawn-native@1")
    data = compile(drawn.grain(_LazyRows, identity="drawn-lazy@1").repeat().batch(1), read="streamed", seed=0,
                   loading=READ)
    with positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 6))
    assert read[2:4] != read[:2] and read[4:6] != read[2:4], read
    with positioned(data.train) as stream:
        next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 5)) == read[1:]


def _lazily_drawn(mode: str, threaded: bool):
    """Two rows a Grain step gives a draw each, as a stream (`_streamed_draws`) or indexed rows drawn then
    made one (`_converted_draws`), read through a second Grain step's lazy iterator (`_LazyRows`), behind
    Grain's thread prefetch where `threaded`, whose worker opens the lazy iterator's input, repeated as
    written, in batches of one, compiled to read as `mode`."""
    import grain.experimental as gx

    def lazily(rows):
        return gx.ThreadPrefetchIterDataset(_LazyRows(rows), prefetch_buffer_size=2) if threaded else (
            _LazyRows(rows))

    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    step = _streamed_draws if mode == "streamed" else _converted_draws
    drawn = rows.grain(step, identity=f"drawn-native-{mode}@1")
    lazy = drawn.grain(lazily, identity=f"drawn-lazy-{mode}-{threaded}@1")
    return compile(lazy.repeat().batch(1), read=mode, seed=0, loading=READ)


@pytest.mark.parametrize("threaded", [False, True], ids=["inline", "threaded"])
@pytest.mark.parametrize("mode", ["streamed", "indexed"])
def test_reads_of_a_lazy_grain_step_interleaved_or_restored_each_draw_as_one_read_alone(mode, threaded):
    """A Grain step's draws, over a stream or over indexed rows it drew then made a stream (Grain's draw keyed
    by each row's place, its pass Dew's to carry), read through a second Grain step's lazy iterator, repeated
    as written: two reads interleaved row by row each draw as one read alone, each pass anew, and a read
    restored to a position saved in its second pass reads on as that read did, the lazy iterator read inline
    or behind Grain's thread prefetch (the review of row 21691's fix: the counts a rewind handed the input
    were held by the dataset both reads share, one read took the other's, the indexed rows' pass reopened at
    the first, and an input the prefetch's thread opened took none)."""
    data = _lazily_drawn(mode, threaded)
    with positioned(data.train) as stream:
        alone = _drawn_rows(itertools.islice(stream, 6))
    assert alone[2:4] != alone[:2] and alone[4:6] != alone[2:4], alone
    with positioned(data.train) as first, positioned(data.train) as second:
        paired = [(_drawn_rows([next(first)])[0], _drawn_rows([next(second)])[0]) for _ in range(6)]
    assert [one for one, _ in paired] == [other for _, other in paired] == alone, paired
    with positioned(data.train) as stream:
        for _ in range(3):
            next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 3)) == alone[3:]


def test_a_written_repeat_of_a_join_holding_a_lazy_grain_step_draws_its_rows_each_pass_anew():
    """A join of two streams read in turn, the first a program's lazy iterator (`_LazyRows`) over a Grain step
    giving its two rows a draw each, repeated as written: each pass reopens the first, which hands the step's
    input the counts it drew, so its rows draw anew each pass, and the read restored to a position it saved
    in its first pass reads on as though it never stopped (row 21740: a reopened member handed its input none,
    and each pass replayed the first's draws)."""
    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    drawn = rows.grain(lambda read: read.random_map(_drawn).map(dict), identity="drawn-joined@1").grain(
        _LazyRows, identity="drawn-joined-lazy@1")
    kept = Memory([{"i": np.int64(10 + index), "draw": np.int64(0)} for index in range(2)])
    data = compile(concat([drawn, kept]).repeat().batch(1), read="streamed", seed=0, loading=READ)
    with positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 8))
    assert [row for row, _ in read] == [0, 1, 10, 11] * 2 and read[4:6] != read[:2], read
    with positioned(data.train) as stream:
        next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 7)) == read[1:]


def test_a_grain_step_read_through_two_lazy_iterators_draws_each_pass_anew_and_resumes_on():
    """A Grain step giving two rows a draw each, read through a program's lazy iterator (`_LazyRows`) within
    another, repeated as written: the outer hands the inner the counts it drew once, which the inner hands
    the step as each opens, so each pass draws anew, and the read restored to a position it saved in its
    first pass reads on as though it never stopped (row 21741: each lazy step carried its input's counts
    beside its own again, and the outer's input dropped those it handed the inner)."""
    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    drawn = rows.grain(lambda read: read.random_map(_drawn).map(dict), identity="drawn-stacked@1")
    stacked = drawn.grain(_LazyRows, identity="drawn-stacked-lazy@1").grain(
        _LazyRows, identity="drawn-stacked-lazier@1")
    data = compile(stacked.repeat().batch(1), read="streamed", seed=0, loading=READ)
    with positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 6))
    assert read[2:4] != read[:2] and read[4:6] != read[2:4], read
    with positioned(data.train) as stream:
        next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 5)) == read[1:]


def test_a_grain_step_hiding_its_draws_in_its_own_lazy_iterator_replays_them_each_pass_and_says_so(caplog):
    """A program's Grain step whose own lazy iterator (`_LazyRows`) holds its random map above the step's
    input, which no step of Dew's opens again, repeated as written: the read goes on, each pass drawing as
    the first did, and says so once, naming the step (row 21691)."""
    rows = Memory([{"i": np.int64(index)} for index in range(2)])
    hidden = rows.grain(lambda read: _LazyRows(read.random_map(_drawn).map(dict)), identity="drawn-hidden@1")
    data = compile(hidden.repeat().batch(1), read="streamed", seed=0, loading=READ)
    with caplog.at_level(logging.WARNING), positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 6))
    assert read[2:4] == read[:2] == read[4:6], read
    said = [record for record in caplog.records
            if record.levelno == logging.WARNING and record.name == "dew.data.lowering"]
    assert len(said) == 1, caplog.records


def test_a_written_repeat_of_a_join_of_streams_draws_its_members_rows_each_pass_anew():
    """A join of two streams read in turn, the first giving its two rows a draw each, repeated as written:
    each pass opens the first afresh past the draws it counted, so its rows draw anew each pass, and the read
    restored to a position it saved in its first pass reads on through the next as though it never stopped
    (row 21652: a joined member opened again each pass drew its rows as its first pass drew them)."""
    drawn = Memory([{"i": np.int64(index)} for index in range(2)]).random_map(_drawn, identity="drawn@1")
    kept = Memory([{"i": np.int64(10 + index), "draw": np.int64(0)} for index in range(2)])
    data = compile(concat([drawn, kept]).repeat().batch(1), read="streamed", seed=0, loading=READ)
    with positioned(data.train) as stream:
        read = _drawn_rows(itertools.islice(stream, 8))
    assert [row for row, _ in read] == [0, 1, 10, 11] * 2 and read[4:6] != read[:2], read
    with positioned(data.train) as stream:
        next(stream)
        saved = stream.get_state()
    with positioned(data.train, state=saved) as resumed:
        assert _drawn_rows(itertools.islice(resumed, 7)) == read[1:]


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


def test_a_mix_by_tokens_whose_members_state_no_counts_is_read_as_a_stream_as_it_compiles():
    """A mix by tokens of two corpora that state no token counts draws by its deficit as its members stream:
    shuffled whole over a read by index it is refused as it compiles, where its reader refused it as it
    opened; read in memory, its members' targets measured, a fixed schedule, it is shuffled whole. Where a
    member holds rows of no target and a step after the mix refuses rows, those measured counts price no
    draw, and the whole shuffle is refused as it compiles."""
    tokens = [Memory([{"text": np.full(4, 3, np.int32)} for _ in range(6)]) for _ in "ab"]
    with pytest.raises(ValueError):
        compile(mix(tokens, by="tokens").shuffle(seed=7).batch(8), read="indexed", loading=READ)
    held = compile(mix(tokens, by="tokens").shuffle(seed=7).batch(2), read="memory", loading=READ)
    assert len(next(iter(held.train(DataPartition())))["text"]) == 2
    empty = Memory([{"text": np.full(length, 3, np.int32)} for length in (4, 1, 4, 1, 4, 4)])
    with pytest.raises(ValueError):
        compile(mix([empty, tokens[1]], by="tokens").shuffle(seed=7).filter(_holds_text).batch(2),
                read="memory", loading=READ)


def _holds_text(row) -> bool:
    return len(row["text"]) > 0


def test_a_loading_workers_group_of_token_lists_crosses_as_a_few_leaves():
    """A loading worker's group (`handoff._Grouped`) of documents whose token lists don't stack, a packed
    read's inputs before its pack, crosses Grain's worker queue, which walks it leaf by leaf on both sides,
    as a few leaves: each such field's values whole (`handoff.Whole`), where a list of 2,000 tokens crossed
    as 2,000 (row 16800: a packed read's four workers five times slower than reading inline). A field that
    stacks stays one array, crossing in shared memory, a group of records of different fields crosses whole,
    and the reading process reads each record as it was."""
    import jax

    from dew.data.handoff import _Grouped, _Ungrouped

    documents = [{"text": list(range(length)), "id": np.int32(length)} for length in (2000, 1500, 700)]
    group = _Grouped()(documents)
    assert len(jax.tree.leaves(group)) <= 3, len(jax.tree.leaves(group))
    assert isinstance(group.held["id"], np.ndarray), group.held["id"]
    read = _Ungrouped(max_fan_out=1).flat_map(group)
    assert [row["text"] for row in read] == [document["text"] for document in documents]
    assert [int(row["id"]) for row in read] == [2000, 1500, 700]
    mixed = [{"a": [1, 2, 3]}, {"b": [4]}]
    group = _Grouped()(mixed)
    assert len(jax.tree.leaves(group)) <= 2 and _Ungrouped(max_fan_out=1).flat_map(group) == mixed
