"""The chain surface: stores carry the verbs, mix reads members of every kind, holdout splits by identity."""

import collections
import dataclasses
import itertools
from dataclasses import dataclass

import grain.python as grain
import numpy as np
import pytest
from data_support import Questioned, WideDraw

from dew.data import Dataset, Loading, Memory, Phase, Steps, Tokens, concat, mix, phases, text
from dew.data.compile import compile, iterate
from dew.data.dataset import DataPartition
from dew.data.pipeline import Configured, ObjectiveData, Pipeline, Rejected

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


def rows(origin: str, count: int = 64) -> list[dict]:
    return [{"origin": origin, "i": index} for index in range(count)]


def add_draw(row, rng):
    draw = np.int64(rng.integers(1, 2**16))
    return {**row, "value": row["value"] + draw, "draw": draw}


@dataclass(frozen=True)
class ObjectiveDraw(grain.RandomMapTransform):
    def random_map(self, row, rng):
        return {**row, "objective_input": row["value"], "objective_draw": rng.integers(1, 2**16)}


def objective_draw(metadata):
    return ObjectiveDraw()


FIRST, SECOND = float("nan"), float("nan")
"""Two keys of one repr that a mapping holds apart."""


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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_a_bounded_mixture_counts_each_members_examples_where_its_rows_are_delivered(read, workers, native):
    """A mixture of two named corpora read bounded to 18 of their records, behind a Grain step of its own
    or not, through an objective's questions and a step after the mix that refuses each record's third
    question: each member's rows (data/rows) are its own source examples whose last rows were delivered by
    each batch, and its rejections the third questions refused of its own records, under its name, so its
    rows and the examples it counts refused are the records it read; no refusal is the mixture's (row
    3312)."""
    objective = ObjectiveData(train=(Questioned(), ThirdQuestionRefused()))
    data = compile(_members_asked(read, native=native), objective=objective, read=read,
                   loading=dataclasses.replace(READ, workers=workers), examples=18)
    stream = data.train(DataPartition())
    batches = []
    try:
        for batch in stream:
            batches.append(batch)
            # By each batch, no member is counted a record whose last row is not yet delivered.
            for name, (_, rows, _, _) in _member_counts(batches, data.statistics()).items():
                assert rows <= _completed(batches, name), name
        statistics = data.statistics()
    finally:
        stream.close()
    counts = _member_counts(batches, statistics)
    for name, (examples, rows, rejected, refused) in counts.items():
        assert (rows, rejected) == (examples - refused, refused), name
    assert sum(examples for examples, *_ in counts.values()) == 18
    assert not [name for name in statistics if name.startswith("data/rejected/mixture")]


def _completed(batches, name: str) -> int:
    """The records of member `name` whose every question the batches delivered, none refused: each record
    of `id % 3 + 1` questions, the third of three refused."""
    delivered = collections.Counter(int(identity) for batch in batches
                                    for identity in np.asarray(batch["id"]))
    members = range(1, 13) if name == "left" else range(101, 113)
    return sum(identity % 3 != 2 and delivered[identity] == identity % 3 + 1 for identity in members)


def test_a_bounded_mixtures_member_counts_resume_as_the_uninterrupted_read_counts_them():
    """The read of `test_a_bounded_mixture_counts_each_members_examples_where_its_rows_are_delivered`,
    streamed, its position saved after three batches: restored, it delivers the batches the uninterrupted
    read does after them and ends with its members' counts (row 3312)."""
    objective = ObjectiveData(train=(Questioned(), ThirdQuestionRefused()))

    def read():
        return compile(_members_asked("streamed"), objective=objective, read="streamed", loading=READ,
                       examples=18)

    whole = read()
    stream = whole.train(DataPartition())
    batches = [next(stream) for _ in range(3)]
    state = stream.get_state()
    after = list(stream)
    stream.close()
    expected = whole.statistics()
    resumed = read()
    restored = resumed.train(DataPartition())
    restored.set_state(state)
    again = list(restored)
    restored.close()
    assert [np.asarray(batch["id"]).tolist() for batch in again] == [
        np.asarray(batch["id"]).tolist() for batch in after]
    statistics = resumed.statistics()
    assert {name: value for name, value in statistics.items() if name.startswith("data/r")} == {
        name: value for name, value in expected.items() if name.startswith("data/r")}
    assert _member_counts([*batches, *after], expected) == _member_counts([*batches, *again], statistics)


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


@pytest.mark.parametrize("expansion", ["questions", "chunks"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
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
    stream = data.train(DataPartition())
    try:
        rows = sum(len(batch["id"]) for batch in stream)
        counts = data.statistics()
    finally:
        stream.close()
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
    stream = data.train(DataPartition())
    try:
        for read in (3, 12):
            for _ in range(read):
                next(stream)
            assert data.statistics()["data/rows/asked"] == 12
    finally:
        stream.close()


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


class Counted(Memory):
    """Records whose store states how many it holds without reading them."""

    def stated(self):
        return {"rows": len(self.records("indexed")), "language": "en"}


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
    stream = loader.train(DataPartition())
    try:
        rows = [next(stream) for _ in range(loader.records)]
        stream.get_state()
        assert loader.plan is not None and loader.plan.record()
    finally:
        stream.close()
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
        stream = compile(chain, read=read, loading=loading).train(DataPartition())
        try:
            for _ in range(8):
                next(stream)
        finally:
            stream.close()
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


@pytest.mark.parametrize("read", ["indexed", "memory"])
def test_a_batched_map_that_keeps_its_rows_groups_the_order_whatever_reads_it(read):
    """A batched map that keeps its rows groups the order's own consecutive records, so its rows are the
    same read by one share or by two, each share's rows a part of the one read's, and the read stays a
    global order (row 9007: grouped after the share cut, each share grouped its own records, and the read
    was cut per share)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).batch(2)

    def read_by(partition: DataPartition) -> list[tuple[int, int]]:
        data = compile(chain, read=read, loading=READ)
        assert data.plan is not None and data.plan.lowering == "global"
        reader = data.train(partition)
        try:
            # An epoch's twelve steps, each share's part of each step's two rows.
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        ids = [int(i) for batch in batches for i in np.asarray(batch["i"]).ravel()]
        groups = [int(group) for batch in batches for group in np.asarray(batch["group"]).ravel()]
        assert len(ids) == len(groups) == 24 // partition.count, (len(ids), np.shape(batches[0]["i"]))
        return list(zip(ids, groups, strict=True))

    whole = read_by(DataPartition())
    grouped = whole == [(index, index // 4 * 4) for index in range(24)]
    assert grouped, (len(whole), [pair for pair in whole if pair[1] != pair[0] // 4 * 4][:4])
    shares = sorted(read_by(DataPartition(0, 2)) + read_by(DataPartition(1, 2)))
    alike = shares == whole
    assert alike, (len(shares), [pair for pair in shares if pair not in whole][:4])


@pytest.mark.parametrize("workers", [1, 2])
def test_a_batched_map_that_keeps_its_rows_reads_alike_through_a_worker_process(workers):
    """A batched map that keeps its rows, read by an indexed read through worker processes (Grain's
    `mp_prefetch`, which pickles the dataset graph to them): each worker makes and holds its own groups,
    two workers each a group's rows of their own batches, so the rows are the in-process read's (row 10781:
    the groups' lock and cached futures failed to pickle before the first batch)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).batch(2)

    def read_with(loading: Loading) -> list[tuple[int, int]]:
        reader = compile(chain, read="indexed", loading=loading).train(DataPartition())
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

    assert read_with(Loading(workers=workers, threads=1, read_buffer=1)) == read_with(READ)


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
        reader = data.train(DataPartition())
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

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


@pytest.mark.parametrize(("read", "window"), [("indexed", 8), ("memory", 8), ("memory", None)])
def test_a_batched_map_that_keeps_its_rows_groups_alike_at_any_share_count_under_a_shuffle(read, window):
    """A batched map that keeps its rows, a shuffle after it (in a window, or global over a memory read),
    makes the same rows read by one share or by two: each share's rows are a part of the one read's, every
    row its own group's (row 9784: the shuffle made the read per share, each share grouping its own strided
    records, and a global one was refused)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).shuffle(seed=1, window=window)

    def read_by(partition: DataPartition) -> list[tuple[int, int]]:
        data = compile(chain.batch(2), read=read, loading=READ)
        reader = data.train(partition)
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

    whole = read_by(DataPartition())
    assert sorted(whole) == [(index, index // 4 * 4) for index in range(24)], whole
    shares = read_by(DataPartition(0, 2)) + read_by(DataPartition(1, 2))
    assert sorted(shares) == sorted(whole), shares


@dataclass(frozen=True)
class Scaled(grain.MapTransform):
    """A step of one dataset's own: each record's `i` times `factor`."""

    factor: int
    identity = "scaled@1"

    def map(self, row):
        return {**row, "i": row["i"] * self.factor}


def _odd(row) -> bool:
    return row["i"] % 2 == 1


def _any(row) -> bool:
    return row["i"] >= 0


def joined() -> Pipeline:
    """Three datasets joined, each with steps of its own: four rows scaled by ten, the odd two of four read
    twice over, and the first three rows of an endless repeat of two."""
    return concat([Memory(rows("a", 4)).named("a").map(Scaled(10)),
                   Memory(rows("b", 4)).named("b").filter(_odd, identity="odd@1").repeat(2),
                   Memory(rows("c", 2)).named("c").repeat().take(3)])


JOINED = [("a", 0), ("a", 10), ("a", 20), ("a", 30), ("b", 1), ("b", 3), ("b", 1), ("b", 3),
          ("c", 0), ("c", 1), ("c", 0)]
"""`joined`'s rows, each its origin and `i`, in the order one pass reads them."""


def _pairs(batches) -> list[tuple[str, int]]:
    """Each row of `batches`, its origin and `i`."""
    return [(str(origin), int(i)) for batch in batches
            for origin, i in zip(batch["origin"], batch["i"], strict=True)]


def _trained(chain: Pipeline, read: str, steps: int, partition: DataPartition | None = None):
    """The rows the first `steps` steps of a training read of `chain` hold, one reader's or a share's."""
    reader = compile(chain, read=read, loading=READ).train(partition or DataPartition())
    try:
        return _pairs(itertools.islice(reader, steps))
    finally:
        reader.close()


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_concat_reads_each_dataset_through_its_own_steps_one_after_another(read):
    """Datasets with steps of their own, joined: each is read to its end as its own steps make it (a map, a
    filter under a counted repeat, a bound on an endless repeat), then the next, by every read, and a
    training read then reads the join again, never one member again on its own (the member bounded on an
    endless repeat reads its next three rows by index and the same three as a stream, as that chain does
    on its own); a pass for publication reads members that repeat nothing the same way."""
    twice = _trained(joined().batch(1), read, 2 * len(JOINED))
    first, second = twice[:len(JOINED)], twice[len(JOINED):]
    assert first == JOINED
    assert [origin for origin, _ in second] == [origin for origin, _ in JOINED]
    assert [pair for pair in second if pair[0] != "c"] == [pair for pair in JOINED if pair[0] != "c"]
    once = concat([Memory(rows("a", 3)).named("a").map(Scaled(10)),
                   Memory(rows("b", 4)).named("b").filter(_odd, identity="odd@1")])
    passed = [(str(row["origin"]), int(row["i"])) for row in iterate(once, read=read, loading=READ)]
    assert passed == [("a", 0), ("a", 10), ("a", 20), ("b", 1), ("b", 3)]


@pytest.mark.parametrize("cut", ["one order", "per share"])
def test_two_shares_of_a_concat_read_each_pass_of_the_join_between_them(cut):
    """Two shares of a training read of a concatenation: each reads its part of the first member, then of
    the second, and between them every row of the join once a pass, the pass after it alike; in one order
    cut at its batch, and cut per share, each member's rows cut where a step that may drop rows reads them."""
    first = Memory(rows("a", 4)).named("a").map(Scaled(10))
    first = first.filter(_any, identity="any@1") if cut == "per share" else first
    chain = concat([first, Memory(rows("b", 6)).named("b").map(Scaled(100))]).batch(2)
    every = sorted([("a", 10 * index) for index in range(4)] + [("b", 100 * index) for index in range(6)])
    shares = [_trained(chain, "indexed", 10, DataPartition(index, 2)) for index in range(2)]
    for start in (0, 5):
        passes = [share[start:start + 5] for share in shares]
        assert sorted(passes[0] + passes[1]) == every
        origins = [[origin for origin, _ in held] for held in passes]
        assert origins == [sorted(held) for held in origins]


def test_a_concat_member_ends_and_holds_no_batch_of_its_own():
    """A member of a concatenation ends, so the member after it is read: one that repeats without end is
    read to the bound written on it, and refused without one; a member batched on its own is refused."""
    first, second = Memory(rows("a", 4)).named("a"), Memory(rows("b", 2)).named("b").map(Scaled(10))
    bounded = concat([first.repeat().take(6), second]).batch(1)
    assert _trained(bounded, "indexed", 8) == [("a", 0), ("a", 1), ("a", 2), ("a", 3), ("a", 0), ("a", 1),
                                              ("b", 0), ("b", 10)]
    for refused in (concat([first.repeat(), second]), concat([first.batch(2), second])):
        with pytest.raises(ValueError):
            compile(refused.batch(2), read="indexed", loading=READ)


@pytest.mark.parametrize(("read", "dropping"), [("indexed", False), ("indexed", True), ("streamed", False)])
@pytest.mark.parametrize("saved_after", [2, 5])
def test_a_concat_resumes_inside_a_member_and_past_it(read, dropping, saved_after):
    """A training read of a concatenation saved inside its first member, or inside its second, reads on
    from there as the read that was not stopped does: by index in one order, by index beside a member
    that drops rows (read in turn as streams), and streamed."""
    first, second = Memory(rows("a", 4)).named("a").map(Scaled(10)), Memory(rows("b", 6)).named("b")
    second = second.filter(_odd, identity="odd@1") if dropping else second.map(Scaled(100))
    once = [("a", 10 * index) for index in range(4)] + (
        [("b", index) for index in (1, 3, 5)] if dropping else [("b", 100 * index) for index in range(6)])
    data = compile(concat([first, second]).batch(1), read=read, loading=READ)
    reader, resumed = data.train(DataPartition()), data.train(DataPartition())
    try:
        assert _pairs(itertools.islice(reader, saved_after)) == once[:saved_after]
        saved = reader.get_state()
        expected = _pairs(itertools.islice(reader, 8))
        resumed.set_state(saved)
        assert _pairs(itertools.islice(resumed, 8)) == expected == (once * 3)[saved_after:saved_after + 8]
    finally:
        reader.close()
        resumed.close()


def test_a_later_phase_reads_a_concat_on_from_inside_the_member_the_last_stopped_in():
    """Two phases of one concatenation, the first ending inside its first member: the second reads the
    join on from there (the rest of that member, the next member, then the join again), as one read of
    the concatenation does."""
    chain = concat([Memory(rows("a", 6)).named("a").map(Scaled(10)),
                    Memory(rows("b", 4)).named("b").map(Scaled(100))]).named("joined")
    phased = phases(Phase(chain, Steps(2)), Phase(chain))
    assert _trained(phased.batch(2), "memory", 8) == _trained(chain.batch(2), "memory", 8)


def test_a_schedules_next_stage_reads_a_concat_on_from_inside_the_member_its_last_ended_in():
    """Two stages of one concatenation on the token clock, the first ended by the run inside its first
    member: the second reads the join on from there, as one read of the concatenation does."""
    from dew.data import phases
    from dew.data.dataset import PhasedStream

    def tokens(origin: str, count: int) -> list[dict]:
        return [{**row, "text": np.full(3, 3, np.int32)} for row in rows(origin, count)]

    chain = concat([Memory(tokens("a", 6)).named("a").map(Scaled(10)),
                    Memory(tokens("b", 4)).named("b").map(Scaled(100))]).named("joined").repeat()
    loader = compile(phases(Phase(chain, Tokens(1000000000.0)), Phase(chain)).batch(2), read="memory",
                     loading=READ)
    stream, resumed = loader.train(DataPartition()), loader.train(DataPartition())
    assert isinstance(stream, PhasedStream) and isinstance(resumed, PhasedStream)
    try:
        head = _pairs(itertools.islice(stream, 2))
        resumed.set_state(stream.ending(stream.get_state()))
        assert head + _pairs(itertools.islice(resumed, 6)) == _trained(chain.batch(2), "memory", 8)
    finally:
        stream.close()
        resumed.close()


def test_a_mix_and_a_concat_inside_a_concat_are_each_read_once_a_pass():
    """A member of a concatenation is read once through, whatever it holds: a mix of datasets that repeat
    nothing ends where its first member does and a concatenation inside it at its last member's end, each
    time the join reads them; streamed, where a training read would else read each again at its root."""
    mixed = mix([Memory(rows("a", 4)).named("a"), Memory(rows("b", 4)).named("b").map(Scaled(10))])
    nested = concat([Memory(rows("c", 2)).named("c").map(Scaled(100)), Memory(rows("d", 2)).named("d")])
    twice = _trained(concat([mixed, nested]).batch(1), "streamed", 24)
    drawn = twice.index(("c", 0))
    once = twice[:drawn + 4]
    for origin, scale in (("a", 1), ("b", 10)):
        held = [pair for pair in once[:drawn] if pair[0] == origin]
        assert held and held == [(origin, scale * index) for index in range(len(held))]
    assert len(once[:drawn]) == len([pair for pair in once if pair[0] in "ab"])
    assert once[drawn:] == [("c", 0), ("c", 100), ("d", 0), ("d", 1)]
    again = twice[len(once):2 * len(once)]
    assert len(again) == len(once) and [origin for origin, _ in again] == [origin for origin, _ in once]


def test_a_concat_states_its_datasets_facts_with_their_counts_added():
    """A concatenation states what its datasets state alike and the sum of the rows each states; a count
    one of them leaves unstated is none of the join's."""
    counted = [Counted(rows("a", 4)).map(Scaled(10)), Counted(rows("b", 6)).map(Scaled(100))]
    facts = concat(counted).facts()
    assert (facts["rows"], facts["language"]) == (10, "en")
    assert "rows" not in concat([counted[0], Memory(rows("c", 2)).map(Scaled(2))]).facts()
