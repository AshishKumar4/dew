"""The pipeline's observable order, branch scope and exact positions."""

import contextlib
import dataclasses
import importlib
import itertools
import json
from uuid import uuid4

import grain.python as grain
import jax
import numpy as np
import pytest
from data_support import WideDraw, listed

from dew.data.compile import compile, iterate
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Configured, Pipeline, Rejected, mix
from dew.data.plan import Environment, Manifest, Plan, StepIdentity, fingerprint
from dew.data.sources import Memory

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)


@dataclasses.dataclass(frozen=True)
class Odd(grain.MapTransform):
    rejects = True

    def map(self, element):
        return element if int(element["id"]) % 2 else Rejected("even")


@dataclasses.dataclass(frozen=True)
class Counted:
    """A token row as its corpus and the targets it holds, which batch whatever the row's length."""

    def __call__(self, row):
        return {"source": row["source"], "targets": np.int32(len(row["text"]) - 1)}


def source(count=24):
    return Memory(tuple({"id": np.int32(index)} for index in range(count)))


def _unthird(row) -> bool:
    """Whether a row is not every third, which a filter keeps."""
    return int(row["id"]) % 3 != 2


@dataclasses.dataclass(frozen=True)
class Hashed(Memory):
    """Records in memory that note each time something hashes them to name them."""

    hashed: list = dataclasses.field(default_factory=list, compare=False)

    def fingerprint(self):
        self.hashed.append(1)
        return super().fingerprint()


@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_a_compiled_reader_hashes_its_store_in_memory_no_more_to_name_it(read):
    """A store in memory names itself by a hash of every record it holds, which its compile takes: each
    reader the compile opens names its corpus as the compile did, hashing none of it again, however
    often a run opens one (row 803)."""
    store = Hashed(source(8).values)
    kept = Pipeline(store).filter(_unthird).shuffle(0, window=4)
    data = compile(kept.repeat().batch(2), read=read, loading=READ)
    before = len(store.hashed)
    for _ in range(3):
        with contextlib.closing(data.train(DataPartition())) as reader:
            listed(reader, 2)
    assert len(store.hashed) == before


@dataclasses.dataclass(frozen=True)
class Member:
    """A record marked with the mixture member it came from."""

    index: int

    def __call__(self, element):
        return {**element, "member": np.int32(self.index)}


def member(name, index):
    """A mixture member of eight records, each marked with `index` and drawing as the member draws."""
    return Pipeline(source(8), name=name).map(Member(index)).random_map(WideDraw()).repeat(1)


def test_a_mixture_members_draws_stay_as_they_were_when_another_member_joins():
    """A random step in a mixture member draws by the name the member goes by, not by its place among
    the members: a member joining before it leaves its draws as they were, and two members of one
    name draw apart."""
    def draws(members):
        data = compile(mix(members).batch(4), read="indexed", loading=READ, seed=5)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return {(int(index), int(of)): int(draw) for batch in stream
                    for index, of, draw in zip(batch["id"], batch["member"], batch["draw"], strict=True)}

    alone = draws([member("kept", 1)])
    joined = draws([member("joining", 0), member("kept", 1)])
    assert {key: draw for key, draw in joined.items() if key[1] == 1} == alone
    twins = draws([member("twin", 0), member("twin", 1)])
    assert [twins[index, 0] for index in range(8)] != [twins[index, 1] for index in range(8)]


def test_a_member_named_as_a_place_keeps_its_draws_when_an_unnamed_one_joins():
    """A member's name and an unnamed member's place are kept apart, whatever the name spells: a
    member named like a place keeps its draws when an unnamed member joins ahead of it, and an
    unnamed member keeps its own when that named member joins ahead of it."""
    def draws(members, of):
        data = compile(mix(members).batch(4), read="indexed", loading=READ, seed=5)
        with contextlib.closing(data.train(DataPartition())) as stream:
            return {int(index): int(draw) for batch in stream
                    for index, at, draw in zip(batch["id"], batch["member"], batch["draw"], strict=True)
                    if at == of}

    for name in ("place:0", "#0", "0"):
        alone = draws([member(name, 1)], 1)
        joined = draws([member(None, 0), member(name, 1)], 1)
        assert joined and all(alone[index] == draw for index, draw in joined.items())
        unnamed = draws([member(None, 0)], 0)
        ahead = draws([member(name, 1), member(None, 0)], 0)
        assert ahead and all(unnamed[index] == draw for index, draw in ahead.items())


def corpus(name, source, **options):
    return Pipeline(roled(source, 6, 2, count=8), name=name, **options).repeat()


def test_a_memory_mix_with_a_member_that_accepts_no_row_reads_none_of_the_others():
    """A memory read of a mix one member of which accepts no row ends where an online read of it does,
    at that member, before any row: a training read is refused naming the member (row 9008: the member
    and its weight were dropped and the other member's rows read on)."""
    empty = Pipeline(roled(0, 6, 2), name="empty").filter(lambda row: False, identity="none@1")
    full = corpus("full", 1)
    with pytest.raises(ValueError):
        data = compile(mix([empty, full]).workers(1).batch(1), read="memory", loading=READ, seed=5)
        data.train(DataPartition()).close()


def assert_resumes(data, reader, saved) -> None:
    """A reader of `data` opened again and set to `saved`, where `reader` stood, reads the four
    batches `reader` reads on from there; both are closed."""
    with contextlib.closing(reader):
        rest = listed(reader, 4)
    with contextlib.closing(data.train(DataPartition())) as resumed:
        resumed.set_state(saved)
        assert listed(resumed, 4) == rest


def test_rejection_iterator_resumes_exactly_and_refuses_topology_change():
    data = compile(Pipeline(source()).shuffle(2).repeat().filter_map(Odd()).batch(3), loading=READ, seed=2)
    reader = data.train(DataPartition())
    listed(reader, 3)
    saved = reader.get_state()
    assert_resumes(data, reader, saved)
    changed = data.train(DataPartition(0, 3))
    with pytest.raises(ValueError):
        changed.set_state(saved)
    changed.close()


def stated_rows(name, lengths):
    """A store stating its count of token rows of `lengths`, each marked 1 where it is the long
    corpus's."""
    return Stated([{"text": np.arange(size, dtype=np.int32), "source": np.int32(name == "long")}
                   for size in lengths])


def delivered_targets(data, batches: int) -> list[int]:
    """The valid targets the first `batches` batches of `data`'s training read deliver, by corpus."""
    targets = [0, 0]
    with contextlib.closing(data.train(DataPartition())) as stream:
        for batch in itertools.islice(stream, batches):
            for source, count in zip(batch["source"], batch["targets"], strict=True):
                targets[int(source)] += int(count)
    return targets


@dataclasses.dataclass(frozen=True)
class Stated(Memory):
    """Token rows in memory that state their rows and valid targets, as a published store does."""

    def metadata(self):
        rows = self.records("indexed")
        return {"rows": len(rows), "valid_targets": sum(len(row["text"]) - 1 for row in rows)}


class Doubled:
    """A step over a token row that makes another row of it, as tokenizing or chunking does, so a
    store's stated counts describe rows the corpus no longer holds."""

    def __call__(self, row):
        return {**row, "text": np.concatenate([row["text"], row["text"]])}


@dataclasses.dataclass(frozen=True)
class Halved:
    """A random step that keeps the first half of a token row, as a random crop keeps a part, so the
    rows a corpus delivers hold fewer targets than the rows its read holds."""

    def __call__(self, row, rng):
        return {**row, "text": row["text"][: len(row["text"]) // 2]}


@pytest.mark.parametrize("read,change,error", [("indexed", "store", 9), ("memory", "held", 19),
                                              ("memory", "before", 9), ("memory", "after", 9)])
def test_a_token_mixture_weighs_the_targets_its_rows_deliver(read, change, error):
    """A global mixture uses stated or materialized counts; a random crop, on either side of the
    repeat, must use the targets actually delivered. A difference no larger than one row is possible."""
    fixed = change in ("store", "held")
    long = Pipeline(stated_rows("long", (2, 10, 10, 10) if fixed else (20,) * 4), name="long")
    short = Pipeline(stated_rows("short", (2, 2) if fixed else (4, 4)), name="short")
    if change == "held":
        long = long.map(Doubled())
    elif change == "before":
        long = long.random_map(Halved())
    long = long.repeat()
    if change == "after":
        long = long.random_map(Halved())
    chain = mix([long, short.repeat()], by="tokens").map(Counted()).batch(8)
    data = compile(chain, read=read, loading=READ)
    if fixed:
        assert data.plan is not None and data.plan.lowering == "global" and data.steps_per_epoch is not None
    left, right = delivered_targets(data, 8 if fixed else 16)
    assert abs(left - right) <= error


@dataclasses.dataclass(frozen=True)
class Scored:
    """A delivered row as its corpus and the targets the loss scores of it, by `role`'s rule."""

    role: int | None

    def __call__(self, row):
        from dew.data.steps.text import ValidTargets

        # A row whose roles a projection renamed reads them under their new name; a packed row's
        # segments end its documents' targets at their boundaries, and its blocks leave out the
        # targets they read whole.
        scored = {"text": row["text"], "text_roles": row.get("text_roles", row.get("roles")),
                  **{name: row[name] for name in ("text_segment_ids", "text_block_groups") if name in row}}
        return {"source": row["source"],
                "targets": np.int32(ValidTargets(role=self.role, measured=False)(scored))}


def roled(source, length, scored, count=4):
    """`count` token rows of `length`, the first `scored` of each row's targets in role 1."""
    roles = np.asarray([1] * (scored + 1) + [0] * (length - scored - 1), np.int32)
    return Memory(tuple({"text": np.arange(length, dtype=np.int32), "text_roles": roles,
                         "id": np.int32(index), "source": np.int32(source)} for index in range(count)))


def delivered(corpora, role, read, batches=24):
    """The targets each of two corpora mixed by tokens delivers, as the loss scores them by `role`.
    A mix by tokens keeps each corpus within one of its own rows of its share, so the two differ by
    at most one row of each."""
    mixed = mix([corpus.repeat() for corpus in corpora], by="tokens")
    return delivered_targets(compile(mixed.map(Scored(role)).batch(8), read=read, loading=READ), batches)


def test_dependency_change_preserves_global_resume_only_when_derived_order_matches():
    manifest = Manifest({"name": "test"}, environment=Environment(revision="before"))
    plan = Plan("global", manifest, {"seed": 0}, {"accepted_ids": fingerprint([1, 3, 5])})
    # Dew's revision is the checkpoint step's, not the position's (row 5862): nothing the position holds
    # changed.
    changed = dataclasses.replace(plan, manifest=dataclasses.replace(
        manifest, environment=Environment(revision="after")))
    assert changed.check(plan.record()) == ()
    changed = dataclasses.replace(changed, derived={"accepted_ids": fingerprint([1, 3, 7])})
    with pytest.raises(ValueError):
        changed.check(plan.record())


def conditioned(facts):
    """The step depending on an encoder (`conditioned_step.Conditioned`), configured from a store's facts."""
    from conditioned_step import Conditioned

    del facts
    return Conditioned()


def test_a_saved_plan_naming_an_encoder_by_its_earlier_path_resumes_as_one_naming_its_path_now():
    """A position saved before the encoders that bind a released checkpoint moved to dew.interop (row 5996)
    names an encoder step's dependency by its dew.inputs path: its plan reads as one naming the path it has
    now, so the run resumes where it stopped; another class there is another step's, which it refuses."""
    encode = StepIdentity("encode", "{}", exact=True, dependencies={
        "encoder": {"class": "dew.interop.encoders:CLIPText", "fields": {"checkpoint": "clip"}}})
    plan = Plan("global", Manifest({"name": "test"}, (encode,)), {"seed": 0}, {})

    def saved(path: str) -> dict:
        held = json.loads(json.dumps(plan.record()))
        held["manifest"]["steps"][0]["dependencies"]["encoder"]["class"] = path
        return held

    assert plan.check(saved("dew.inputs.encoders:CLIPText")) == ()
    with pytest.raises(ValueError):
        plan.check(saved("dew.interop.encoders:T5Text"))
    # A read into memory through a step configured from its store's facts, which depends on the encoder: the
    # memory read runs it over the store, and the facts Dew writes of the store it made name the step it ran,
    # read as the plan's steps are (row 17385: read as a store's own).
    rows = Pipeline(Memory([{"id": index} for index in range(4)], identity="ids"))
    memory = compile(rows.map(Configured(conditioned, needs=())).batch(2), read="memory").plan
    assert memory is not None
    held = json.loads(json.dumps(memory.record()))
    (ran,) = held["manifest"]["source"]["sources"][0]["steps"]
    encoder = ran["dependencies"]["encoder"]
    encoder["class"] = encoder["class"].replace("dew.interop.", "dew.inputs.")
    assert memory.check(held) == ()
    # A step configured with a token layout's bound, saved before the layout left `dew.batch` (row 17332).
    bounded = StepIdentity("bound", "{}", exact=True, dependencies={
        "bound": {"class": "dew.layout:SegmentBound", "fields": {"max_segments": 4}}})
    laid = Plan("global", Manifest({"name": "test"}, (bounded,)), {"seed": 0}, {})
    held = json.loads(json.dumps(laid.record()))
    held["manifest"]["steps"][0]["dependencies"]["bound"]["class"] = "dew.batch:SegmentBound"
    assert laid.check(held) == ()

    from dew.decision.head import DecisionHead
    from dew.registry import from_record, to_record

    @dataclasses.dataclass(frozen=True)
    class Cast:
        identity = "cast@1"
        head: DecisionHead
        dtype: type = np.float64  # A callable the step uses, not a declaration of the head's dtype.

        def __call__(self, rows):
            return {"id": np.asarray([self.dtype(row["id"]) for row in rows], dtype=self.head.dtype)}

    def opened(step):
        chain = Pipeline(source()).repeat().batch(2, batch_fn=step).read("indexed")
        return contextlib.closing(compile(chain, loading=READ, resume="exact").train(DataPartition()))

    def former(node):
        if node.get("class") == "dew.decision.head.DecisionHead":
            node["attention_impl"] = "xla"
        return node

    def earlier(text):
        return json.dumps(json.loads(text, object_hook=former), sort_keys=True)

    head = DecisionHead(64, dtype=np.dtype("bfloat16"))
    rebuilt = from_record(DecisionHead, to_record(head, DecisionHead))
    with opened(Cast(head)) as reader, opened(Cast(rebuilt)) as resumed:
        next(reader)
        state = json.loads(reader.get_state())
        cursor = state["dew_global_position"]
        cursor["order"] = earlier(cursor["order"])
        for step in cursor["plan"]["manifest"]["steps"]:
            if step["config"].startswith("{"):
                step["config"] = earlier(step["config"])
        resumed.set_state(position := json.dumps(state).encode())
        np.testing.assert_array_equal(next(resumed)["id"], next(reader)["id"])
        for step in (Cast(DecisionHead(64, dtype=jax.numpy.float32)), Cast(head, jax.numpy.float64)):
            with opened(step) as different, pytest.raises(ValueError):
                different.set_state(position)


SHIFTED = """import dataclasses


@dataclasses.dataclass(frozen=True)
class Shifted:
    by: int
    rejects = False

    def __call__(self, row):
        return {**row, "id": row["id"] + self.by}
"""


GIVEN = """import dataclasses
from {shifted} import Shifted


@dataclasses.dataclass(frozen=True)
class Given:
    by: int
    version: int = 1

    def __call__(self, metadata):
        return Shifted(self.by)
"""


@pytest.mark.parametrize("read", ["indexed", "memory"])
def test_an_edit_to_a_configured_factorys_module_alone_is_environment(tmp_path, monkeypatch, read):
    """A configured step's factory comes from a module of its own. An edit to
    that file that leaves the factory alone changes nothing the position
    holds (the code and machine are the checkpoint step's, row 5862), so an
    exact resume reads on with no change named, where the plan names the
    step and where a memory read's rows name the steps that made them; the
    same factory configured otherwise, to make the same step, is refused."""
    shifted = tmp_path / f"shifted_{uuid4().hex}.py"
    shifted.write_text(SHIFTED)
    factory = GIVEN.format(shifted=shifted.stem)
    module = tmp_path / f"given_{uuid4().hex}.py"
    module.write_text(factory)
    monkeypatch.syspath_prepend(str(tmp_path))
    given = importlib.import_module(module.stem).Given

    def reader(version):
        configured = Configured(given(1, version), needs=())
        pipeline = Pipeline(source(8)).map(configured).shuffle(0).repeat().batch(2)
        return compile(pipeline, read=read, loading=READ).train(DataPartition())

    with contextlib.closing(reader(1)) as first:
        next(first)
        state = first.get_state()
        expected = listed(first, 2)
    module.write_text(factory + "# an edit that changes no code\n")
    with contextlib.closing(reader(1)) as edited:
        edited.set_state(state)
        assert edited.manifest_changes == ()
        assert listed(edited, 2) == expected
    with contextlib.closing(reader(2)) as other, pytest.raises(ValueError):
        other.set_state(state)


@dataclasses.dataclass(frozen=True)
class PhysicalMemory(Memory):
    physical: tuple[int, ...] = (4, 6, 10)

    def locality(self):
        return self.physical, False


def test_block_shuffle_is_a_complete_bounded_physical_order_and_resumes():
    stored = PhysicalMemory(source(20).values)
    configured = Pipeline(stored).shuffle(11, block_shards=2).repeat().batch(4)
    data = compile(configured, read="memory", loading=READ)
    reader = data.train(DataPartition())
    first = listed(reader, 5)
    ids = [value for batch in first for value in batch["id"]]
    assert sorted(ids) == list(range(20))
    state = reader.get_state()
    assert_resumes(data, reader, state)
    from dew.data.ordering import BlockShuffle

    blocked = BlockShuffle(grain.MapDataset.source(stored.values), stored.physical, 2, 11)
    order, blocks = blocked._epoch(0)
    assert len(order) == 3
    start = 0
    original_ends = np.cumsum(stored.physical)
    for end in blocks.ends:
        selected = {int(np.searchsorted(original_ends, blocked.placed(index), side="right"))
                    for index in range(start, int(end))}
        assert len(selected) <= 2
        start = int(end)
    changed = compile(Pipeline(stored).shuffle(11, block_shards=3).repeat().batch(4),
                      read="memory", loading=READ).train(DataPartition())
    with pytest.raises(ValueError):
        changed.set_state(state)
    changed.close()


def test_rows_split_from_a_laid_batch_batch_back_to_its_tree():
    """A laid batch's rows, each a record holding its row of the batch's `Coordinates`, batch back to the
    batch's own tree, the `Coordinates` stacked leaf by leaf as Grain batches any pytree (`record_batch`):
    a split pass's rows read so (row 5916)."""
    from dew.data.dataset import record_batch
    from dew.data.steps.generic import Coordinated

    window = {"text": np.arange(12, dtype=np.int32).reshape(2, 6),
              "text_segment_ids": np.asarray([[1, 1, 2, 2, 0, 0], [1, 1, 1, 0, 0, 0]], np.int32),
              "text_positions": np.asarray([[0, 1, 0, 1, 0, 0], [0, 1, 2, 0, 0, 0]], np.int32)}
    laid = Coordinated(("text",), 2).map(window)
    rows = [jax.tree.map(lambda leaf, at=at: leaf[at], laid) for at in range(2)]
    again = record_batch(rows)
    assert jax.tree.structure(again) == jax.tree.structure(laid)
    assert all(np.array_equal(left, right) for left, right in zip(jax.tree.leaves(again),
                                                                  jax.tree.leaves(laid), strict=True))


def unsized(record):
    """A step that reads a field the seventh record lacks."""
    return {**record, "size": record["sizes"][0]}


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_raising_step_raises_its_own_error_naming_the_step_and_its_record(read):
    """A record step that raises raises its own error, noting which step raised, in every read (row
    4117)."""
    rows = tuple({"id": index, "sizes": [index]} if index != 7 else {"id": index} for index in range(12))
    with pytest.raises(KeyError) as raised:
        list(iterate(Pipeline(Memory(rows)).map(unsized), read=read))
    assert any(unsized.__qualname__ in note for note in raised.value.__notes__)


@pytest.mark.parametrize("length", [20, 24])
def test_a_window_shuffle_read_by_index_draws_each_row_once_a_pass_as_grains_where_its_window_divides(length):
    """A window shuffle of an indexed read (`dew.data.ordering.PassWindows`), windows of 8: each pass of 20
    rows draws each once, its last window the 4 left; one of 24, which its windows divide, draws as Grain's
    window shuffle (`grain.experimental.WindowShuffleMapDataset`), pass after pass. Grain's drew 20 rows'
    last window as a whole one, wrapping into the first rows, so a pass drew some twice and missed others."""
    from grain import experimental

    data = compile(Pipeline(Memory({"x": np.arange(length)})).shuffle(5, window=8).repeat(2).batch(1),
                   read="indexed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as reader:
        drawn = [int(np.asarray(batch["x"]).reshape(-1)[0]) for batch in reader]
    assert sorted(drawn[:length]) == sorted(drawn[length:]) == list(range(length))
    assert drawn[:8] != list(range(8))
    grains = list(experimental.WindowShuffleMapDataset(grain.MapDataset.range(length), window_size=8,
                                                       seed=5).repeat(2))
    assert (drawn == grains) == (length % 8 == 0)


def test_a_window_shuffle_gives_grains_order_and_resumes_grains_saved_position():
    """A window shuffle over a streamed read (`dew.data.ordering.WindowShuffle`) gives its records in the
    order Grain's own window shuffle gives them (`grain.experimental.WindowShuffleIterDataset`), windows of 4
    over 11 records, the last short; and a position Grain's saves part way through a window resumes in it to
    the same records, as one it saves resumes in Grain's (row 15461: it subclassed Grain's private
    iterator, now Grain's public one)."""
    from grain import experimental

    from dew.data.ordering import WindowShuffle

    def stream() -> grain.IterDataset:
        return grain.MapDataset.range(11).to_iter_dataset()

    ours = WindowShuffle(stream(), window=4, seed=7)
    theirs = experimental.WindowShuffleIterDataset(stream(), window_size=4, seed=7)
    assert list(ours) == list(theirs) and sorted(ours) == list(range(11))
    # Six records in, two into the second window: both save the same position, field for field.
    reading = {"ours": iter(ours), "theirs": iter(theirs)}
    given = {name: [next(each) for _ in range(6)] for name, each in reading.items()}
    held = {name: dict(each.get_state()) for name, each in reading.items()}
    assert given["ours"] == given["theirs"] and held["ours"] == held["theirs"], held
    for saved, resumed in (("theirs", ours), ("ours", theirs)):
        # Into an iterator part way already, Dew's holding a window read ahead that the restore drops.
        rest = iter(resumed)
        next(rest)
        rest.set_state(held[saved])
        assert given[saved] + list(rest) == list(theirs), saved


def test_a_stored_artifact_reads_and_writes_a_token_layout_under_the_names_it_was_first_stored_by():
    """A token layout an artifact stores (`Coordinates`, its `Forks` among its fields, as a packed export
    writes its rows) is written under the module names stored artifacts hold, `dew.batch`'s, where it was
    first written from, and an artifact written there reads back as the layout it holds
    (`dew._records.MOVED_CLASSES`, row 17332: the export written before the layout moved to `dew.layout`
    failed to read, and an export written after it fingerprinted otherwise, an exact resume's comparison
    failing)."""
    from dew.data.sources import codec
    from dew.layout import Coordinates, Forks, coordinates

    def spelled(encoded: bytes, now: bytes, earlier: bytes) -> bytes:
        # The artifact naming `now` as `earlier`: its schema entry rewritten, its packed length with it.
        held = codec.unpack_dict_of_byte_arrays(encoded)
        return codec.pack_dict_of_byte_arrays({**held, "schema": held["schema"].replace(now, earlier)})

    parents = [[0, 1, 1]]
    forks = Forks(np.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    # Host arrays, as an export stores them.
    laid = jax.tree.map(np.asarray, dataclasses.replace(
        coordinates((1, 6), segments=np.asarray([[1, 1, 2, 2, 3, 3]])), forks=forks))
    encoded = codec.encode(laid)
    # The bytes an export written before the move holds: every type under its first module's name.
    stored = spelled(encoded, b"dew.layout", b"dew.batch")
    assert encoded == stored
    restored = codec.decode(stored)
    assert isinstance(restored, Coordinates) and isinstance(restored.forks, Forks)
    np.testing.assert_array_equal(np.asarray(restored.segments), np.asarray(laid.segments))
    np.testing.assert_array_equal(np.asarray(restored.forks.parents), np.asarray(parents))
    # A class that moved before stored artifacts named it where it is now keeps that name, and its earlier
    # one still reads.
    from dew.interop.source_options import SourceOptions

    options = codec.encode(SourceOptions())
    assert b"dew.interop.source_options" in options and b"dew.config.trainer" not in options
    earlier = codec.decode(spelled(options, b"dew.interop.source_options", b"dew.config.trainer"))
    assert isinstance(earlier, SourceOptions)


def test_a_store_named_by_a_moved_classs_earlier_path_resumes_under_that_name():
    """A store its user names with the text of a moved class's earlier path: a saved plan reads the name as
    given, as it reads every string no record names a class by, so the run resumes where it stopped (row
    17341: a saved plan read every string holding a moved class's earlier path as its path now)."""
    def opened():
        named = Memory([{"id": index} for index in range(12)], identity="dew.batch.Coordinates")
        chain = Pipeline(named).repeat().batch(2).read("indexed")
        return contextlib.closing(compile(chain, loading=READ, resume="exact").train(DataPartition()))

    with opened() as reader, opened() as resumed:
        next(reader)
        resumed.set_state(reader.get_state())
        assert next(resumed)["id"].tolist() == next(reader)["id"].tolist()


def test_a_replayed_stream_saved_naming_its_layout_where_it_moved_replays():
    """A replayed stream whose batches hold a token layout, its position saved by a Dew that wrote the layout
    naming `dew.layout` (between its move and row 17340): the digest it saved is one its batch is
    (`codec.content_fingerprints`), so it replays, and another batch's is refused (row 17340: only this
    Dew's digest read). The second digest is the layout's content as that Dew wrote it: its artifact's
    schema naming `dew.layout`."""
    import hashlib

    from dew.data.dataset import Replayed, batch_digest
    from dew.data.sources import codec
    from dew.layout import SegmentBound

    def batches():
        return iter([{"id": np.arange(2) + 2 * step, "bound": SegmentBound(4)} for step in range(3)])

    held = codec.unpack_dict_of_byte_arrays(codec.encode(SegmentBound(4), canonical=True))
    then = codec.pack_dict_of_byte_arrays({**held,
                                            "schema": held["schema"].replace(b"dew.batch", b"dew.layout")})
    assert codec.content_fingerprints(SegmentBound(4))[1] == hashlib.sha256(then).digest()
    stream = Replayed(batches)
    list(itertools.islice(stream, 2))
    digests = codec.content_fingerprints(list(batches())[1], opaque=True)
    assert len(digests) == 2 and digests[0].hex() == batch_digest(list(batches())[1])
    state = {**stream.get_state(), "last": digests[1].hex()}
    resumed = Replayed(batches)
    resumed.set_state(state)
    assert next(resumed)["id"].tolist() == [4, 5]
    with pytest.raises(ValueError):
        Replayed(batches).set_state({**state, "read": 1})


def test_a_saved_plan_reads_moved_classes_its_steps_describe_and_leaves_its_facts_as_written():
    """A position saved before the token layout left `dew.batch` (row 17332), whose step declares an identity
    and is described by its fields, one naming a layout's bound (`StepIdentity.of`'s structured
    configuration beside its declared name): its description reads as the bound's path now, so the run
    resumes; a declared identity that spells the earlier path, and a store's own facts holding the text
    of a class record (its label), read as written, the plan that wrote them resuming as it is (row
    17341: declared steps were left unread, and every class-like key anywhere rewritten)."""
    def plan_of(config: str, declared: str, label) -> Plan:
        step = StepIdentity("bound", config, exact=True, declared=declared)
        manifest = Manifest({"sources": [{"store": "memory", "label": label}]}, (step,))
        return Plan("global", manifest, {"seed": 0}, {})

    def described(path: str) -> str:
        return json.dumps({"bound": {"class": path, "max_segments": 4}, "class": "steps.Bounded"},
                          sort_keys=True)

    live = plan_of(described("dew.layout.SegmentBound"), "bounded@1", "memory")
    held = json.loads(json.dumps(live.record()))
    held["manifest"]["steps"][0]["config"] = described("dew.batch.SegmentBound")
    assert live.check(held) == ()
    labelled = plan_of("dew.batch.SegmentBound@1", "dew.batch.SegmentBound@1",
                       {"class": "dew.batch.Coordinates"})
    assert labelled.check(json.loads(json.dumps(labelled.record()))) == ()


def test_a_store_whose_facts_hold_a_plans_shape_resumes_with_them_as_written():
    """A store whose own facts (`Source.fingerprint`, its lineage) hold a list named `steps` of records
    shaped as a plan's step identities, one naming a moved class's earlier path, and one whose facts are
    keyed as a memory read's are: a saved plan reads and hashes a store's facts as written, never as a
    plan's steps, where no memory read of this process made the store, so the plan that wrote them resumes
    as it is (row 17385: the facts were read as steps and the moved class's path rewritten)."""
    lineage = {"steps": [{"name": "dew.batch.Coordinates", "config": "dew.batch.Coordinates",
                          "declared": None, "exact": True}]}
    # Its own facts as a memory read's are keyed, a store it read, the facts it derived and its steps.
    made = {"materialized": {"store": "upstream"}, "derived": {}, **lineage}
    for facts in ({"store": "lineage", "lineage": lineage}, made):
        plan = Plan("global", Manifest({"sources": [facts]}, ()), {"seed": 0}, {})
        held = json.loads(json.dumps(plan.record()))
        assert plan.check(held) == ()

