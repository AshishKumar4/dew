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
        reader = data.train(DataPartition())
        try:
            listed(reader, 2)
        finally:
            reader.close()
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
        stream = data.train(DataPartition())
        try:
            return {(int(index), int(of)): int(draw) for batch in stream
                    for index, of, draw in zip(batch["id"], batch["member"], batch["draw"], strict=True)}
        finally:
            stream.close()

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
        stream = data.train(DataPartition())
        try:
            return {int(index): int(draw) for batch in stream
                    for index, at, draw in zip(batch["id"], batch["member"], batch["draw"], strict=True)
                    if at == of}
        finally:
            stream.close()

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
    rest = listed(reader, 4)
    reader.close()
    resumed = data.train(DataPartition())
    resumed.set_state(saved)
    assert listed(resumed, 4) == rest
    resumed.close()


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
    stream = data.train(DataPartition())
    targets = [0, 0]
    try:
        for batch in itertools.islice(stream, batches):
            for source, count in zip(batch["source"], batch["targets"], strict=True):
                targets[int(source)] += int(count)
    finally:
        stream.close()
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


def test_a_memory_read_weighs_a_token_mixture_by_the_targets_of_the_rows_it_holds():
    """A memory read that runs steps over its stores holds every row a mixture by tokens reads, so it
    counts their valid targets by the mixture's rule, not by the stores' stated counts of rows the
    steps changed: the order stays global, an epoch of it has a record count, and the corpora
    deliver equal targets by what their rows hold."""
    parts = [Pipeline(stated_rows("long", (2, 10, 10, 10)), name="long").map(Doubled()),
             Pipeline(stated_rows("short", (2, 2)), name="short")]
    mixed = mix([part.repeat() for part in parts], by="tokens")
    data = compile(mixed.map(Counted()).batch(8), read="memory", loading=READ)
    assert data.plan is not None and data.plan.lowering == "global" and data.steps_per_epoch is not None
    targets = delivered_targets(data, 8)
    assert abs(targets[0] - targets[1]) <= 19


@dataclasses.dataclass(frozen=True)
class Halved:
    """A random step that keeps the first half of a token row, as a random crop keeps a part, so the
    rows a corpus delivers hold fewer targets than the rows its read holds."""

    def __call__(self, row, rng):
        return {**row, "text": row["text"][: len(row["text"]) // 2]}


def test_a_token_mixture_weighs_a_corpus_by_the_targets_its_rows_deliver():
    """A corpus whose rows a step still to run changes, here a random crop to half, delivers other
    targets than the rows its read holds and its store states: the mixture by tokens counts them as
    they arrive, so both corpora deliver equal targets, to within one row's."""
    parts = [Pipeline(stated_rows("long", (20, 20, 20, 20)), name="long").random_map(Halved()),
             Pipeline(stated_rows("short", (4, 4)), name="short")]
    mixed = mix([part.repeat() for part in parts], by="tokens")
    data = compile(mixed.map(Counted()).batch(8), read="memory", loading=READ)
    targets = delivered_targets(data, 16)
    assert abs(targets[0] - targets[1]) <= 9


def test_a_token_mixture_counts_the_targets_a_corpus_delivers_after_its_repeat_changes_them():
    """A corpus whose rows a random crop changes after its repeat delivers other targets than its
    store states: the mixture by tokens weighs it by the targets its rows deliver, so both corpora
    deliver equal targets, to within one row's."""
    long = Pipeline(stated_rows("long", (20, 20, 20, 20)), name="long").repeat().random_map(Halved())
    mixed = mix([long, Pipeline(stated_rows("short", (4, 4)), name="short").repeat()], by="tokens")
    data = compile(mixed.map(Counted()).batch(8), read="memory", loading=READ)
    targets = delivered_targets(data, 16)
    assert abs(targets[0] - targets[1]) <= 9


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


@dataclasses.dataclass(frozen=True)
class Encoded(grain.MapTransform):
    """A step that stores a record as the artifact codec's bytes, which `Restored` reads back."""

    def map(self, element):
        from dew.data.sources.codec import encode

        return encode(element)


@dataclasses.dataclass(frozen=True)
class Restored(grain.MapTransform):
    """A step that reads back the record `Encoded` stored."""

    def map(self, element):
        from dew.data.sources.codec import decode

        return decode(element)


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


def test_a_token_mixture_weighs_its_corpora_by_their_stores_counts():
    """Mixed by tokens, two corpora whose stores state their counts deliver equal valid targets,
    in one global order weighed by those counts."""
    parts = [Pipeline(stated_rows("long", (2, 10, 10, 10)), name="long"),
             Pipeline(stated_rows("short", (2, 2)), name="short")]
    mixed = mix([part.repeat() for part in parts], by="tokens")
    data = compile(mixed.map(Counted()).batch(8), read="indexed", loading=READ)
    targets = delivered_targets(data, 8)
    assert abs(targets[0] - targets[1]) <= 9
    assert data.plan is not None and data.plan.lowering == "global"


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

    from dew.decision.head import DecisionHead

    @dataclasses.dataclass(frozen=True)
    class Cast:
        identity = "cast@1"
        head: DecisionHead

        def __call__(self, row):
            return {"id": np.asarray(row["id"], dtype=self.head.dtype)}

    def opened(step):
        chain = Pipeline(source()).map(step, identity="typed-step@1").repeat().batch(2)
        return compile(chain, read="indexed", loading=READ, resume="exact").train(DataPartition())

    with contextlib.closing(opened(Cast(DecisionHead(64, dtype=np.dtype("bfloat16"))))) as reader:
        next(reader)
        state = reader.get_state()
        expected = next(reader)["id"]
    # A global position holds its order as JSON text and its step configurations as JSON text too.
    legacy = json.loads(state)
    position = legacy["dew_global_position"]
    def earlier(text):
        return text.replace(json.dumps({"dtype": "bfloat16"}), json.dumps({"class": "jax.numpy.bfloat16"}))
    position["order"] = earlier(position["order"])
    for identity in position["plan"]["manifest"]["steps"]:
        identity["config"] = earlier(identity["config"])
    with contextlib.closing(opened(Cast(DecisionHead(64, dtype=jax.numpy.bfloat16)))) as resumed:
        for saved_state in (state, json.dumps(legacy).encode()):
            resumed.set_state(saved_state)
            np.testing.assert_array_equal(next(resumed)["id"], expected)
    with contextlib.closing(opened(Cast(DecisionHead(64, dtype=jax.numpy.float32)))) as changed, (
            pytest.raises(ValueError)):
        changed.set_state(state)

    # A finished phase keeps a digest of each host transform, not that transform in its order.
    from dew.data import Phase, Steps, phases

    host = Cast(DecisionHead(64, dtype=np.dtype("bfloat16")))
    chain = phases(Phase(Pipeline(source()).named("first"), Steps(1)),
                   Phase(Pipeline(source(17)).named("rest")))
    training = compile(chain.batch(2), read="streamed", host=(host,), loading=READ, resume="exact").train
    with contextlib.closing(training(DataPartition())) as active, (
            contextlib.closing(training(DataPartition()))) as restored:
        next(active)
        next(active)
        held = json.loads(active.get_state())
        identities = held["dew_step_phases"]["identities"]
        order, _, raw = identities[0].rpartition(" under plan ")
        parts = json.loads(raw)
        step = StepIdentity.of(host).semantic()
        parts["manifest steps"][-1] = fingerprint({**step, "config": earlier(step["config"])})[:12]
        identities[0] = f"{order} under plan {json.dumps(parts, sort_keys=True)}"
        restored.set_state(json.dumps(held).encode())
        np.testing.assert_array_equal(next(active)["id"], next(restored)["id"])

    @dataclasses.dataclass(frozen=True)
    class Convert:
        dtype: type

        def __call__(self, row):
            return {"id": self.dtype(row["id"])}

    with contextlib.closing(opened(Convert(np.float64))) as original, contextlib.closing(
            opened(Convert(jax.numpy.float64))) as other:
        next(original)
        with pytest.raises(ValueError):
            other.set_state(original.get_state())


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

    first = reader(1)
    try:
        next(first)
        state = first.get_state()
        expected = listed(first, 2)
    finally:
        first.close()
    module.write_text(factory + "# an edit that changes no code\n")
    edited = reader(1)
    try:
        edited.set_state(state)
        assert edited.manifest_changes == ()
        assert listed(edited, 2) == expected
    finally:
        edited.close()
    other = reader(2)
    try:
        with pytest.raises(ValueError):
            other.set_state(state)
    finally:
        other.close()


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
        selected = {int(np.searchsorted(original_ends, blocked.index(index), side="right"))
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
