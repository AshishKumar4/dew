"""A dataset's facts (`Dataset.facts`), read without opening a reader: what its stores state, then what
each step makes of them, in order. They say what the first batch the chain makes holds."""

import contextlib
import dataclasses
import itertools
import json
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any, NamedTuple, TypedDict

import pytest
import typing_extensions

from dew.data import Files, Loading, Memory, mix
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Configured, Pipeline
from dew.data.sources.concatenate import Concatenate

SCHEMAS_READ: list[str] = []
"""Each store whose files' schema a `SchemaCounted` read, by its URL."""


@dataclasses.dataclass(frozen=True)
class CastField:
    dtype: object

    def __call__(self, row):
        import numpy as np

        return {"x": np.asarray(row["x"], self.dtype)}


def test_an_exact_data_resume_reconstructs_the_saved_dtype():
    import numpy as np
    import pytest

    from dew.data.plan import PlanChanged
    from dew.registry import resolve_dtype

    def opening(dtype):
        chain = Memory({"x": np.arange(4)}).map(CastField(dtype), identity="cast-field@1").repeat().batch(2)
        data = compile(chain, read="indexed", loading=Loading(workers=0), resume="exact")
        return data.train(DataPartition())

    with contextlib.closing(opening(np.dtype("bfloat16"))) as stream:
        next(stream)
        saved, expected = stream.get_state(), next(stream)["x"]
    # A previous writer described the same scalar by its JAX class in the step's structured config.
    from dew import _position

    old = _position.read(saved)
    formerly = json.loads(json.dumps(old.plan))
    identity = next(s for s in formerly["manifest"]["steps"] if s.get("declared") == "cast-field@1")
    description = json.loads(identity["config"])
    description["dtype"] = {"class": "jax.numpy.bfloat16"}
    identity["config"] = json.dumps(description, sort_keys=True)
    for position in (saved, _position.encode(dataclasses.replace(old, plan=formerly))):
        with contextlib.closing(opening(resolve_dtype("bfloat16"))) as resumed:
            resumed.set_state(position)
            np.testing.assert_array_equal(next(resumed)["x"], expected)
    with contextlib.closing(opening(resolve_dtype("float32"))) as changed, pytest.raises(PlanChanged):
        changed.set_state(saved)


@dataclasses.dataclass(frozen=True)
class CastFactory:
    setting: CastField

    def __call__(self, facts):
        return self.setting


def test_a_saved_configured_mixture_and_published_generation_restore_under_the_same_dtype(
        tmp_path, monkeypatch):
    import jax.numpy as jnp
    import numpy as np
    import pytest

    from dew.data import plan
    from dew.data.cache import Cache
    from dew.data.compile import publish

    left, right = (Memory({"x": np.arange(i, i + 8)}, identity=str(i)) for i in (0, 100))
    loading = Loading(workers=0)

    def opened(dtype, other=None):
        members = [source.map(Configured(CastFactory(CastField(dt)), needs=(), one_to_one=True)).repeat()
                   for source, dt in ((left, dtype), (right, dtype if other is None else other))]
        return compile(mix(members, seed=1).batch(2), read="streamed", loading=loading,
                       resume="exact").train(DataPartition())

    def prefix(dtype):
        return left.map(CastField(dtype), identity="cast-field@1")

    # Drive the actual previous writer: scalar classes followed the ordinary class-description branch.
    with monkeypatch.context() as old:
        old.setattr(plan, "_dtype_class", lambda name: None)
        with contextlib.closing(opened(jnp.bfloat16, np.dtype("bfloat16"))) as source:
            next(source)
            cursor, expected = source.get_state(), next(source)["x"]
        generation = publish(prefix(jnp.bfloat16), Cache(str(tmp_path / "cast")),
                             read="memory", loading=loading)
    for dtype in (jnp.bfloat16, np.dtype("bfloat16")):
        with contextlib.closing(opened(dtype)) as restored:
            restored.set_state(cursor)
            np.testing.assert_array_equal(next(restored)["x"], expected)
        data = compile(prefix(dtype).cache(generation).batch(2), read="indexed", loading=loading)
        with contextlib.closing(data.train(DataPartition())) as cached:
            x = next(cached)["x"]
            np.testing.assert_array_equal(x, [0, 1])
            assert x.dtype == np.dtype("bfloat16")
    with contextlib.closing(opened(jnp.float32)) as changed, pytest.raises(plan.PlanChanged):
        changed.set_state(cursor)
    with pytest.raises(ValueError):
        compile(prefix(jnp.float32).cache(generation).batch(2), read="indexed", loading=loading)


class SchemaCounted(Files):
    """A file store that records reads of its Arrow schema."""

    @property
    def arrow(self):
        SCHEMAS_READ.append(str(self.url))
        return Files.arrow.func(self)


@dataclasses.dataclass(frozen=True)
class Met(Memory):
    """Records whose first memory read waits at `met` for another store's first memory read."""

    met: threading.Barrier | None = dataclasses.field(default=None, compare=False)
    waited: list = dataclasses.field(default_factory=list, compare=False)

    def records(self, read):
        if read == "memory" and not self.waited:
            self.waited.append(read)
            self.met.wait()
        return super().records(read)


class Widest:
    """The widest `x` a store holds, measured over each store a memory read reads."""

    fact = "widest"

    def __call__(self, records):
        return max(records[index]["x"] for index in range(len(records)))


@dataclasses.dataclass(frozen=True)
class Shifted:
    by: int

    def __call__(self, row):
        return {**row, "x": row["x"] + self.by}


def shifted(facts):
    return Shifted(facts["widest"])


def test_a_join_holds_unshaped_the_fields_every_member_holds_in_no_shape_in_common():
    """A join's facts (`concat`): a field every member holds of no fixed shape, a tokenizer's ids, is held of
    no fixed shape (`unshaped`), its fields mapping each to its shape untouched; one a member lacks is no
    field of the join (row 21559: a field of no fixed shape was dropped as gone)."""
    from dew.data import concat, text

    tokenized = [Memory([{"text": "ab" * index}], identity=f"t{index}").map(text.tokenize())
                 for index in (1, 2)]
    joined = concat(tokenized).facts()
    assert joined["unshaped"] == ["text"] and "text" not in joined.get("fields", {}), joined
    assert "unshaped" not in concat([tokenized[0], Memory([{"y": 1}], identity="y")]).facts()


def test_a_steps_fields_read_now_hold_what_it_leaves_unshaped_and_read_earlier_as_an_earlier_dew_did():
    """The fields records hold past a tokenizer: given them as their facts state them (`facts_past`,
    `seeded`), a field of no stated shape held of none, every field it holds, its ids under `text`, of no
    fixed shape, among them; given them as the readings before `WorkBalance.CARRIED` gave them
    (`fields_past`), as those read them, its ids gone (row 21559: a tokenizer's ids read as no field, and a
    balanced read of them refused)."""
    from dew.data import text
    from dew.data.facts import facts_past, fields_held, fields_past, seeded

    (tokenizing,) = Pipeline(Memory([{"text": "ab"}])).map(text.tokenize()).stages
    past = facts_past(tokenizing, seeded({"fields": {"label": [2]}}, ["text", "label"]))
    assert past is not None and set(fields_held(past)) == {"text", "label"}, past
    assert past["fields"] == {"label": [2]} and past["unshaped"] == ["text"], past
    assert fields_past(tokenizing, ["text", "label"]) == {"label"}


def test_two_stores_measured_whole_under_their_holdouts_are_read_at_once(tmp_path):
    """A memory read compiling a mix of two stores' held-out parts measures each store whole, reading
    the two at once, where one lock had each read wait on the other's (row 15391): each first read
    waits for the other's, which a lock held across them never lets come."""
    met = threading.Barrier(2, timeout=10)
    parts = [Pipeline(Met([{"x": first + index} for index in range(6)], identity=name, met=met)
                      ).holdout(records=2)[0] for first, name in ((0, "a"), (10, "b"))]
    pipeline = mix(parts, seed=0).map(Configured(shifted, needs=("widest",), measures=Widest())).batch(2)
    loader = compile(pipeline, read="memory", loading=Loading(workers=0))
    # Each row shifted by the wider store's widest `x`, the bound a mixture's step takes.
    assert min(next(loader.train(DataPartition()))["x"]) >= 15


def test_measured_facts_follow_each_branch_over_a_shared_store():
    source = Pipeline(Memory([{"x": 1}, {"x": 2}]))
    measured = Configured(shifted, needs=("widest",), measures=Widest())
    train, held = source.map(measured), source.map(Shifted(10)).map(measured)
    data = compile(train.batch(2), validation=held.batch(2), read="memory", loading=Loading(workers=0))
    assert data.val is not None
    for opened, values in ((data.train, [3, 4]), (data.val, [23, 24])):
        with contextlib.closing(opened(DataPartition())) as stream:
            assert next(stream)["x"].tolist() == values


def test_a_deferred_phase_uses_the_frame_its_run_compiled():
    """A run reads the frame as it stood when its read compiled, its phases yet to open too, and one compiled
    after the frame changed reads its rows as they stand then."""
    import pandas as pd

    from dew.data import Phase, Tokens, phases
    from dew.data.dataset import PhasedStream

    frame = pd.DataFrame({"x": list(range(8))})
    train, _ = Memory(frame).holdout(records=1)
    chain = phases(Phase(train, Tokens(2)), Phase(train)).batch(2)
    loading = Loading(workers=0)
    first = compile(chain, read="memory", loading=loading)
    frame["x"] += 100
    second = compile(chain, read="memory", loading=loading)
    for data, start in ((first, 1), (second, 101)):
        with contextlib.closing(data.train(DataPartition())) as stream:
            assert isinstance(stream, PhasedStream)
            assert next(stream)["x"].tolist() == [start, start + 1]
            stream.ending(stream.get_state())
            assert next(stream)["x"].tolist() == [start + 2, start + 3]


@dataclasses.dataclass(frozen=True)
class CountReads(Files):
    opened: list = dataclasses.field(default_factory=list, compare=False)

    def records(self, read):
        if read == "memory":
            self.opened.append(self.url)
        return super().records(read)


def counted_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps({"x": i, "text": str(i), "left": "ab"[i % 2], "right": "c"}) + "\n"
                            for i in range(8)))
    return CountReads(str(path), format="jsonl")


def test_a_deferred_phase_reopens_its_file_only_once(tmp_path):
    from dew.data import Phase, Tokens, phases
    from dew.data.dataset import PhasedStream

    store = counted_file(tmp_path)
    chain = phases(Phase(store, Tokens(2)), Phase(store)).batch(2)
    data = compile(chain, read="memory", loading=Loading(workers=0))
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert isinstance(stream, PhasedStream)
        assert next(stream)["x"].tolist() == [0, 1]
        store.opened.clear()
        stream.ending(stream.get_state())
        assert next(stream)["x"].tolist() == [2, 3]
        assert store.opened == [store.url]


def test_a_memory_source_states_the_target_rule_of_its_current_rows():
    from dew.data.steps.text import CountTargets

    rows = [{"text": [1, 2, 7]}]
    tokens = Memory(rows)
    assert tokens.metadata()["count_rules"] == []
    rows[0] = CountTargets(pad_id=7).map(rows[0])
    assert tokens.metadata()["count_rules"] == [[None, 7]]


def test_a_seeded_streamed_mix_of_raw_parquet_stores_reads_no_schema_to_compile(tmp_path):
    """A seeded mix of raw Parquet stores read as streams compiles reading none of its members' schemas,
    whose facts its plan asks nothing of: the tokenizer contract's facts no raw store's schema states, a
    stream pins no member's facts, its shards are named by its files' paths, and its lengths are a fact of
    a plan that packs by them alone (plan version 17; row 9009: compiling read each member's schema four
    times); its read opens the members it draws."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dew.data.pipeline import Pipeline

    for name in ("a", "b"):
        pq.write_table(pa.table({"x": list(range(8))}), tmp_path / f"{name}.parquet")
    members = [Pipeline(SchemaCounted(str(tmp_path / f"{name}.parquet")), name=name) for name in ("a", "b")]
    SCHEMAS_READ.clear()
    loader = compile(mix(members, seed=3).batch(2), read="streamed", loading=Loading(workers=0))
    assert SCHEMAS_READ == []
    with contextlib.closing(loader.train(DataPartition())) as stream:
        next(stream)
    assert SCHEMAS_READ


def test_a_seeded_streamed_mix_of_committed_stores_states_the_fields_their_manifests_state(tmp_path):
    """A seeded mix of committed stores, each manifest stating its records' field `x` three wide, read as a
    stream, one member two of them joined as one store (`concat`): the compiled read states `x` as their
    manifests state it (`Loader.fields`), which a run's batches are held to, opening none of their records'
    files to say so (row 21818: a stream's lazily drawn members stated nothing, and no field was held to its
    shape; row 21842: a drawn join of committed stores stated none)."""
    import numpy as np

    from dew.data import concat
    from dew.data.sinks import export

    stores = []
    for name in ("a", "b", "c"):
        export(Memory([{"x": np.full(3, index, np.int32)} for index in range(4)]), str(tmp_path / name),
               metadata={"fields": {"x": [3]}})
        stores.append(Files(str(tmp_path / name)))
    members = [concat(stores[:2]).named("ab"), Pipeline(stores[2], name="c")]
    loader = compile(mix(members, seed=3).batch(2), read="streamed", loading=Loading(workers=0))
    assert loader.fields == {"x": (3,)}


def test_a_view_over_a_raw_parquet_store_states_its_asked_facts_reading_no_schema(tmp_path):
    """A view over a raw Parquet store (a record slice of it, as a holdout cuts one) asked for the tokenizer
    contract's facts, none of which its schema states, answers none, reading no schema; asked for its
    class names, it answers its store's, read off its schema (`asked`; row 11638: a view asked off all its
    store's facts, its schema read for each)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dew.data.holdout import RecordSlice
    from dew.data.sources.base import TOKENIZER_CONTRACT, asked

    pq.write_table(pa.table({"x": list(range(8))}), tmp_path / "rows.parquet")
    view = RecordSlice(SchemaCounted(str(tmp_path / "rows.parquet")), 2)
    SCHEMAS_READ.clear()
    assert asked(view, TOKENIZER_CONTRACT) == {} and SCHEMAS_READ == []
    # Its own facts stated as its full facts state them (row 11638's review: a view's own were dropped).
    assert asked(view, ("held_out",)) == {"held_out": 2} and SCHEMAS_READ == []
    assert asked(view, ("class_names",)) == {"class_names": {}} and SCHEMAS_READ
    assert view.metadata()["held_out"] == 2



class _Stating(Memory):
    """Rows held in memory that state their count, their texts' length and a scalar label, as a store does
    (`dew.data.pipeline.Stated`)."""

    def stated(self):
        return {"rows": len(self.values), "fields": {"text": [len(self.values[0]["text"])], "label": []}}


def test_a_join_of_stores_states_the_fields_a_join_of_their_chains_states():
    """Two stores of texts of two lengths beside a scalar label: their join as one store (`Concatenate`)
    states the fields a join of their chains states, the label of its shape and the text of none, their
    counts added (row 21723: the store join stated no field at all where one field's shapes differed)."""
    from dew.data import concat
    from dew.data.facts import UNSHAPED, folded

    short = _Stating([{"text": [1, 2], "label": 0} for _ in range(3)], identity="short")
    long = _Stating([{"text": [1, 2, 3, 4], "label": 1} for _ in range(5)], identity="long")
    stores, chains = folded(concat([short, long])), folded(concat([Pipeline(short), Pipeline(long)]))
    held = [(facts.get("fields"), facts.get(UNSHAPED), facts.get("rows")) for facts in (stores, chains)]
    assert held == [({"label": []}, ["text"], 8)] * 2, held


def test_two_concatenations_sharing_a_store_measured_whole_read_it_one_at_a_time(tmp_path):
    shared = counted_file(tmp_path)
    parts = [Pipeline(Concatenate((shared, Memory([{"x": 10 + index} for index in range(6)], identity=name))))
             .holdout(records=2)[0] for name in ("b", "c")]
    measured = Configured(shifted, needs=("widest",), measures=Widest())
    pipeline = mix(parts, seed=0).map(measured).select_columns("x").batch(2)
    data = compile(pipeline, read="memory", loading=Loading(workers=0))
    with contextlib.closing(data.train(DataPartition())) as stream:
        assert min(next(stream)["x"]) >= 17
    assert shared.opened == [shared.url]


def test_published_holdout_parts_place_their_rows_from_one_file_read(tmp_path):
    from dew.data.cache import Cache
    from dew.data.compile import publish

    source, loading = counted_file(tmp_path), Loading(workers=0)
    def shifted_rows(part):
        return part.map(Shifted(10), identity="plus-ten@1")

    generation = publish(shifted_rows(source), Cache(str(tmp_path / "cache")), read="memory", loading=loading)
    published = len(source.opened)
    source.opened.clear()
    train, held = (shifted_rows(part).cache(generation).batch(2) for part in source.holdout(records=2))
    data = compile(train, validation=held, read="memory", loading=loading)
    for reader, values in ((data.train, [12, 13]), (data.val, [10, 11])):
        with contextlib.closing(reader(DataPartition())) as stream:
            assert next(stream)["x"].tolist() == values
    assert (published, len(source.opened)) == (1, 1)


def test_decision_tables_over_one_file_share_rows_but_infer_their_own_options(tmp_path):
    from dew.decision.data import decisions

    shared = counted_file(tmp_path)

    def classified(row):
        example = row["example"]
        question = example.questions["label"]
        return {"options": len(question.options), "answer": question.index(example.answers["label"])}

    left, right = (decisions(shared, label=key).map(classified).batch(2) for key in ("left", "right"))
    data = compile(left, validation=right, read="memory", loading=Loading(workers=0))
    for reader, options, answers in ((data.train, [2, 2], [0, 1]), (data.val, [1, 1], [0, 0])):
        with contextlib.closing(reader(DataPartition())) as stream:
            batch = next(stream)
            assert batch["options"].tolist() == options and batch["answer"].tolist() == answers
    assert shared.opened == [shared.url]


@dataclasses.dataclass(frozen=True)
class SeededStep:
    """A step holding a typed PRNG key whose implementation `dew.data.plan` states through `_stated`."""

    seed: object

    def __call__(self, row):
        return row


def _write_external_recursive_step(directory, module_name: str, bias: int):
    """Writes a real user-source module with a recursive step so `StepIdentity` hashes its reached code."""
    import importlib
    import sys

    module_path = directory / f"{module_name}.py"
    module_path.write_text(
        f"OFFSET = {bias}\n"
        "def bump(row, depth=1):\n"
        "    if depth <= 0:\n"
        "        return {**row, 'x': row['x'] + OFFSET}\n"
        "    return bump(row, depth - 1)\n"
    )
    sys.modules.pop(module_name, None)
    importlib.invalidate_caches()
    return importlib.import_module(module_name)


def _pull_rows(stream, count: int) -> list[int]:
    return [int(value) for batch in itertools.islice(stream, count) for value in batch["x"]]


def _plan_versions(saved: bytes, version: int | None = None):
    """The versions of the data plans a saved position holds (`Plan.record`'s, each the mapping of a plan's
    rules, manifest and version), found by those fields whatever other versions the position holds; given a
    `version`, the position with each plan's at it instead, encoded again."""
    state, plans = json.loads(saved), []

    def walk(node):
        if isinstance(node, dict):
            if {"rules", "manifest", "version"} <= node.keys():
                plans.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(state)
    if version is None:
        return [plan["version"] for plan in plans]
    for plan in plans:
        plan["version"] = version
    return json.dumps(state).encode()


class WeightedLabel(NamedTuple):
    label: int
    weight: int


@dataclasses.dataclass(frozen=True)
class Labels:
    classes: dict
    observer: object = dataclasses.field(default=None, compare=False)

    def __call__(self, row):
        choices = self.classes.get(1, ())
        label = (choices.label if isinstance(choices, WeightedLabel)
                 else sum(choices) if isinstance(choices, tuple) else choices[0])
        return {"x": row["x"] + label}


@dataclasses.dataclass(frozen=True)
class BoundLabels:
    step: Labels
    reader: Callable = dataclasses.field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "reader", self.read)

    def read(self, row):
        return self.step(row)

    def __call__(self, row):
        return self.reader(row)


@dataclasses.dataclass(frozen=True)
class Filled:
    values: Any

    def __call__(self, row):
        return {"x": row["x"] + self.values.filled()[0]}


def _label_resume(step, same, first, changes):
    from dew.data.plan import PlanChanged

    def read(transform):
        rows = Memory([{"x": i} for i in range(6)], identity="labels")
        data = compile(rows.map(transform).batch(2), read="indexed", loading=Loading(workers=0),
                       resume="exact")
        return contextlib.closing(data.train(DataPartition()))

    with read(step) as source:
        assert _pull_rows(source, 1) == [first, first + 1]
        position = source.get_state()
    with read(same) as resumed:
        resumed.set_state(position)
        assert _pull_rows(resumed, 1) == [first + 2, first + 3]
    for transform, other in changes:
        with read(transform) as changed, read(transform) as same_change:
            assert _pull_rows(changed, 1) == [other, other + 1]
            same_change.set_state(changed.get_state())
            assert _pull_rows(same_change, 1) == [other + 2, other + 3]
            with pytest.raises(PlanChanged):
                changed.set_state(position)


@pytest.mark.parametrize("bound", [False, True])
def test_a_generated_step_resumes_on_its_deciding_fields_including_keys_and_sequence_types(bound):
    def labelled(classes, observer=None):
        step = Labels(classes, observer)
        return BoundLabels(step) if bound else step

    _label_resume(labelled({1: (2, 5)}), labelled({1: (2, 5)}, lambda _: None), 7,
                  [(labelled({"1": (2, 5)}), 0), (labelled({1: [2, 5]}), 2),
                   (labelled({1: WeightedLabel(2, 5)}), 2)])


class TypedLabel(TypedDict):
    label: int
    weight: int


class ExtendedLabel(typing_extensions.TypedDict):
    label: int
    weight: int


@dataclasses.dataclass(frozen=True)
class DataLabel:
    label: int
    weight: int


@dataclasses.dataclass(frozen=True)
class NamedRecord:
    def __call__(self, row):
        return {"x": row["x"] + WeightedLabel(2, 5).label}


@dataclasses.dataclass(frozen=True)
class TypedRecord:
    def __call__(self, row):
        return {"x": row["x"] + TypedLabel(label=2, weight=5)["label"]}


@dataclasses.dataclass(frozen=True)
class ExtendedRecord:
    def __call__(self, row):
        return {"x": row["x"] + ExtendedLabel(label=2, weight=5)["label"]}


@dataclasses.dataclass(frozen=True)
class DataRecord:
    def __call__(self, row):
        return {"x": row["x"] + DataLabel(2, 5).label}


@pytest.mark.parametrize("step", [NamedRecord, TypedRecord, ExtendedRecord, DataRecord])
def test_a_step_making_a_record_of_a_class_its_annotations_declare_resumes_exactly(step):
    """A step that makes a record of a class whose annotations declare its fields, a named tuple, a typed
    dict, `typing_extensions`'s typed dict or a dataclass, resumes exactly where its read was saved, on Python
    3.12 and 3.14 alike: on 3.14 the provider a library made around the class body's annotations is Python's
    machinery, as 3.12's `__annotations__` is (row 21653: a named tuple's provider was read as the program's
    code, the namespace of its class body walked and its cell refused, so the step had no identity on 3.14;
    row 21677: so was `typing_extensions`'s own provider)."""
    _label_resume(step(), step(), 2, [])


@dataclasses.dataclass(frozen=True)
class Offset:
    reader: Callable

    def __call__(self, row):
        return {"x": row["x"] + self.reader(b"label")}


def _offset():
    return 7


def test_a_bound_lookup_holds_its_table_and_its_missing_key_factory():
    _label_resume(Offset({b"label": 0}.get), Offset({b"label": 0}.get), 0, [(Offset({b"label": 7}.get), 7)])
    _label_resume(Offset(defaultdict(int).__getitem__), Offset(defaultdict(int).__getitem__), 0,
                  [(Offset(defaultdict(_offset).__getitem__), 7)])


@pytest.mark.parametrize("captured", [False, True])
def test_a_changed_mask_or_fill_changes_the_rows_and_refuses_exact_resume(captured):
    import numpy as np

    def label(mask, fill):
        values = np.ma.array([7], mask=[mask], fill_value=fill)

        def step(row):
            return {"x": row["x"] + values.filled()[0]}

        return step if captured else Filled(values)

    _label_resume(label(mask=True, fill=3), label(mask=True, fill=3), 3,
                  [(label(mask=False, fill=3), 7), (label(mask=True, fill=4), 4)])


@pytest.mark.parametrize("read", ["streamed", "indexed"])
def test_an_exact_resume_holds_a_steps_reached_code_and_random_key(read, tmp_path, monkeypatch):
    """A position of a read through a user's recursive step, which declares no identity, and a step holding a
    typed random key resumes exactly onto the rows after; with another key, or once the code the step reaches
    changed, it is refused, as is a position saved under another plan version."""
    import jax

    from dew.data.plan import PLAN_VERSION, PlanChanged

    monkeypatch.syspath_prepend(str(tmp_path))
    module = f"external_step_{read}"
    external = _write_external_recursive_step(tmp_path, module, bias=10)

    def opened(step, seed: int):
        chain = (Pipeline(Memory([{"x": index} for index in range(12)], identity="rows"))
                 .map(step).map(SeededStep(jax.random.key(seed))).batch(2))
        return contextlib.closing(compile(chain, read=read, loading=Loading(workers=0),
                                          resume="exact").train(DataPartition()))

    with opened(external.bump, 0) as saving:
        assert _pull_rows(saving, 2) == [10, 11, 12, 13]
        saved = saving.get_state()
    with opened(external.bump, 0) as resumed:
        resumed.set_state(saved)
        assert _pull_rows(resumed, 2) == [14, 15, 16, 17]
    assert _plan_versions(saved) == [PLAN_VERSION]
    with opened(external.bump, 0) as another, pytest.raises(PlanChanged) as refused:
        another.set_state(_plan_versions(saved, PLAN_VERSION - 1))
    assert refused.value.differs == ("version",)
    with opened(external.bump, 1) as rekeyed, pytest.raises(PlanChanged):
        rekeyed.set_state(saved)
    with opened(_write_external_recursive_step(tmp_path, module, bias=20).bump, 0) as edited, pytest.raises(
            PlanChanged):
        edited.set_state(saved)
