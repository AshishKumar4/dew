"""A dataset's facts (`Dataset.facts`), read without opening a reader: what its stores state, then what
each step makes of them, in order. They say what the first batch the chain makes holds."""

import contextlib
import dataclasses
import itertools
import json
import threading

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


def test_recompiling_a_changed_frame_reads_its_current_rows():
    import pandas as pd

    frame = pd.DataFrame({"x": [1, 2]})
    source = Memory(frame)
    chain = source.batch(2)
    for values in ([1, 2], [7, 9]):
        frame["x"] = values
        data = compile(chain, read="memory", loading=Loading(workers=0))
        with contextlib.closing(data.train(DataPartition())) as stream:
            assert next(stream)["x"].tolist() == values


def test_a_deferred_phase_uses_the_frame_its_run_compiled():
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

def test_a_position_saved_under_plan_16_of_a_store_stating_lengths_resumes_under_17(tmp_path):
    """A store whose files state each row's length (a `length` column), read whole with no packing: a
    position its read saved under plan 16, which recorded every store's lengths, resumes under this Dew's
    plan (17), which records them only where a step packs by them, onto the rows after (row 9009's review:
    the earlier plan's derived facts were compared with this Dew's)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dew.data.pipeline import Pipeline
    from dew.data.plan import DECIDED, described_under

    pq.write_table(pa.table({"x": list(range(12)), "length": [3] * 12}), tmp_path / "rows.parquet")

    def loader():
        return compile(Pipeline(Files(str(tmp_path / "rows.parquet"))).batch(2), read="streamed",
                       loading=Loading(workers=0))

    def read(stream, count) -> list[int]:
        return [int(value) for batch in itertools.islice(stream, count) for value in batch["x"]]

    # Its plan described as plan 16 describes it, every store's lengths among its facts, and saved as 16's.
    with described_under(DECIDED), contextlib.closing(loader().train(DataPartition())) as saving:
        assert read(saving, 2) == [0, 1, 2, 3]
        position = json.loads(saving.get_state())
    position["dew_data_plan"]["version"] = DECIDED
    saved = json.dumps(position).encode()
    with contextlib.closing(loader().train(DataPartition())) as resumed:
        resumed.set_state(saved)
        assert read(resumed, 2) == [4, 5, 6, 7]



@dataclasses.dataclass(frozen=True)
class Normalized:
    """A step whose two fields hold equal tuples (a normalizer's mean and deviation)."""

    mean: tuple
    std: tuple

    def __call__(self, row):
        return row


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


def test_a_plan_before_shared_parts_describes_each_part_wherever_it_is_met():
    """A step whose fields hold equal parts is described as plans before `SHARED` described it, each part
    in full wherever it is met, where a position saved under them is compared (`described_under`); under
    this Dew's plan, the part met again is a reference to the first (row 16875: a run saved before resumed
    its data as changed, its saved description written whole)."""
    from dew._canonical import SAME
    from dew.data.plan import ASKED, described_under, structured

    step = Normalized(mean=(1, 2, 3), std=(1, 2, 3))
    name = f"{Normalized.__module__}.{Normalized.__qualname__}"
    with described_under(ASKED):
        assert structured(step) == {"class": name, "mean": [1, 2, 3], "std": [1, 2, 3]}
    assert structured(step) == {"class": name, "mean": [1, 2, 3], "std": {SAME: 1}}


def test_a_position_saved_under_plan_17_of_a_step_with_equal_parts_resumes_under_18(tmp_path):
    """A position a read saved under plan 17, whose step holds equal parts it described twice, resumes under
    this Dew's plan (18), which describes them once, onto the rows after (row 16875)."""
    from dew.data.plan import ASKED, described_under

    def loader():
        return compile(Pipeline(Memory([{"x": index} for index in range(12)], identity="rows"))
                       .map(Normalized(mean=(1, 2, 3), std=(1, 2, 3))).batch(2), read="streamed",
                       loading=Loading(workers=0))

    def read(stream, count) -> list[int]:
        return [int(value) for batch in itertools.islice(stream, count) for value in batch["x"]]

    with described_under(ASKED), contextlib.closing(loader().train(DataPartition())) as saving:
        assert read(saving, 2) == [0, 1, 2, 3]
        position = json.loads(saving.get_state())
    position["dew_data_plan"]["version"] = ASKED
    with contextlib.closing(loader().train(DataPartition())) as resumed:
        resumed.set_state(json.dumps(position).encode())
        assert read(resumed, 2) == [4, 5, 6, 7]


@dataclasses.dataclass
class Called:
    """A step's owner holding its own bound method as a callback."""

    callback: object = None

    def handle(self, row):
        return row


def test_a_plan_before_shared_parts_writes_a_cycle_back_where_its_container_repeats():
    """Under plans before `SHARED`, a part met again on its own path is a reference back to it only where it
    is a container (a generated instance, a sequence, a mapping), as those plans' walk held containers alone
    on its path: a bound method whose owner holds it again is written again, down to its owner met again
    (row 16875's review)."""
    from dew.data.plan import ASKED, described_under, structured

    owner = Called()
    owner.callback = owner.handle
    with described_under(ASKED):
        described = structured(owner.callback)
    name = f"{Called.__module__}.{Called.__qualname__}"
    assert described["of"]["callback"]["method"] == described["method"], described
    assert described["of"]["callback"]["of"] == ["again", name, 1], described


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


def _stamp_plan_version(raw_state: bytes, read_mode: str, version: int) -> tuple[bytes, dict]:
    """Stamps `version` onto a captured position's plan record for historical-writer replay."""
    from dew import _position

    if read_mode == "streamed":
        envelope = json.loads(raw_state)
        saved_plan = envelope["dew_data_plan"]
        saved_plan["version"] = version
        return json.dumps(envelope).encode(), saved_plan
    decoded = _position.read(raw_state)
    saved_plan = json.loads(json.dumps(decoded.plan))
    saved_plan["version"] = version
    return _position.encode(dataclasses.replace(decoded, plan=saved_plan)), saved_plan


def _seeded_key_entry(saved_plan: dict):
    """Returns the serialized PRNG key statement for `SeededStep` from `saved_plan`."""
    seeded = next(
        json.loads(step["config"])
        for step in saved_plan["manifest"]["steps"]
        if step["name"].endswith(".SeededStep")
    )
    return seeded["seed"]["key"]


def _pull_rows(stream, count: int) -> list[int]:
    return [int(value) for batch in itertools.islice(stream, count) for value in batch["x"]]


def test_positions_saved_under_plan_18_and_17_with_code_and_prng_key_resume_under_19(
        tmp_path, monkeypatch):
    """Positions saved under plan 18 (`SHARED`, legacy `canonical` JSON) and plan 17 (`ASKED`, expanded
    `whole` JSON) with external recursive step code and a typed PRNG key resume exactly under plan 19
    (`CANONICAL`, Rime `canon:v4:` digests), while code or key changes still raise `PlanChanged`."""
    import hashlib
    from typing import Literal

    import jax
    import pytest

    from dew._stated import stated
    from dew.data.plan import ASKED, CANONICAL, SHARED, PlanChanged, described_under

    monkeypatch.syspath_prepend(str(tmp_path))
    module_name = f"ext_plan_v19_{abs(hash(str(tmp_path)))}"
    external = _write_external_recursive_step(tmp_path, module_name, bias=10)
    seed_key = jax.random.key(0)

    def loader(step_fn, key_value, read_mode: str):
        chain = (
            Pipeline(Memory([{"x": index} for index in range(12)], identity="rows"))
            .map(step_fn)
            .map(SeededStep(key_value))
            .batch(2)
        )
        return compile(chain, read=read_mode, loading=Loading(workers=0), resume="exact")

    with contextlib.closing(loader(external.bump, seed_key, "streamed").train(DataPartition())) as current:
        assert _pull_rows(current, 1) == [10, 11]
        v19_plan = json.loads(current.get_state())["dew_data_plan"]
    assert v19_plan["version"] == CANONICAL
    v19_key = _seeded_key_entry(v19_plan)
    assert isinstance(v19_key, str) and v19_key.startswith("canon:v4:")

    expected_reached = {
        ASKED: hashlib.sha256(
            json.dumps(stated(external.bump, f"the data step code {module_name}.bump", whole=True),
                       sort_keys=True).encode()
        ).hexdigest(),
        SHARED: hashlib.sha256(
            json.dumps(stated(external.bump, f"the data step code {module_name}.bump", legacy="shared"),
                       sort_keys=True).encode()
        ).hexdigest(),
    }
    assert len({v19_plan["reached"][0][0], expected_reached[ASKED], expected_reached[SHARED]}) == 3

    legacy_modes: tuple[tuple[int, Literal["whole", "shared"]], ...] = (
        (SHARED, "shared"),
        (ASKED, "whole"),
    )
    for old_version, legacy_mode in legacy_modes:
        expected_key = stated(seed_key.dtype, "a step's key type", legacy=legacy_mode)
        for read_mode in ("streamed", "indexed"):
            with described_under(old_version), contextlib.closing(
                loader(external.bump, seed_key, read_mode).train(DataPartition())
            ) as saving:
                assert _pull_rows(saving, 2) == [10, 11, 12, 13]
                stamped, saved_plan = _stamp_plan_version(saving.get_state(), read_mode, old_version)
            assert saved_plan["reached"][0] == [expected_reached[old_version]]
            assert _seeded_key_entry(saved_plan) == expected_key
            with contextlib.closing(
                loader(external.bump, seed_key, read_mode).train(DataPartition())
            ) as resumed:
                resumed.set_state(stamped)
                assert _pull_rows(resumed, 2) == [14, 15, 16, 17]
            with (
                contextlib.closing(
                    loader(external.bump, jax.random.key(1), read_mode).train(DataPartition())
                ) as wrong_key,
                pytest.raises(PlanChanged),
            ):
                wrong_key.set_state(stamped)

    with described_under(SHARED), contextlib.closing(
        loader(external.bump, seed_key, "streamed").train(DataPartition())
    ) as saving_v18:
        assert _pull_rows(saving_v18, 1) == [10, 11]
        v18_bytes, _ = _stamp_plan_version(saving_v18.get_state(), "streamed", SHARED)
    edited = _write_external_recursive_step(tmp_path, module_name, bias=20)
    with (
        contextlib.closing(loader(edited.bump, seed_key, "streamed").train(DataPartition())) as mutated,
        pytest.raises(PlanChanged),
    ):
        mutated.set_state(v18_bytes)
