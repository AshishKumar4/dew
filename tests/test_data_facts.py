"""A dataset's facts (`Dataset.facts`), read without opening a reader: what its stores state, then what
each step makes of them, in order. They say what the first batch the chain makes holds."""

import contextlib
import dataclasses
import itertools
import json

import pytest

from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline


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
