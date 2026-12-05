"""Programs one process compiles at Dew's compile point, kept (`dew.training.ahead.keeping`) and handed to a
later process (`dew.training.ahead.kept`) by their fingerprint: the digest of the lowered program, its trees
and its arguments' types under its compile options (`dew.nn.kernels.options.program_digest`), with the
target they were built for. A handed call traces and lowers as it would and runs the kept executable of the
program it lowers to; any other compiles (training.md §6)."""

import dataclasses
import enum
import os

import jax
import jax.numpy as jnp
import numpy as np
import process_support
import pytest

KEPT_MODULE = '''
import dataclasses
import os

import jax.numpy as jnp

from dew._facts import traced_fact

OFFSET = 0


@dataclasses.dataclass(frozen=True)
class Scale:
    by: int


def scaled(scale, values):
    return jnp.tanh(values) * scale.by


def shifted(values):
    return values + OFFSET


def chosen(flag, values):
    return values + (1 if flag is None else 2)


def _by(values):
    return values * OFFSET


def helped(values):
    return _by(values)


def nested(values):
    return (lambda held: held - OFFSET)(values)


@dataclasses.dataclass(frozen=True)
class Factor:
    factor = 1

    def __call__(self, values):
        return values * self.factor


def applied(factor, values):
    return factor(values)


@traced_fact
def kept_fact():
    return os.environ.get("KEPT_FACT")
'''
"""The module the kept programs' functions and their static argument's class are defined in
(tests/kept_programs_worker.py), which each test writes beside its file: a user's own, outside any installed
distribution, with a setting its code changes at run time (`OFFSET`) and a fact of the process it declares
its traces read (`kept_fact`)."""

UNCACHED = {"JAX_ENABLE_COMPILATION_CACHE": "false"}
"""A process with JAX's persistent cache off: each program no file hands it compiles, which its compile
telemetry names."""


def kept_worker(directory, mode: str, scale: int = 2, offset: int = 1, environment=None) -> dict:
    """What tests/kept_programs_worker.py prints in a fresh process with JAX's persistent cache off
    (`UNCACHED`): `mode` over the programs file in `directory` at `scale` and `offset`, `kept_module` read
    from `directory`, with `environment`'s variables beside this process's."""
    path = os.pathsep.join((str(directory), str(process_support.REPO_ROOT / "src"),
                            str(process_support.REPO_ROOT / "tests")))
    return process_support.fresh(process_support.REPO_ROOT / "tests" / "kept_programs_worker.py", mode,
                                 str(directory / "programs.dew-aot"), str(scale), str(offset),
                                 cwd=process_support.REPO_ROOT,
                                 variables={"PYTHONPATH": path, **UNCACHED, **(environment or {})})


def kept_in(directory, scale: int = 2, offset: int = 1, module: str = KEPT_MODULE, environment=None) -> dict:
    """What a fresh process keeping its programs in `directory` at `scale` and `offset`, its `kept_module`
    `module`, answers and keeps."""
    directory.mkdir(exist_ok=True)
    (directory / "kept_module.py").write_text(module)
    return kept_worker(directory, "keep", scale, offset, environment)


class Side(enum.Enum):
    """Two labels of no plain form a program's results may carry."""

    LEFT = "left"
    RIGHT = "right"


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class Labelled:
    """Results and their labels, the labels a node's static data (`Side`), as a tree of results states which
    leaf is which."""

    values: tuple
    labels: tuple

    def tree_flatten(self):
        return self.values, self.labels

    @classmethod
    def tree_unflatten(cls, labels, values):
        return cls(tuple(values), labels)


DIGESTED = """
import json
import jax.numpy as jnp
import checked_module
from dew.nn.kernels.options import owned_program, program_digest

print(json.dumps({"digest": program_digest(owned_program(checked_module.checked).lower(jnp.ones(3)))}))
"""
"""A process printing the digest of the checked program's lowering (`program_digest`)."""


@dataclasses.dataclass(frozen=True, eq=False)
class Factor:
    """A static argument whose field holds a NumPy scalar or a 0-d array of one value."""
    value: np.generic | np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Scales:
    """A static argument whose field holds dictionaries through NumPy's storage of pointers."""
    table: np.ndarray | np.void


def _doubled(x):
    """A module's function a program compiles (the identity witness's)."""
    return 2 * x


def _halved(x):
    """Another module's function (the identity witness's)."""
    return x / 2


def _identity(x, y):
    """A function a custom derivative wraps (the custom-derivative witness's)."""
    return x + y


def _forward(x, y):
    return _identity(x, y), None


def _backward(_, cotangent):
    return cotangent, cotangent


@pytest.mark.mesh(devices=2)
def test_a_program_kept_for_one_device_runs_on_no_other(tmp_path):
    """One program kept for each of two devices of a host is two executables, each run on its own device
    alone (`options.placed`): handed the file, a call on the second device runs there, where its
    fingerprint, which holds no device, took the first's executable onto the first device (row 13168)."""
    from dew.nn.kernels.options import owned_program
    from dew.training.ahead import keeping, kept

    first, second = jax.devices()[:2]
    values = jnp.arange(12, dtype=jnp.float32)
    with keeping() as programs:
        np.asarray(owned_program(lambda held: held * 3)(jax.device_put(values, first)))
    programs.save(tmp_path / "kept.programs")
    with kept(tmp_path / "kept.programs"):
        answer = owned_program(lambda held: held * 3)(jax.device_put(values, second))
    assert answer.devices() == {second}
    np.testing.assert_array_equal(np.asarray(answer), np.asarray(values) * 3)


def test_two_lowerings_of_one_text_over_other_constants_are_two_programs():
    """A program closing over an array lowers it as a constant JAX hoists to an argument
    (`options.constants`), its text the same over any array of that shape and dtype: two such lowerings are
    two programs to every match within a process (`program_key`: a begun compile's lowering, the executables
    held across trainers), else one's executable runs with the other's constants, and a lowering over the
    same array keys as it does. A file holds such a program by its constants' content (`program_digest`), as
    its serialized executable holds them: a copy of the array digests alike, another array apart (rows 15469
    and 15470: a JEPA step and a diffusion sample over hoisted constants compile ahead)."""
    from dew.nn.kernels.options import constants, program_digest, program_key

    first, second = jnp.arange(4096.0), jnp.arange(4096.0) + 1.0
    lowered = [jax.jit(lambda values, held=held: values + held).lower(jnp.ones(4096))
               for held in (first, second, jnp.array(first, copy=True))]
    assert [len(constants(each)) for each in lowered] == [1, 1, 1], "no constant hoisted: the premise fails"
    assert program_key(lowered[0]) != program_key(lowered[1])
    again = jax.jit(lambda values: values + first).lower(jnp.ones(4096))
    assert program_key(again) == program_key(lowered[0])
    digests = [program_digest(each) for each in lowered]
    assert digests[0] != digests[1] and digests[0] == digests[2]

