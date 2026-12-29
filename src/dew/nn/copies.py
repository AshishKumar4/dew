"""A step's compute copies of its parameters, read where a layer narrows them (row 16708).

A layer computing narrower than its fp32 masters casts each matrix to the compute dtype where it reads it. A
step that holds a copy of the matrix in that dtype (`COPIES`, a collection beside `params` at the same paths,
each copy the master's shape) reads the copy there in place of the cast, through `compute_read`: the copy's
bits, the cast's derivative. The step differentiates over the masters: each read's cotangent crosses devices
in the compute dtype and is widened to the master's at its read, so every sum over reads, passes and
microbatches is the master's; but a copy one read reads once, which a step differentiates in its own dtype in
the master's place (`dew.training.narrow.at_copies`), the master's read then reading it as it is. A read
without a copy is the cast, under `NARROW_READ`'s scope, which a trainer's plan reads its copies' places off.

Where it reads: each of a layer's own reads of its matrix (`read_narrow`: `dew.nn.dense`'s promotion, an
expert layer before its dispatch, the vocabulary head's product), a scanned layer's among them, its copy
scanned beside its parameters: each read widens its own cotangent, so a layer reading a matrix twice (AltUp's
router) sums the two in the master's dtype, where a stack read once at its scan summed them in the copy's.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import meta

from dew import _cache
from dew.nn.derivatives import Realization, Statement, bind, held_together
from dew.nn.programs import narrower
from dew.nn.protocols import COPIES, NARROW_READ

if TYPE_CHECKING:
    from dew.nn.kernels.formats import CodedRows


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WideCopy:
    """A narrow compute copy paired with its wider master for wide kernel-gradient accumulation:
    forward and input-gradient products read `copy` directly (zero recast, never reading `master`'s
    primal values), while the kernel gradient differentiates over `master` in `master.dtype` so
    `rime.grouped_tgmm` emits `f32` directly without a narrowing round-trip or barrier."""

    master: jax.Array
    copy: jax.Array

    @property
    def shape(self) -> tuple[int, ...]:
        return self.copy.shape

    @property
    def ndim(self) -> int:
        return self.copy.ndim

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(self.copy.dtype)

    def __jax_array__(self) -> jax.Array:
        return compute_read(self.master, self.copy)

    def read_wide(self) -> jax.Array:
        """`master` read in `copy`'s dtype differentiated directly into `master.dtype` without a barrier."""
        return _wide_read(self.master, self.copy)

    def __getitem__(self, key) -> jax.Array:
        return self.__jax_array__()[key]

    def astype(self, dtype) -> jax.Array:
        return self.__jax_array__().astype(dtype)

    def __add__(self, other) -> jax.Array:
        return self.__jax_array__() + other

    def __radd__(self, other) -> jax.Array:
        return other + self.__jax_array__()

    def __sub__(self, other) -> jax.Array:
        return self.__jax_array__() - other

    def __rsub__(self, other) -> jax.Array:
        return other - self.__jax_array__()

    def __mul__(self, other) -> jax.Array:
        return self.__jax_array__() * other

    def __rmul__(self, other) -> jax.Array:
        return other * self.__jax_array__()

    def __truediv__(self, other) -> jax.Array:
        return self.__jax_array__() / other

    def __rtruediv__(self, other) -> jax.Array:
        return other / self.__jax_array__()

    def __matmul__(self, other) -> jax.Array:
        return self.__jax_array__() @ other

    def __rmatmul__(self, other) -> jax.Array:
        return other @ self.__jax_array__()

    def __neg__(self) -> jax.Array:
        return -self.__jax_array__()

    def __pos__(self) -> jax.Array:
        return +self.__jax_array__()


_WIDE_READS: contextvars.ContextVar[dict[int, tuple[jax.Array, WideCopy]] | None] = _cache.outside_launch(
    contextvars.ContextVar("wide_reads", default=None))


@contextlib.contextmanager
def wide_reads() -> Iterator[None]:
    """Within this block, `wide_read(master, copy)` returns a real `jax.Array` (narrow `copy` bits,
    unbarriered `master`-dtype derivative) and records its `WideCopy` so `gemm.gemm` and
    `expert_shares.on_shares` unpack it directly without exposing a non-array wrapper to callers."""
    token = _WIDE_READS.set({})
    try:
        yield
    finally:
        _WIDE_READS.reset(token)


def wide_read(master: jax.Array, copy: jax.Array) -> jax.Array:
    """`master` read in `copy`'s dtype as a real `jax.Array` without a narrow barrier, recorded in
    the active `wide_reads()` scope so `gemm.gemm` differentiates directly into `master.dtype`."""
    if copy.shape != master.shape:
        raise ValueError(f"a compute copy of shape {copy.shape} reads no master of shape {master.shape}")
    value = _wide_read(master, copy)
    if (table := _WIDE_READS.get()) is not None:
        table[id(value)] = (value, WideCopy(master, copy))
    return value


def wide_copy_of(matrix) -> WideCopy | None:
    """The `WideCopy` backing `matrix`, whether passed explicitly or recorded by `wide_read`."""
    if isinstance(matrix, WideCopy):
        return matrix
    if ((table := _WIDE_READS.get()) is not None and (entry := table.get(id(matrix))) is not None
            and entry[0] is matrix):
        return entry[1]
    return None


def compute_read(master: jax.Array, copy: jax.Array) -> jax.Array:
    """`master` read in `copy`'s dtype as `copy`, the cast `master.astype(copy.dtype)` a step stored ahead:
    its value the copy's bits, its derivative the cast's, the cotangent widened to the master's dtype where it
    is read. The copy is no operand to differentiate."""
    if copy.shape != master.shape:
        raise ValueError(f"a compute copy of shape {copy.shape} reads no master of shape {master.shape}")
    return _compute_read(master, copy)


def _cast(master: jax.Array, copy: jax.Array) -> jax.Array:
    """`compute_read`'s meaning: the master cast to the copy's dtype, held there (`held_together`), so the
    read's cotangent is held in the copy's dtype as its read forms it before it widens: the widening is
    exact, and whatever reads the gradient past it (the update, a sum over reads) reads it widening it."""
    return held_together(master.astype(copy.dtype))[0]


def _wide_cast(master: jax.Array, copy: jax.Array) -> jax.Array:
    """`wide_read`'s meaning: `master` cast to `copy`'s dtype without a narrow barrier."""
    return master.astype(copy.dtype)


def _copied(master: jax.Array, copy: jax.Array) -> jax.Array:
    """`compute_read`'s value: the copy, the cast's bits."""
    del master
    return copy


# Differentiated as its meaning, the cast, whose tangent reads no value of the master: a step keeps no
# master for its reverse, and a master no forward reads (a looped region's gathered one) is never formed.
_compute_read = bind(Statement("test_a_compute_read_holds_every_order", meaning=_cast), Realization(_copied))
_wide_read = bind(Statement("test_a_compute_read_holds_every_order", meaning=_wide_cast),
                  Realization(_copied))


def read_narrow(module: nn.Module, name: str, value: jax.Array, dtype) -> jax.Array:
    """`module`'s parameter `name`, read as `value`, in `dtype` where that is narrower: through the step's
    copy of it (`compute_read`) where `value` is the parameter itself, as `module`'s scope holds it, and the
    scope holds a copy of it in `dtype` (`COPIES`), else cast under `NARROW_READ`'s scope; `value` itself
    where `dtype` is not narrower. A copy is the cast of the parameter as stored: a value moved or wrapped
    before its read (a slice, a transpose, an adapter's) is not what it copies, and is cast outside the
    scope, so no plan holds a copy no read takes."""
    if not (isinstance(value, jax.Array) and narrower(jnp.dtype(dtype), value.dtype)):
        return value
    if not stored(module, name, value):
        # Moved or wrapped: no copy is its, and no plan gives it one.
        return value.astype(dtype)
    if (copy := copied(module, name, value, dtype)) is not None:
        return compute_read(value, copy)
    with jax.named_scope(NARROW_READ):
        return value.astype(dtype)


def copied(module: nn.Module, name: str, value: jax.Array | CodedRows, dtype) -> jax.Array | None:
    """The step's copy of `module`'s parameter `name` in `dtype` where `value` is that parameter as stored
    and the scope holds one of its shape (`COPIES`), else None: what a reader that narrows it only on some
    of its routes takes there (`dew.nn.protocols.OutputTable.product_matrix`), through `compute_read`."""
    if not (stored(module, name, value) and module.has_variable(COPIES, name)):
        return None
    copy = meta.unbox(module.get_variable(COPIES, name))
    return copy if copy.dtype == jnp.dtype(dtype) and copy.shape == value.shape else None


def stored(module: nn.Module, name: str, value) -> bool:
    """Whether `value` is `module`'s parameter `name` itself, as its scope holds it: what a copy of it is
    the cast of, and a plan gives a copy where its reads narrow it (`NARROW_READ`)."""
    return module.has_variable('params', name) and meta.unbox(module.get_variable('params', name)) is value
