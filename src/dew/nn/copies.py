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

import dataclasses
import functools
import math
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import meta

from dew.mesh import kept_axes, mesh_axes
from dew.nn.derivative_kinds import KernelGlue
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
        return self.read_wide()

    def read_wide(self) -> jax.Array:
        """`master` read in `copy`'s dtype differentiated directly into `master.dtype` without a barrier."""
        return compute_read(self.master, self.copy, barrier=False)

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


def compute_read(master: jax.Array, copy: jax.Array, *, barrier: bool = True) -> jax.Array:
    """`master` read in `copy`'s dtype as `copy`, the cast `master.astype(copy.dtype)` a step stored ahead:
    its value the copy's bits, its derivative the cast's, the cotangent widened to the master's dtype where it
    is read (or directly without a narrow barrier when `barrier=False`). The copy is no operand to
    differentiate."""
    if copy.shape != master.shape:
        raise ValueError(f"a compute copy of shape {copy.shape} reads no master of shape {master.shape}")
    return (_compute_read if barrier else _wide_read)(master, copy)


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


def _all_gathered_many(specs: tuple[jax.sharding.PartitionSpec, ...],
                       operands: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    """Batch `_all_gathered` across multiple shards inside one `shard_map`."""
    from dew.nn.sharding import _all_gathered

    return tuple(_all_gathered(operand, spec) for operand, spec in zip(operands, specs, strict=True))


def _moved_narrow_many(specs: tuple[jax.sharding.PartitionSpec, ...],
                       dtypes: tuple[jnp.dtype, ...],
                       operands: tuple[jax.Array, ...],
                       copies: tuple[jax.Array | None, ...]) -> tuple[jax.Array, ...]:
    """Batch `_moved_narrow` across multiple shards inside one `shard_map` and one `bind` span."""
    from dew.nn.sharding import _all_gathered, _moved_narrow

    return tuple(
        _moved_narrow(functools.partial(_all_gathered, spec=spec), operand, dtype, copied=True, copy=copy)
        for spec, dtype, operand, copy in zip(specs, dtypes, operands, copies, strict=True))


_narrow_gather_many = bind(
    Statement("test_a_stored_expert_primal_holds_every_order", nondiff_argnums=(0, 1),
              meaning=lambda specs, dtypes, operands, copies: _all_gathered_many(specs, operands)),
    Realization(_moved_narrow_many, kind=KernelGlue()))


def _gather_entry(names: tuple[str, ...]) -> str | tuple[str, ...] | None:
    return None if not names else names[0] if len(names) == 1 else names


def _run_gathered_group(
    mapped: frozenset[str],
    entries: list[tuple[int, jax.Array, jax.Array | None, jax.sharding.PartitionSpec,
                        jax.sharding.PartitionSpec, jax.sharding.PartitionSpec, jnp.dtype | None]],
) -> tuple[jax.Array, ...]:
    """Run one `shard_map` (and at most one `_narrow_gather_many` span) over all leaves sharing `mapped`."""
    from dew.nn.sharding import _all_gathered

    flat_operands: list[jax.Array] = []
    flat_in_specs: list[jax.sharding.PartitionSpec] = []
    copy_present: list[bool] = []
    out_specs: list[jax.sharding.PartitionSpec] = []
    owns: list[jax.sharding.PartitionSpec] = []
    narrow_dtypes: list[jnp.dtype | None] = []
    for _, placed, copied, in_spec, out_spec, own, dtype in entries:
        flat_operands.append(placed)
        flat_in_specs.append(in_spec)
        if copied is not None:
            flat_operands.append(copied)
            flat_in_specs.append(in_spec)
            copy_present.append(True)
        else:
            copy_present.append(False)
        out_specs.append(out_spec)
        owns.append(own)
        narrow_dtypes.append(dtype if (dtype is not None and narrower(dtype, placed.dtype)) else None)

    def gathered(*args: jax.Array) -> tuple[jax.Array, ...]:
        it = iter(args)
        shards: list[jax.Array] = []
        copies_in: list[jax.Array | None] = []
        for present in copy_present:
            shards.append(next(it))
            copies_in.append(next(it) if present else None)
        out: list[jax.Array | None] = [None] * len(entries)
        narrow_indices = [i for i, dt in enumerate(narrow_dtypes) if dt is not None]
        if narrow_indices:
            n_specs = tuple(owns[i] for i in narrow_indices)
            n_dtypes = tuple(dt for i in narrow_indices if (dt := narrow_dtypes[i]) is not None)
            n_shards = tuple(shards[i] for i in narrow_indices)
            n_copies = tuple(copies_in[i] for i in narrow_indices)
            for pos, moved in zip(narrow_indices,
                                  _narrow_gather_many(n_specs, n_dtypes, n_shards, n_copies),
                                  strict=True):
                out[pos] = moved
        for pos, dt in enumerate(narrow_dtypes):
            if dt is None:
                out[pos] = _all_gathered(shards[pos], owns[pos])
        return tuple(leaf for leaf in out if leaf is not None)

    return jax.shard_map(gathered, in_specs=tuple(flat_in_specs), out_specs=tuple(out_specs),
                         axis_names=set(mapped), check_vma=False)(*flat_operands)


def gathered_over_many(
    requests: Sequence[tuple[jax.Array, jax.sharding.PartitionSpec, bool,
                             jax.typing.DTypeLike | None, jax.Array | None]],
    axes: str | Collection[str],
) -> tuple[jax.Array, ...]:
    """Batch `sharding.gathered_over` across `(x, spec, reduced, dtype, copy)` entries, running one
    `shard_map` (and one `_narrow_gather_many` span) per distinct mapped axis set instead of per leaf."""
    from dew.nn.sharding import handed_aligned_spec, spec_partitions, stacked_axes

    if not requests:
        return ()
    mesh = jax.sharding.get_abstract_mesh()
    explicit = set(mesh.explicit_axes)
    dropped = {axes} if isinstance(axes, str) else set(axes)
    stacked = stacked_axes(mesh, dropped & explicit)
    stacked_set = set(stacked)
    gathered_out: list[jax.Array | None] = [None] * len(requests)
    grouped: dict[frozenset[str], list[tuple[
        int, jax.Array, jax.Array | None, jax.sharding.PartitionSpec,
        jax.sharding.PartitionSpec, jax.sharding.PartitionSpec, jnp.dtype | None
    ]]] = {}
    for pos, (x, spec, reduced, dtype, copy) in enumerate(requests):
        aligned = handed_aligned_spec(spec, dropped & explicit)
        assert aligned is not None
        lying = kept_axes(aligned, explicit.__contains__)
        placed = jax.sharding.reshard(x, lying)
        kept = kept_axes(aligned, (explicit - dropped).__contains__)
        if not reduced or not stacked:
            gathered_out[pos] = jax.sharding.reshard(placed, kept)
            continue
        placed_parts = spec_partitions(jax.typeof(placed).sharding.spec, x.ndim)
        split = {dim: tuple(axis for axis in mesh_axes(entry) if axis in stacked_set)
                 for dim, entry in enumerate(placed_parts)
                 if set(mesh_axes(entry)) & stacked_set}
        own = jax.sharding.PartitionSpec(*(split.get(dim) for dim in range(x.ndim)))
        shared_retained = {axis for dim in split for axis in mesh_axes(placed_parts[dim])
                           if axis not in stacked_set}
        mapped = frozenset(stacked_set | shared_retained)
        in_spec = jax.sharding.PartitionSpec(*(
            _gather_entry(tuple(axis for axis in mesh_axes(entry) if axis in mapped))
            for entry in placed_parts))
        out_spec = jax.sharding.PartitionSpec(*(
            _gather_entry(tuple(axis for axis in mesh_axes(entry) if axis in shared_retained))
            for entry in placed_parts), reduced=frozenset(stacked))
        copied = None if copy is None else jax.sharding.reshard(copy, lying)
        dt = None if dtype is None else jnp.dtype(dtype)
        grouped.setdefault(mapped, []).append((pos, placed, copied, in_spec, out_spec, own, dt))
    for mapped, entries in grouped.items():
        for entry, value in zip(entries, _run_gathered_group(mapped, entries), strict=True):
            gathered_out[entry[0]] = value
    return tuple(leaf for leaf in gathered_out if leaf is not None)


def handed_over_many(
    requests: Sequence[tuple[jax.Array, jax.sharding.PartitionSpec | None]],
    axes: Collection[str],
) -> tuple[jax.Array, ...]:
    """Batch `sharding.handed_over` across `(copy, spec)` pairs in one `shard_map` over
    `stacked_axes(mesh, axes)`."""
    from dew.nn.sharding import explicit_placement, spec_partitions, stacked_axes

    if not requests:
        return ()
    mesh = jax.sharding.get_abstract_mesh()
    stacked = stacked_axes(mesh, axes)
    stacked_set = set(stacked)
    count = math.prod(mesh.shape[name] for name in stacked)
    explicit = set(mesh.explicit_axes)
    resharded: list[jax.Array] = []
    out_specs: list[jax.sharding.PartitionSpec] = []
    for copy, spec in requests:
        if copy.ndim < 3 or copy.shape[0] != count:
            raise ValueError(f"a handed copy of a matrix is stacked over the {count} devices of {stacked} "
                             f"({count}, *leaf), got {copy.shape}")
        if spec is not None:
            retained = spec_partitions(
                kept_axes(spec, lambda axis: axis in explicit and axis not in stacked_set),
                copy.ndim - 1)
        else:
            placed = explicit_placement(jax.typeof(copy))
            retained = (() if placed is None else spec_partitions(
                kept_axes(placed.spec, lambda axis: axis not in stacked_set), copy.ndim)[1:])
        copy_spec = jax.sharding.PartitionSpec(stacked, *retained)
        resharded.append(jax.sharding.reshard(copy, copy_spec))
        out_specs.append(jax.sharding.PartitionSpec(*(None,) * (copy.ndim - 1), reduced=frozenset(stacked)))
    in_specs = (jax.sharding.PartitionSpec(stacked),) * len(requests)
    own = jax.shard_map(lambda *held: tuple(each[0] for each in held),
                        in_specs=in_specs, out_specs=tuple(out_specs),
                        axis_names=stacked_set, check_vma=False)
    return own(*resharded)
