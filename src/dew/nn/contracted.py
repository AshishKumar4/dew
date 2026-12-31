"""A contraction under an Explicit mesh (`dew.mesh`): its sums kept partial over some of the axes splitting
its contracted dimension and taken over the others (`partial_contraction`), and its cotangents placed as
their primals' are (`as_cotangent_placement`). The XLA products (`dew.nn.kernels.xla_products`) and the
GEMM's pullbacks (`dew.nn.kernels.gemm`) read them."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.core import ShapedArray

from dew.mesh import explicit_placement, kept_axes, mesh_axes, spec_axes, spec_partitions, summed_over
from dew.nn.sharding import mapped_part, placed_like


def requested_partial(placed: jax.sharding.NamedSharding | None, unreduced: frozenset[str]
                      ) -> tuple[jax.sharding.NamedSharding | None, frozenset[str]]:
    """A product's output placement with no axis left unreduced, and the contracted axes its call asks to keep
    partial (`partial_contraction`'s `requested`): those it names (`unreduced`) and those its placement holds
    unreduced. The XLA products' one unreduced rule (`dew.nn.kernels.xla_products`'s dense dot and grouped
    rows' contraction, row 20753)."""
    if placed is None or not placed.spec.unreduced:
        return placed, frozenset(unreduced)
    whole = jax.sharding.NamedSharding(placed.mesh, summed_over(placed.spec, frozenset()))
    return whole, frozenset(unreduced) | frozenset(placed.spec.unreduced)


def kept_partial(requested: frozenset[str], summed: tuple[str, ...],
                 out: jax.sharding.NamedSharding) -> frozenset[str]:
    """The contracted axes a product keeps partial (unreduced): those of `summed` the call asks for
    (`requested`) that its output `out` (unreduced-free) leaves unsplit."""
    return frozenset((requested & set(summed)) - spec_axes(out.spec))


def _placed_operand(operand: jax.Array | tuple[jax.Array, ...], summed: tuple[str, ...]
                    ) -> jax.sharding.PartitionSpec | tuple[jax.sharding.PartitionSpec, ...] | None:
    """Explicit `shard_map` input spec for one contracted operand or a tuple of joined operands."""
    if isinstance(operand, tuple):
        if not operand:
            return None
        specs = [explicit_placement(jax.typeof(part)) for part in operand]
        if any(placed is None for placed in specs):
            return None
        return tuple(mapped_part(placed.spec, summed) for placed in specs if placed is not None)
    placed = explicit_placement(jax.typeof(operand))
    return None if placed is None else mapped_part(placed.spec, summed)


def partial_contraction(local: Callable[..., jax.Array],
                        operands: Sequence[jax.Array | tuple[jax.Array, ...] | None], *,
                        summed: tuple[str, ...], out: jax.sharding.NamedSharding,
                        requested: frozenset[str], always: bool = False,
                        native_unreduced: bool = False,
                        reduced_dtype: jnp.dtype | None = None) -> jax.Array | None:
    """`local`, each shard's contraction of `operands` (Explicit, `summed` splitting their contracted
    dimension alike: `dew.mesh.align_contracted_pair`; the first two entries may each be a single array or a
    tuple of arrays contracted together along `summed`, and any trailing non-None entry is replicated over
    `summed`, `replicated_over`), under `shard_map` over `summed`: summed (`psum`) over those axes the call
    does not keep partial (and cast to `reduced_dtype` when given), the `requested` ones its output `out`
    (unreduced-free) leaves unsplit, the result at `out` and unreduced over the kept (`kept_partial`). None
    where the caller's own product carries its output to JAX: no axis kept, or every summed one kept by a
    product with an unreduced rule of its own (`native_unreduced`: `dot_general`'s, which `ragged_dot_general`
    lacks), unless the call asks for the map regardless (`always`: a forced XLA product's psum held outside
    its composite, or a joined backward contraction)."""
    kept = kept_partial(requested, summed, out)
    reduced_over = tuple(axis for axis in summed if axis not in kept)
    if not summed or not (always or (kept and (reduced_over or not native_unreduced))):
        return None
    first, second = operands[0], operands[1]
    if first is None or second is None:
        return None
    first_spec = _placed_operand(first, summed)
    second_spec = _placed_operand(second, summed)
    if first_spec is None or second_spec is None:
        return None
    rest = [(None, None) if operand is None else replicated_over(operand, summed)
            for operand in operands[2:] if not isinstance(operand, tuple)]
    if len(rest) != len(operands) - 2:
        return None
    out = jax.sharding.NamedSharding(out.mesh, out.spec.update(unreduced=kept)) if kept else out

    def partitioned(*parts) -> jax.Array:
        product = local(*parts)
        if not reduced_over:
            return product
        reduced = jax.lax.psum(product, reduced_over)
        return reduced if reduced_dtype is None else reduced.astype(reduced_dtype)

    return jax.shard_map(
        partitioned, mesh=out.mesh,
        in_specs=(first_spec, second_spec, *(spec for _, spec in rest)),
        out_specs=mapped_part(out.spec, summed), axis_names=frozenset(summed), check_vma=False,
    )(first, second, *(operand for operand, _ in rest))


def replicated_over(array: jax.Array, axes: tuple[str, ...]) -> tuple[jax.Array, jax.sharding.PartitionSpec]:
    """`array` replicated across Explicit `axes` and its spec as a map over them takes it (`mapped_part`):
    an operand a `shard_map` over `axes` reads whole on each shard (a grouped product's group sizes)."""
    placed = explicit_placement(jax.typeof(array))
    if placed is None:
        return array, jax.sharding.PartitionSpec()
    dropped = set(axes)
    spec = kept_axes(placed.spec, lambda axis: axis not in dropped)
    if spec != placed.spec:
        array = jax.sharding.reshard(array, jax.sharding.NamedSharding(placed.mesh, spec))
    return array, mapped_part(spec, axes)


def without_reduced(array: jax.Array) -> jax.Array:
    """`array` with its Explicit `reduced` sums cleared, for a product that defines no rule for them
    (`ragged_dot_general`)."""
    placed = explicit_placement(jax.typeof(array))
    if placed is None or not placed.spec.reduced:
        return array
    return jax.sharding.reshard(
        array, jax.sharding.NamedSharding(placed.mesh, placed.spec.update(reduced=frozenset())))


def cotangent_aval(primal_or_aval):
    """Explicit cotangent aval for `primal_or_aval` (an array, tracer, `ShapeDtypeStruct`, or aval)."""
    if isinstance(primal_or_aval, jax.ShapeDtypeStruct):
        return ShapedArray(
            primal_or_aval.shape, primal_or_aval.dtype, sharding=primal_or_aval.sharding).to_ct_aval()
    if isinstance(primal_or_aval, ShapedArray):
        return primal_or_aval
    return jax.typeof(primal_or_aval).to_ct_aval()


def as_cotangent_placement(gradient: jax.Array, primal_or_aval) -> jax.Array:
    """Restore `gradient` to `primal_or_aval`'s Explicit cotangent placement (`to_ct_aval()`), delegating
    replicated/sharded-to-unreduced lowering directly to `jax.sharding.reshard` (`placed_like`)."""
    return placed_like(gradient, cotangent_aval(primal_or_aval))


def align_cotangent_pair(first: jax.Array, second: jax.Array, target) -> tuple[jax.Array, jax.Array]:
    """Align two Explicit cotangent contributions to `target`'s cotangent placement when their full
    Explicit sharding specs (partitions or `unreduced`) disagree."""
    p0 = explicit_placement(jax.typeof(first))
    p1 = explicit_placement(jax.typeof(second))
    if p0 == p1:
        return first, second
    return as_cotangent_placement(first, target), as_cotangent_placement(second, target)


def compatible_added(prior: jax.Array, d: jax.Array, matrix: jax.Array, *,
                     transpose_rhs: bool, unreduced: frozenset[str]) -> bool:
    """Whether `prior` can fuse into `d @ matrix`'s `_added` epilogue without losing a requested
    partial contraction or clashing on Explicit free-axis partitions."""
    pp = explicit_placement(jax.typeof(prior))
    dp = explicit_placement(jax.typeof(d))
    mp = explicit_placement(jax.typeof(matrix))
    if pp is None and dp is None and mp is None:
        return True
    if pp is not None and pp.spec.unreduced:
        return False
    if dp is None or mp is None:
        return pp is None
    d_parts = spec_partitions(dp.spec, d.ndim)
    m_parts = spec_partitions(mp.spec, matrix.ndim)
    m_contract = -1 if transpose_rhs else -2
    m_free = -2 if transpose_rhs else -1
    if unreduced and (unreduced & set(mesh_axes(d_parts[-1])) & set(mesh_axes(m_parts[m_contract]))):
        return False
    if set(mesh_axes(d_parts[-2])) & set(mesh_axes(m_parts[m_free])):
        return False
    if pp is None:
        return True
    p_parts = spec_partitions(pp.spec, prior.ndim)
    return p_parts[-2] == d_parts[-2] and p_parts[-1] == m_parts[m_free]


def select_placed(mask: jax.Array, on_true: jax.Array, on_false: jax.Array | None = None) -> jax.Array:
    """`jnp.where(mask, on_true, on_false)` preserving Explicit `reduced`/`unreduced` metadata
    (bypassing `jnp.where`'s `broadcast_shardings`, which rejects `reduced`/`unreduced` specs)."""
    placed = explicit_placement(jax.typeof(on_true))
    if placed is None or (not placed.spec.unreduced and not placed.spec.reduced):
        return jnp.where(mask, on_true, jnp.zeros((), on_true.dtype) if on_false is None else on_false)
    cond = jax.sharding.reshard(
        jnp.broadcast_to(mask, on_true.shape),
        jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(*placed.spec.partitions)),
    )
    if on_false is None:
        other = placed_like(jnp.zeros_like(on_true), jax.typeof(on_true))
    elif on_false.shape != on_true.shape:
        other = jax.lax.broadcast_in_dim(
            on_false, on_true.shape, tuple(range(on_true.ndim)), out_sharding=jax.typeof(on_true).sharding)
    else:
        other = on_false
    return jax.lax.select(cond, on_true, other)
