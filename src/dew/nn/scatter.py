"""Indexing along a sequence: a row's entries at its own positions (`gather_positions`), laid back where its
tokens lie (`token_placed`), and the index a scatter with `mode='drop'` gives the entries it must not write
(`DROPPED`).

JAX drops an index at or past its axis, on every backend: XLA's deterministic GPU scatter
(`--xla_gpu_deterministic_ops`, the CUDA test lane's) too since openxla/xla#49498 (in the XLA jaxlib
0.12.0.1 builds from; ledger 951). An index of `DROPPED` lies past any axis a scatter indexes, a position
never written whatever the axis's size.
"""

import math

import jax
import jax.numpy as jnp

__all__ = [
    "DROPPED",
    "gather_positions",
    "slice_sequence",
    "sum_sequence",
    "token_placed",
]

DROPPED = 2**30


def slice_sequence(values: jax.Array, start: int | None = None, stop: int | None = None) -> jax.Array:
    """Slice `values[:, start:stop]` along axis 1 while handling Explicit sequence splits: gathers axis 1
    when slicing shifts across shard boundaries (`start % shards != 0`) or yields a width indivisible by
    axis 1's shard count, restoring the Explicit sequence split whenever the result width divides it
    (row 18806)."""
    from dew.mesh import mesh_axes
    from dew.nn.sharding import explicit_placement, spec_partitions, whole_along

    placed = explicit_placement(jax.typeof(values))
    if placed is None or values.ndim < 2:
        return values[:, start:stop]
    axis_part = spec_partitions(placed.spec, values.ndim)[1]
    seq_axes = tuple(a for a in mesh_axes(axis_part) if a in placed.mesh.explicit_axes)
    if not seq_axes:
        return values[:, start:stop]
    lo, hi, _ = slice(start, stop).indices(values.shape[1])
    if lo == 0 and hi == values.shape[1]:
        return values
    width = max(0, hi - lo)
    shards = math.prod(placed.mesh.shape[a] for a in seq_axes)
    sliced = whole_along(values, 1)[:, lo:hi]
    return jax.sharding.reshard(sliced, placed) if width % shards == 0 else sliced


def sum_sequence(fn, *operands: jax.Array):
    """Run `fn(*operands)` (an additive reduction along axis 1 of token-aligned `[B, S, ...]` arrays)
    locally on each Explicit sequence shard and `psum` across the aligned sequence axes, co-placing every
    operand on `(dim 0, dim 1)` via `coplace_leading` without assigning any mesh axis twice (row 18806)."""
    from dew.mesh import mesh_axes
    from dew.nn.sharding import coplace_leading, explicit_placement, pack_axes, spec_partitions

    placed = next((laid for value in operands if value.ndim >= 2
                   and (laid := explicit_placement(jax.typeof(value))) is not None), None)
    if placed is None:
        return fn(*operands)
    explicit = set(placed.mesh.explicit_axes)
    lead, *rest = operands
    aligned = [lead]
    for value in rest:
        lead, value = coplace_leading(lead, value, explicit, lead=2)
        aligned.append(value)
    aligned = [lead, *(coplace_leading(lead, value, explicit, lead=2)[1] for value in aligned[1:])]
    lead_placed = explicit_placement(jax.typeof(lead))
    if lead_placed is None:
        return fn(*aligned)
    seq_axes = tuple(a for a in mesh_axes(spec_partitions(lead_placed.spec, lead.ndim)[1]) if a in explicit)
    if not seq_axes:
        return fn(*aligned)
    axis_part = pack_axes(seq_axes)
    in_specs = tuple(jax.sharding.PartitionSpec(None, axis_part, *(None,) * (v.ndim - 2)) for v in aligned)
    return jax.shard_map(
        lambda *local: jax.tree.map(lambda y: jax.lax.psum(y, seq_axes), fn(*local)),
        mesh=lead_placed.mesh, axis_names=frozenset(seq_axes),
        in_specs=in_specs, out_specs=jax.sharding.PartitionSpec(), check_vma=False,
    )(*aligned)


def gather_positions(values: jax.Array, positions: jax.Array, *, fill: int | float | None = None,
                     mode: str | None = None, like: jax.Array | None = None) -> jax.Array:
    """`values` `[B, L, ...]` at each row's own `positions` `[B, K]`: `[B, K, ...]`, the entry at
    `values[b, positions[b, k]]` (a token's state at its cue, the tokens a router keeps, a sequence in
    another order), `fill` where a position lies past the row (`take_along_axis`'s `mode='fill'`), or as
    `mode` reads one. The one gather along a row: where an Explicit axis splits the row (`values`' or
    `positions`'), both are read whole along it on each device, split by rows as they lie (`whole_along`),
    and a gather back onto a row's slots (`like`'s, its tokens' `[B, K, ...]`, `values`' where None) is laid
    along its rows and slots as they lie (`token_placed`; row 17787: a row's real tokens gathered to its
    front, `dew.layout.valid_order`, sorted and gathered a split row, and gathered back from a whole one left
    the activation unsplit)."""
    from dew.nn.sharding import whole_along

    slots = values if like is None else like
    whole = whole_along(values, 1)
    index = whole_along(positions, 1)
    taken = jnp.take_along_axis(whole, index.reshape(*index.shape, *(1,) * (values.ndim - 2)), axis=1,
                                mode="fill" if fill is not None else mode, fill_value=fill)
    return token_placed(taken, slots) if positions.shape[1] == slots.shape[1] else taken


def token_placed(values: jax.Array, like: jax.Array) -> jax.Array:
    """`values` `[B, S, ...]` laid along its rows and tokens as `like` `[B, S, ...]` lies on an Explicit
    mesh (including restoring a replicated `P(None, None)` layout when `values` carries an Explicit axis),
    its further dimensions as they lie: a token-aligned result a computation along whole rows made, back
    where the row's tokens came from (rows 17787, 18806)."""
    from dew.nn.sharding import explicit_placement, spec_partitions, with_partitions

    laid = explicit_placement(jax.typeof(like))
    if laid is None:
        return values
    own = explicit_placement(jax.typeof(values))
    rest = (None,) * (values.ndim - 2) if own is None else spec_partitions(own.spec, values.ndim)[2:]
    partitions = (*spec_partitions(laid.spec, 2)[:2], *rest)
    spec = jax.sharding.PartitionSpec(*partitions) if own is None else with_partitions(own.spec, partitions)
    if own is not None and own.spec == spec:
        return values
    if own is None and not any(partitions):
        return values
    return jax.sharding.reshard(values, jax.sharding.NamedSharding(laid.mesh, spec))
