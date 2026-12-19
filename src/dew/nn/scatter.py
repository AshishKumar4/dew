"""Indexing along a sequence: a row's entries at its own positions (`gather_positions`), laid back where its
tokens lie (`token_placed`), and the index a scatter with `mode='drop'` gives the entries it must not write
(`DROPPED`).

JAX drops an index at or past its axis, on every backend: XLA's deterministic GPU scatter
(`--xla_gpu_deterministic_ops`, the CUDA test lane's) too since openxla/xla#49498 (in the XLA jaxlib
0.12.0.1 builds from; ledger 951). An index of `DROPPED` lies past any axis a scatter indexes, a position
never written whatever the axis's size.
"""

import jax
import jax.numpy as jnp

__all__ = [
    "DROPPED",
    "gather_positions",
    "token_placed",
]

DROPPED = 2**30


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
    """`values` `[B, S, ...]` laid along its rows and tokens as `like` `[B, S, ...]` lies where an Explicit
    axis splits them, its further dimensions as they lie: a token-aligned result a computation along whole
    rows made, back where the row's tokens came from (row 17787)."""
    from dew.mesh import explicit_placement
    from dew.nn.sharding import explicit_spec, spec_partitions

    laid = explicit_spec(like)
    if laid is None:
        return values
    own = explicit_spec(values)
    raw_own = explicit_placement(jax.typeof(values))
    rest = (None,) * (values.ndim - 2) if own is None else spec_partitions(own.spec, values.ndim)[2:]
    partitions = (*spec_partitions(laid.spec, 2)[:2], *rest)
    spec = (jax.sharding.PartitionSpec(*partitions) if raw_own is None
            else raw_own.spec.update(partitions=partitions))
    if raw_own is not None and raw_own.spec == spec:
        return values
    return jax.sharding.reshard(values, jax.sharding.NamedSharding(laid.mesh, spec))
