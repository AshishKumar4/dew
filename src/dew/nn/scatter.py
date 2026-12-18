"""Indexing along a sequence: a row's entries at its own positions (`gather_positions`), and the index a
scatter with `mode='drop'` gives the entries it must not write (`DROPPED`).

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
]

DROPPED = 2**30


def gather_positions(values: jax.Array, positions: jax.Array, *, fill: int | float | None = None,
                     mode: str | None = None) -> jax.Array:
    """`values` `[B, L, ...]` at each row's own `positions` `[B, K]`: `[B, K, ...]`, the entry at
    `values[b, positions[b, k]]` (a token's state at its cue, the tokens a router keeps, a sequence in
    another order), `fill` where a position lies past the row (`take_along_axis`'s `mode='fill'`), or as
    `mode` reads one. The one gather along a row: where an Explicit axis splits the row (`values`' or
    `positions`'), both are read whole along it on each device, split by rows as they lie (`whole_along`),
    and a gather of the row's own length (a row in another order and back) is laid as `values` lie (row
    17787: a row's real tokens gathered to its front, `dew.layout.valid_order`, sorted and gathered a split
    row)."""
    from dew.nn.sharding import explicit_spec, whole_along

    placed = explicit_spec(values)
    whole = whole_along(values, 1)
    index = whole_along(positions, 1)
    kind = {} if fill is None else {"mode": "fill", "fill_value": fill}
    taken = jnp.take_along_axis(whole, index.reshape(*index.shape, *(1,) * (values.ndim - 2)), axis=1,
                                **({"mode": mode} if mode is not None else kind))
    if placed is None or placed.spec[1] is None or positions.shape[1] != values.shape[1]:
        return taken
    return jax.sharding.reshard(taken, placed)
