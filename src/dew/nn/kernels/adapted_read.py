"""Dew: an adapted anchored read's shift in one product (row 17674). An anchored read with low-rank adapters
(`attention_residuals.anchored_departure`) moves the stream by its sources' departure and the adapters' term,

    state + Σ_s (share_s·c_s - ω_s)·v_s + (low·at) @ B,

`c_s = ω_s + at @ bias_s` (one where it holds no bias) and `low` the adapters' first product of the stream
the starts weigh. Formed apart, the departure and the second product each write an fp32 `[tokens, width]`
array the shift reads back; here the second product's epilogue forms the whole shift and rounds it once, its
sources, shares, state and `c` its side operands, so neither is written. The read's time rows `at` weigh
each batch row's tokens alike (`TimeReads`), so `c` is a table of a row a batch row, read as the product's
groups' (`('groups', 'columns')`), each batch row's tokens one group, whatever their count. The product's
launch is the template's where its selector takes the hooked call (its register and shared-memory models
hold the sides), else XLA's of the same arithmetic."""

import functools

import jax
import jax.numpy as jnp

from . import gemm
from .templates.gemm.hooks import ColumnLocal
from .templates.hooks import Hook, Side


def shifted(sources: tuple, shares: jax.Array, low: jax.Array, matrix: jax.Array, *, starts: tuple,
            coefficients: jax.Array | None, state: jax.Array | None) -> jax.Array:
    """The adapted read's shift over `tokens` rows: `low` `[tokens, r·k]` (the adapters' first product times
    its time rows, in the compute dtype) times `matrix` `[r·k, width]` (the second projection), its epilogue
    adding `Σ_s (share_s·c_s - ω_s)·v_s` (`sources` each `[tokens, width]`, `shares` `[tokens, n]` fp32,
    `starts` the `n` floats `ω`, `coefficients` `[groups, n, width]` fp32 `c`, each group a batch row's
    tokens, equal in count; None, a read of no bias, every `c` one) and `state` `[tokens, width]`, rounded
    once to its dtype; without a state the departure in fp32."""
    tokens, width = sources[0].shape
    groups = 1 if coefficients is None else coefficients.shape[0]
    sizes = jnp.full((groups,), tokens // groups, jnp.int32)
    matrices = jnp.broadcast_to(matrix.astype(low.dtype), (groups, *matrix.shape))
    count = len(sources)
    sides = (*(() if state is None else (Side(state, ("rows", "columns")),)),
             *(Side(source, ("rows", "columns")) for source in sources),
             *(Side(shares[:, at], ("rows",)) for at in range(count)),
             *(() if coefficients is None else
               (Side(coefficients[:, at], ("groups", "columns")) for at in range(count))))
    # Each entry of the shift its sides' same entry's, its row's shares and its column's `c` (column- and
    # row-local): read out a chunk of columns at a time, as narrow as its sides' live tiles ask
    # (`hooks.read_out`), so a long loop's sources stay within a consumer's registers.
    shift = functools.partial(_shift, starts=tuple(float(start) for start in starts),
                              stated=state is not None, scaled=coefficients is not None)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), sides)
    out = jnp.float32 if state is None else state.dtype
    return gemm.gemm(low, matrices, sizes, epilogue=epilogue, out_dtype=out)


def _shift(acc: jax.Array, *sides: jax.Array, starts: tuple, stated: bool, scaled: bool) -> jax.Array:
    """`shifted`'s epilogue on a tile: the sources' departure in their order (`anchored_departure`'s
    `_formed_departure` sums it so), then the product's fp32 sums, then the state, its one rounding the
    launch's."""
    count = len(starts)
    state, sides = (sides[0], sides[1:]) if stated else (None, sides)
    sources, shares, coefficients = sides[:count], sides[count:2 * count], sides[2 * count:]
    departed = jnp.zeros(acc.shape, jnp.float32)
    for at, (source, share, start) in enumerate(zip(sources, shares, starts, strict=True)):
        weight = share[:, None] * coefficients[at] if scaled else share[:, None]
        departed = departed + (weight - start) * source.astype(jnp.float32)
    departed = departed + acc
    return departed if state is None else state.astype(jnp.float32) + departed
