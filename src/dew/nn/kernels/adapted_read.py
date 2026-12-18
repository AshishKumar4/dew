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


def shifted(sources: tuple, shares: jax.Array, low: jax.Array, matrix: jax.Array, *, starts: jax.Array,
            coefficients: jax.Array | None, state: jax.Array | None) -> jax.Array:
    """The adapted read's shift over `tokens` rows: `low` `[tokens, r·k]` (the adapters' first product times
    its time rows, in the compute dtype) times `matrix` `[r·k, width]` (the second projection), its epilogue
    adding `Σ_s (share_s·c_s - ω_s)·v_s` (`sources` each `[tokens, width]`, `shares` `[tokens, n]` in the
    read's wide dtype, at least fp32, `starts` its `n` weights `ω` `[n]`, a scan's traced layer row among
    them, `coefficients` `[groups, n, width]` `c`, each group a batch row's tokens, equal in count; None, a
    read of no bias, every `c` one) and `state` `[tokens, width]`, summed in the wide dtype and rounded once
    to the state's; without a state the departure in the wide dtype."""
    tokens = sources[0].shape[0]
    wide = shares.dtype
    groups = 1 if coefficients is None else coefficients.shape[0]
    sizes = jnp.full((groups,), tokens // groups, jnp.int32)
    matrices = jnp.broadcast_to(matrix.astype(low.dtype), (groups, *matrix.shape))
    count = len(sources)
    # Each source's weight a value of each row (every row's alike): an operand, never a constant, so a scan's
    # layer row reads it (as `mixed_sources` reads its starts), its row's one register beside its share.
    weighed = jnp.broadcast_to(jnp.asarray(starts, wide), (tokens, count))
    sides = (*(() if state is None else (Side(state, ("rows", "columns")),)),
             *(Side(source, ("rows", "columns")) for source in sources),
             *(Side(shares[:, at], ("rows",)) for at in range(count)),
             *(Side(weighed[:, at], ("rows",)) for at in range(count)),
             *(() if coefficients is None else
               (Side(coefficients[:, at], ("groups", "columns")) for at in range(count))))
    # Each entry of the shift its sides' same entry's, its row's shares and its column's `c` (column- and
    # row-local): read out a chunk of columns at a time, as narrow as its sides' live tiles ask
    # (`hooks.read_out`), so a long loop's sources stay within a consumer's registers.
    shift = functools.partial(_shift, count=count, stated=state is not None, scaled=coefficients is not None)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), sides)
    out_dtype = wide if state is None else state.dtype
    return gemm.gemm(low, matrices, sizes, epilogue=epilogue, out_dtype=out_dtype)


def _shift(acc: jax.Array, *sides: jax.Array, count: int, stated: bool, scaled: bool) -> jax.Array:
    """`shifted`'s epilogue on a tile: the sources' departure in their order (`anchored_departure`'s
    `_formed_departure` sums it so) in the shares' wide dtype, then the product's sums, then the state, its
    one rounding the launch's."""
    state, sides = (sides[0], sides[1:]) if stated else (None, sides)
    sources, shares, starts = sides[:count], sides[count:2 * count], sides[2 * count:3 * count]
    coefficients = sides[3 * count:]
    wide = shares[0].dtype
    departed = jnp.zeros(acc.shape, wide)
    for at, (source, share, start) in enumerate(zip(sources, shares, starts, strict=True)):
        weight = share[:, None] * coefficients[at] if scaled else share[:, None]
        departed = departed + (weight - start[:, None]) * source.astype(wide)
    departed = departed + acc.astype(wide)
    return departed if state is None else state.astype(wide) + departed
