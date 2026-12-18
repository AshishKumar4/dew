"""Dew: an adapted anchored read's shift in one product (row 17674). An anchored read with low-rank adapters
(`attention_residuals.anchored_departure`) moves the stream by its sources' departure and the adapters' term,

    state + Σ_s (share_s·c_s - ω_s)·v_s + (low·at) @ B,

`c_s = ω_s + β_s`, `β_s = at @ bias_s` (a read of no bias, a mixture, `c_s` one) and `low` the adapters'
first product of the stream the starts weigh. Formed apart, the departure and the second product each write
a wide `[tokens, width]` array the shift reads back; here the second product's epilogue forms the whole
shift and rounds it once, so neither is written. Each source's weight is a row's value and a column's: an
anchored read's `share_s·β_s + ω_s·(share_s - 1)`, its rows' `share_s` and `ω_s·(share_s - 1)` and its
batch row's `β_s` (`('groups', 'columns')`: the read's time rows `at` weigh each batch row's tokens alike,
`TimeReads`, each batch row's tokens one group, whatever their count); a mixture's `share_s - ω_s`, a row's
alone. Every side is the read's own data, its starts among it, a scan's traced layer row's alike. The
product's launch is the template's where its selector takes the hooked call (its register and shared-memory
models hold the sides), else XLA's of the same arithmetic."""

import functools

import jax
import jax.numpy as jnp

from . import gemm
from .templates.gemm.hooks import ColumnLocal
from .templates.hooks import Hook, Side


def shifted(sources: tuple, rowed: jax.Array, low: jax.Array, matrix: jax.Array, *, scales: jax.Array | None,
            columns: jax.Array | None, state: jax.Array | None, interpret_on_cpu: bool = False) -> jax.Array:
    """The adapted read's shift over `tokens` rows: `low` `[tokens, r·k]` (the adapters' first product times
    its time rows, in the compute dtype) times `matrix` `[r·k, width]` (the second projection), its epilogue
    adding `Σ_s (scales_s·columns_s + rowed_s)·v_s` (`sources` each `[tokens, width]`; `rowed` `[tokens, n]`
    and `scales` `[tokens, n]` a row's values in the read's wide dtype, at least fp32; `columns` `[groups, n,
    width]` a group's, each group a batch row's tokens, equal in count; `scales` and `columns` None, a
    mixture's weights a row's alone) and `state` `[tokens, width]`, summed in the wide dtype and rounded once
    to the state's; without a state the departure in the wide dtype. `interpret_on_cpu`, its launch
    interpreted in a CPU process as the GPU it emulates (`gemm.gemm`'s)."""
    tokens = sources[0].shape[0]
    wide = rowed.dtype
    groups = 1 if columns is None else columns.shape[0]
    sizes = jnp.full((groups,), tokens // groups, jnp.int32)
    matrices = jnp.broadcast_to(matrix.astype(low.dtype), (groups, *matrix.shape))
    count = len(sources)
    sides = (*(() if state is None else (Side(state, ("rows", "columns")),)),
             *(Side(source, ("rows", "columns")) for source in sources),
             *(Side(rowed[:, at], ("rows",)) for at in range(count)),
             *(() if scales is None else (Side(scales[:, at], ("rows",)) for at in range(count))),
             *(() if columns is None else
               (Side(columns[:, at], ("groups", "columns")) for at in range(count))))
    # Each entry of the shift its sides' same entry's, its row's values and its column's (column- and
    # row-local): read out a chunk of columns at a time, as narrow as its sides' live tiles ask
    # (`hooks.read_out`), so a long loop's sources stay within a consumer's registers.
    shift = functools.partial(_shift, count=count, stated=state is not None, mixed=columns is None)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), sides)
    out_dtype = wide if state is None else state.dtype
    return gemm.gemm(low, matrices, sizes, epilogue=epilogue, out_dtype=out_dtype,
                     interpret_on_cpu=interpret_on_cpu)


def _shift(acc: jax.Array, *sides: jax.Array, count: int, stated: bool, mixed: bool) -> jax.Array:
    """`shifted`'s epilogue on a tile: the sources' departure in their order (`anchored_departure`'s
    `_formed_departure` sums it so) in the rows' wide dtype, then the product's sums, then the state, its one
    rounding the launch's."""
    state, sides = (sides[0], sides[1:]) if stated else (None, sides)
    sources, rowed = sides[:count], sides[count:2 * count]
    scales, columns = (), ()
    if not mixed:
        scales, columns = sides[2 * count:3 * count], sides[3 * count:]
    wide = rowed[0].dtype
    departed = jnp.zeros(acc.shape, wide)
    for at, (source, row) in enumerate(zip(sources, rowed, strict=True)):
        weight = row[:, None] if mixed else scales[at][:, None] * columns[at] + row[:, None]
        departed = departed + weight * source.astype(wide)
    departed = departed + acc.astype(wide)
    return departed if state is None else state.astype(wide) + departed
