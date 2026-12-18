"""Dew: an adapted anchored read's shift in one product (row 17674). An anchored read with low-rank adapters
(`attention_residuals.anchored_departure`) moves the stream by its sources' departure and the adapters' term,

    state + Σ_s (share_s·c_s - ω_s)·v_s + (low·at) @ B,

`c_s = ω_s + β_s`, `β_s = at @ bias_s` (a read of no bias, a mixture, `c_s` one) and `low` the adapters'
first product of the stream the starts weigh. Formed apart, the departure and the second product each write
a wide `[tokens, width]` array the shift reads back; here the second product's epilogue forms the whole
shift and rounds it once, so neither is written. Each source's weight is its row's share and its batch
row's `c_s` (`('groups', 'columns')`: the read's time rows `at` weigh each batch row's tokens alike,
`TimeReads`, each batch row's tokens one group, whatever their count), less its start: a start the read
states (`ω_s` concrete, a layer's own) a constant of the epilogue's program, as a program folds a constant;
one a scan reads as data (a layer row of its starts, traced) a row's value beside its share,
`ω_s·(share_s - 1)`, and `β_s` the column's (a mixture's weight then `share_s - ω_s`, a row's alone). The
product's launch is the template's where its selector takes the hooked call (its register and shared-memory
models hold the sides), else XLA's of the same arithmetic."""

import functools

import jax
import jax.numpy as jnp

from . import gemm
from .templates.gemm.hooks import ColumnLocal
from .templates.hooks import Hook, Side


def shifted(sources: tuple, shares: jax.Array, low: jax.Array, matrix: jax.Array, *,
            starts: tuple[float, ...] | jax.Array, betas: jax.Array | None, state: jax.Array | None,
            interpret_on_cpu: bool = False) -> jax.Array:
    """The adapted read's shift over `tokens` rows: `low` `[tokens, r·k]` (the adapters' first product times
    its time rows, in the compute dtype) times `matrix` `[r·k, width]` (the second projection), its epilogue
    adding `Σ_s (share_s·c_s - ω_s)·v_s` (`sources` each `[tokens, width]`; `shares` `[tokens, n]` in the
    read's wide dtype, at least fp32; `starts` the `n` weights `ω`, concrete floats or an array a scan
    traces; `betas` `[groups, n, width]` `β`, each group a batch row's tokens, equal in count, None a
    mixture's, every `c` one) and `state` `[tokens, width]`, summed in the wide dtype and rounded once to the
    state's; without a state the departure in the wide dtype. `interpret_on_cpu`, its launch interpreted in a
    CPU process as the GPU it emulates (`gemm.gemm`'s)."""
    tokens = sources[0].shape[0]
    wide = shares.dtype
    groups = 1 if betas is None else betas.shape[0]
    sizes = jnp.full((groups,), tokens // groups, jnp.int32)
    matrices = jnp.broadcast_to(matrix.astype(low.dtype), (groups, *matrix.shape))
    count = len(sources)
    folded = starts if isinstance(starts, tuple) else None
    weighed = None if folded is not None else jnp.asarray(starts, wide)
    # A row's values a source: its share, then where its start is data its `ω_s·(share_s - 1)` (a mixture's
    # `share_s - ω_s` alone); a column's, an anchored read's `c_s`, where its start is data `β_s`.
    rowed = ((shares,) if folded is not None else (shares - weighed,) if betas is None
             else (shares, weighed * (shares - 1)))
    columns = (() if betas is None else
               ((betas + jnp.asarray(folded, wide)[None, :, None],) if folded is not None else (betas,)))
    sides = (*(() if state is None else (Side(state, ("rows", "columns")),)),
             *(Side(source, ("rows", "columns")) for source in sources),
             *(Side(each[:, at], ("rows",)) for each in rowed for at in range(count)),
             *(Side(each[:, at], ("groups", "columns")) for each in columns for at in range(count)))
    # Each entry of the shift its sides' same entry's, its row's values and its column's (column- and
    # row-local): read out a chunk of columns at a time, as narrow as its sides' live tiles ask
    # (`hooks.read_out`), so a long loop's sources stay within a consumer's registers.
    shift = functools.partial(_shift, count=count, stated=state is not None, rowed=len(rowed),
                              columned=bool(columns), folded=folded)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), sides)
    out_dtype = wide if state is None else state.dtype
    return gemm.gemm(low, matrices, sizes, epilogue=epilogue, out_dtype=out_dtype,
                     interpret_on_cpu=interpret_on_cpu)


def _shift(acc: jax.Array, *sides: jax.Array, count: int, stated: bool, rowed: int, columned: bool,
           folded: tuple[float, ...] | None) -> jax.Array:
    """`shifted`'s epilogue on a tile: the sources' departure in their order (`anchored_departure`'s
    `_formed_departure` sums it so) in the rows' wide dtype, then the product's sums, then the state, its one
    rounding the launch's. Each source's weight its first row value times its column's where it has one,
    plus its second row value where it has one, less its start where the program folds it (`folded`)."""
    state, sides = (sides[0], sides[1:]) if stated else (None, sides)
    sources = sides[:count]
    rows = [sides[count * (1 + at):count * (2 + at)] for at in range(rowed)]
    columns = sides[count * (1 + rowed):] if columned else ()
    wide = rows[0][0].dtype
    departed = jnp.zeros(acc.shape, wide)
    for at, source in enumerate(sources):
        weight = rows[0][at][:, None] * columns[at] if columned else rows[0][at][:, None]
        weight = weight + rows[1][at][:, None] if rowed > 1 else weight
        weight = weight - folded[at] if folded is not None else weight
        departed = departed + weight * source.astype(wide)
    departed = departed + acc.astype(wide)
    return departed if state is None else state.astype(wide) + departed
