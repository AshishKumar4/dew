"""Dew: an adapted anchored read's shift in one product (row 17674). An anchored read with low-rank adapters
(`attention_residuals.anchored_departure`) moves the stream by its sources' departure and the adapters' term,

    state + Σ_s (share_s·c_s - ω_s)·v_s + (low·at) @ B,

`c_s = ω_s + β_s`, `β_s = at @ bias_s` (a read of no bias, a mixture, `c_s` one) and `low` the adapters'
first product of the stream the starts weigh. Formed apart, the departure and the second product each write
a wide `[tokens, width]` array the shift reads back; here the second product's epilogue forms the whole
shift and rounds it once, so neither is written. Each source's weight is its row's share and its batch
row's `c_s` (`('groups', 'columns')`: the read's time rows `at` weigh each batch row's tokens alike,
`TimeReads`, each batch row's tokens one group, whatever their count; every group the one matrix,
`shares_matrix`, its gradient one sum), less its start: a start the read
states (`ω_s` concrete, a layer's own) a constant of the epilogue's program, as a program folds a constant;
one a scan reads as data (a layer row of its starts, traced) a row's value beside its share,
`ω_s·(share_s - 1)`, and `β_s` the column's (a mixture's weight then `share_s - ω_s`, a row's alone). The
product's launch is the template's where its selector takes the hooked call (its register and shared-memory
models hold the sides), else XLA's of the same arithmetic."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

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
    # Each batch row's tokens a group, equal and known as the read traces (its launches' tables the host's,
    # `gemm._held`), every group the one matrix (`templates.gemm.shares_matrix`): its groups the epilogue's
    # coordinates of each row's columns alone, the matrix read and its gradient formed once.
    sizes = np.full((groups,), tokens // groups, np.int32)
    count = len(sources)
    # A row's values a source: its share, then where its start is data its `ω_s·(share_s - 1)` (a mixture's
    # `share_s - ω_s` alone); a column's, an anchored read's `c_s`, where its start is data `β_s`.
    if isinstance(starts, tuple):
        folded = starts
        rowed = (shares,)
        columns = () if betas is None else (betas + jnp.asarray(folded, wide)[None, :, None],)
    else:
        folded, weighed = None, jnp.asarray(starts, wide)
        rowed = (shares - weighed,) if betas is None else (shares, weighed * (shares - 1))
        columns = () if betas is None else (betas,)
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
    return gemm.gemm(low, matrix.astype(low.dtype)[None], sizes, epilogue=epilogue, out_dtype=out_dtype,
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


def packed_shifted(values, at, shares, starts, bias, low, adapter_b, *, state=None,
                   interpret=None) -> jax.Array:
    """Single-pass warpgroup row walk for adapted packed-document reads (row 17767): given `shares` `[..., n]`
    (from `mixed_sources.adapter_inputs`) and `low` `[..., r, k]` (weighed by `at` so `at == 0 => low == 0`),
    mixes compact `bias` `[r, n, D]` and `adapter_b` `[r, k, D]` in-tile in one active-knot loop skipping
    zero weights uniformly, writing `state + Σ_s (share_s·(ω_s + β_s) - ω_s)·v_s + low @ B` rounded once to
    `state.dtype` (or fp32 when `state` is None) with zero `[tokens, n, D]` bias or `[tokens, D]` departure
    materialization. Its compact `pulled` VJP (`_packed_shifted_reverse`) keeps reverse memory bounded by
    writing source cotangents directly in their dtype in one `row_walk` and accumulating bias gradients via
    `mixed_sources.table_gradients`. Runs inside `mixed_sources.rows_per_shard`."""
    from dew.nn.derivatives import Realization, Statement, bind
    from dew.nn.precision import computed_einsum

    from . import mixed_sources
    from .templates import rows

    values = tuple(values)
    leaf = mixed_sources._leaves(values[0])[0]
    lead, width, n = leaf.shape[:-1], leaf.shape[-1], len(values)
    r, rank = adapter_b.shape[0], adapter_b.shape[1]
    wide = jnp.promote_types(leaf.dtype, jnp.float32)
    compute = leaf.dtype
    out_dtype = jnp.dtype(wide if state is None else state.dtype)
    anchored = bias is not None
    kind = "anchored" if anchored else "mixture"
    state_is_partial = (state is not None and isinstance(values[-1], mixed_sources.Partial)
                        and state is values[-1].state)
    extra_state = state is not None and not state_is_partial

    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(-1, width)

    sources = tuple(mixed_sources.Partial(*map(flat, value)) if isinstance(value, mixed_sources.Partial)
                    else flat(value) for value in values)
    weights, per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, r)
    shares_flat = jnp.asarray(shares, wide).reshape(-1, n)
    starts_row = jnp.asarray(starts, wide).reshape(1, n)
    bias_wide = None if bias is None else jnp.asarray(bias, wide)
    low_flat = jnp.asarray(low, compute).reshape(-1, r * rank)
    adapter_b_flat = jnp.asarray(adapter_b, compute).reshape(r * rank, width)
    state_flat = flat(state) if state is not None and not state_is_partial else None
    leaves = mixed_sources._rowed(sources)

    def meaning(sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat):
        vals = [mixed_sources._whole(src) for src in sources]
        departed = mixed_sources._portable_departure_from_shares(
            vals, starts_row[0], shares_flat, mixed_sources._flat_mixer(weights, per, wide), bias=bias_wide)
        departed = departed + computed_einsum(
            "tk,kd->td", low_flat, adapter_b_flat, dtype=compute).astype(wide)
        if state_flat is not None:
            departed = mixed_sources._wide(state_flat) + departed
        elif state_is_partial:
            departed = mixed_sources._wide(sources[-1].state) + departed
        return departed.astype(out_dtype)

    walk = rows.ColumnWalk(rowed=(1,) * (len(leaves) + extra_state), scalars=(n, n), tables=(),
                           outputs=((1, out_dtype),), sums=0, accumulated=(), held=3)

    def walked_fn(sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat):
        rowed_args = (*mixed_sources._rowed(sources), *((state_flat,) if state_flat is not None else ()))
        w_tables = (*((bias_wide.reshape(r, n * width),) if bias_wide is not None else ()), adapter_b_flat)
        b_idx = 1 if anchored else 0

        def finished(_totals, parts_read, scalars, tables):
            vals, rest, partial_state = mixed_sources._taken(sources, parts_read)
            shares_row, omega = scalars
            out = (partial_state if state_is_partial else rest[0][0]) if state is not None else None
            for s, v in enumerate(vals):
                term = ((shares_row[s] - 1.0) * omega[s] if anchored else shares_row[s] - omega[s]) * v
                out = term if out is None else out + term
            assert out is not None  # every read holds at least one source

            def active_knot(k, w, acc):
                if anchored:
                    for s, v in enumerate(vals):
                        acc = acc + (w * shares_row[s]) * v * tables.read(0, k, s)
                base = k * rank
                return jax.lax.fori_loop(
                    0, rank, lambda q, a: a + tables.scalar(0, base + q) * tables.read(b_idx, base + q), acc)

            return ((tables.fold(out, active_knot),),), ()

        return rows.row_walk(rowed_args, (shares_flat, starts_row), None, finished, walk, width=width,
                             name=f"mixed_{kind}_adapted_shift", interpret=interpret,
                             weighted=(weights, w_tables, (low_flat,))).outputs[0]

    def forward(*ops):
        return walked_fn(*ops), ops

    def pulled(saved, _ops, cotangent, live):
        weighed = any(index in live for index in mixed_sources._leaf_places(saved)[1])
        found = _packed_shifted_reverse(
            saved, cotangent, width=width, n=n, r=r, per=per, anchored=anchored, kind=kind,
            state_is_partial=state_is_partial, compute=compute, weighed=weighed, interpret=interpret)
        if found is None:
            found = jax.vjp(meaning, *saved)[1](cotangent)
        leaves_grad = jax.tree.leaves(found)
        assert len(leaves_grad) == len(jax.tree.leaves(saved))
        return tuple(leaves_grad[index] for index in live)

    operands = (sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat)
    if mixed_sources.walks(values, interpret) and rows.row_walked(width, walk) is not None:
        out = bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                   Realization(walked_fn, launch=True, forward=forward, pulled=pulled))(*operands)
    else:
        out = meaning(*operands)
    return out.reshape(*lead, width)


def _packed_shifted_reverse(operands, cotangent, *, width: int, n: int, r: int, per: int, anchored: bool,
                            kind: str, state_is_partial: bool, compute, weighed: bool, interpret
                            ) -> tuple | None:
    """Compact row-walk + column-walk VJP of `packed_shifted` (row 17767): avoids materializing `[R, n, D]`
    FP32 bias or FP32 source cotangents during training backward, including exact cotangents w.r.t. live
    per-token `weights` (zero knots included) via `mixed_sources.table_weight_gradients`."""
    from dew.nn.precision import computed_einsum

    from . import mixed_sources
    from .templates import rows

    sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat = operands
    leaves = mixed_sources._rowed(sources)
    rows_count = leaves[0].shape[0]
    out_bar = mixed_sources._zeroed(cotangent, (rows_count, width))
    walk = rows.ColumnWalk(
        rowed=(*(1,) * len(leaves), 1), scalars=(n, n), tables=(),
        outputs=tuple((1, leaf.dtype) for leaf in leaves), sums=(2 if anchored else 1) * n,
        accumulated=(), held=3 if anchored else 2)
    if rows.row_walked(width, walk, kept=n) is None:
        return None
    weighted = (weights, (bias_wide.reshape(r, n * width),), ()) if bias_wide is not None else None

    def mix_betas(tables):
        return tables.fold((tables.zero,) * n, lambda k, w, accs: tuple(
            a + w * tables.read(0, k, s) for s, a in enumerate(accs)))

    def summed(parts_read, _scalars, tables):
        vals, rest, _ = mixed_sources._taken(sources, parts_read)
        out_cotangent = rest[0][0]
        yield from (v * out_cotangent for v in vals)
        if anchored:
            betas = mix_betas(tables)
            yield from (betas[s] * v * out_cotangent for s, v in enumerate(vals))

    def per_row(totals, scalars):
        shares_row, omega = scalars
        against = list(totals[:n])
        if anchored:
            biased = list(totals[n:2 * n])
            d_shares = [omega[s] * against[s] + biased[s] for s in range(n)]
            d_starts = [(shares_row[s] - 1.0) * against[s] for s in range(n)]
        else:
            d_shares = against
            d_starts = [-a for a in against]
        return d_shares, d_starts

    def finished(_row, parts_read, scalars, tables):
        vals, rest, _ = mixed_sources._taken(sources, parts_read)
        out_cotangent = rest[0][0]
        shares_row, omega = scalars
        betas = mix_betas(tables) if anchored else None
        made = []
        for s, (source, _v) in enumerate(zip(sources, vals, strict=True)):
            coeff = (shares_row[s] * (omega[s] + betas[s]) - omega[s] if betas is not None
                     else shares_row[s] - omega[s])
            term = coeff * out_cotangent
            if isinstance(source, mixed_sources.Partial):
                made += [term + out_cotangent if state_is_partial else term, -term]
            else:
                made.append(term)
        return tuple((g,) for g in made), ()

    walked = rows.row_walk(
        (*leaves, out_bar), (shares_flat, starts_row), summed, finished, walk, width=width,
        name=f"mixed_{kind}_adapted_shift_reverse", interpret=interpret,
        keeping=(n, lambda row, _s: tuple(row[1])), noting=(n, lambda row, _s: tuple(row[0])),
        per_row=per_row, weighted=weighted)
    assert walked.kept is not None and walked.noted is not None
    places = iter(walked.outputs)
    source_bars = tuple(mixed_sources.Partial(next(places), next(places))
                        if isinstance(source, mixed_sources.Partial) else next(places)
                        for source in sources)
    shares_bar = walked.noted.astype(shares_flat.dtype)
    starts_bar = jnp.sum(walked.kept, axis=0).reshape(1, n).astype(starts_row.dtype)
    bias_bar = (mixed_sources.table_gradients(
        sources, weights, shares_flat, width=width, per_source=True,
        name=f"mixed_{kind}_adapted_bgrad", out_bar=out_bar, interpret=interpret).astype(bias_wide.dtype)
        if bias_wide is not None else None)
    if weighed and bias_wide is not None:
        weights_bar = mixed_sources.table_weight_gradients(
            sources, bias_wide, shares_flat, per=per, width=width, per_source=True,
            name=f"mixed_{kind}_adapted_swgrad", out_bar=out_bar, interpret=interpret).astype(weights.dtype)
    else:
        weights_bar = jnp.zeros_like(weights)
    low_bar = computed_einsum("td,kd->tk", out_bar, adapter_b_flat, dtype=compute).astype(low_flat.dtype)
    b_bar = computed_einsum("tk,td->kd", low_flat, out_bar, dtype=compute).astype(adapter_b_flat.dtype)
    state_bar = None if state_flat is None else out_bar.astype(state_flat.dtype)
    return (source_bars, weights_bar, shares_bar, starts_bar, bias_bar, low_bar, b_bar, state_bar)
