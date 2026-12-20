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
`ω_s·(share_s - 1)`, and `β_s` the column's (a mixture's weight then `share_s - ω_s`, a row's alone). When
time rows vary per token (a packed batch's document times, `packed_shifted`), the second projection stays on
the same tensor-core contraction while compact packed `bias` (`('whole', 'columns')`), knot weights and
shares (`('whole', 'rows')`) interpolate in exact FP32 inside its store epilogue. The product's launch is
the template's where its selector takes the hooked call (its register and shared-memory models hold the
sides), else XLA's of the same arithmetic."""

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


def _sparse_walk_specs(leaves_count: int, count: int, leaf_dtypes: tuple[jnp.dtype, ...],
                       out_dtype: jnp.dtype, *, extra_state: bool):
    """Forward and reverse `ColumnWalk` descriptors for `_sparse_anchored_shift` (shared by legality
    admission and lowering, row 18031)."""
    from .templates import rows

    fwd = rows.ColumnWalk(rowed=(1,) * (leaves_count + 1 + int(extra_state)), scalars=(count, count),
                          tables=(), outputs=((1, out_dtype),), sums=0, accumulated=(), held=3)
    rev = rows.ColumnWalk(rowed=(*(1,) * leaves_count, 1), scalars=(count, count), tables=(),
                          outputs=tuple((1, dtype) for dtype in leaf_dtypes), sums=2 * count,
                          accumulated=(), held=3)
    return fwd, rev


def _dense_epilogue_cheaper(knots: int, rank: int, count: int, tokens: int, width: int, leaves: int,
                            extra_state: bool, compute: jnp.dtype, wide: jnp.dtype,
                            out_dtype: jnp.dtype, *, active_rows: int | None, has_offsets: bool,
                            weight_rows: int, columns: int) -> bool:
    """Whether computing all `knots` packed bias rows in `gemm.gemm`'s epilogue is no slower than writing
    the wide tensor-core adapter product `[tokens, width]` once and running sparse `TableMix.fold` in a
    legal `row_walk` (`columns`-wide tile), priced through shared `dew._rime.facts.seconds` and
    `algebra.cost.product_work` including side traffic and `TableMix.fold`'s all-knot loop (row 18029)."""
    active = knots if active_rows is None else min(knots, active_rows)
    if active >= knots:
        return True
    from dew._rime import facts as cost
    from dew.algebra import cost as algebra_cost

    from . import generation

    target = generation.gpu_target()
    rated = cost.rates(target, device=True)
    if rated.tensor is None or not rated.cuda or not rated.device:
        return True
    elements = tokens * width
    gemm_work = algebra_cost.product_work(tokens, knots * rank, width, dtype=compute, precision=None,
                                          on=target)
    gemm_bytes = float((tokens * knots * rank + knots * rank * width) * compute.itemsize)
    leaves_bytes = float((leaves + int(extra_state)) * elements * compute.itemsize)
    out_bytes = float(elements * out_dtype.itemsize)
    fused_weight_bytes = float(knots * tokens * wide.itemsize)
    walk_weight_bytes = float(knots * weight_rows * wide.itemsize)
    share_bytes = float(count * tokens * wide.itemsize * (2 if has_offsets else 1))
    bias_dense_bytes = float(knots * count * width * wide.itemsize)
    bias_sparse_bytes = float(active * count * width * wide.itemsize)
    dense_ops = float((knots * count * 2 + count * 2) * elements)
    fused_bytes = (gemm_bytes + leaves_bytes + out_bytes + fused_weight_bytes
                   + share_bytes + bias_dense_bytes)
    fused_work = gemm_work + cost.Work(device_bytes=fused_bytes, operations=dense_ops)
    acc_bytes = float(elements * wide.itemsize)
    gmm_work = gemm_work + cost.Work(device_bytes=gemm_bytes + acc_bytes)
    # `TableMix.fold` executes a uniform weight load + nonzero check for all `knots` per tile, plus
    # `active` active-knot FMAs across `count` sources.
    fold_checks = float(knots * (elements / max(1, columns)))
    sparse_ops = float((active * count * 2 + count * 2) * elements) + fold_checks
    walk_bytes = (leaves_bytes + acc_bytes + out_bytes + walk_weight_bytes
                  + share_bytes + bias_sparse_bytes)
    walk_work = cost.Work(device_bytes=walk_bytes, operations=sparse_ops, kernels=1.0)
    fused_s = cost.seconds(fused_work, target)
    return fused_s <= cost.seconds(gmm_work, target) + cost.seconds(walk_work, target)


def packed_shifted(values, at, shares, starts, bias, low, adapter_b, *, state=None,
                   active_rows: int | None = None, interpret=None) -> jax.Array:
    """Adapted packed-document shift on the shared GEMM contraction (`gemm.gemm`): multiplies `low`
    `[..., r, k]` by `adapter_b` `[r, k, D]` under the ambient matmul precision policy (`operand_precision`)
    on tensor cores. When dense `r`-knot bias interpolation fits under the launch's shared roofline cost
    (`_dense_epilogue_cheaper`) or when the sparse `row_walk` is not legal at `width`, folds compact `bias`
    `[r·n, D]` (`('whole', 'columns')`), knot weights `[r, T]` (`('whole', 'rows')`), `shares` `[n, T]`, and
    sources in exact FP32 inside `gemm.gemm`'s column-local store epilogue (`_packed_shift`); when both
    forward and reverse sparse `TableMix.fold` walks are legal and price cheaper, runs wide-forward /
    narrow-backward `gemm.gemm` + `_sparse_anchored_shift` (rows 17943, 18028, 18029, 18031)."""
    from . import mixed_sources
    from .templates import rows

    values = tuple(values)
    leaf = mixed_sources._leaves(values[0])[0]
    lead, width, count = leaf.shape[:-1], leaf.shape[-1], len(values)
    knots, rank = adapter_b.shape[0], adapter_b.shape[1]
    wide = jnp.promote_types(leaf.dtype, jnp.float32)
    compute = leaf.dtype
    out_dtype = jnp.dtype(wide if state is None else state.dtype)
    anchored = bias is not None
    state_is_partial = (state is not None and isinstance(values[-1], mixed_sources.Partial)
                        and state is values[-1].state)
    extra_state = state is not None and not state_is_partial

    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(-1, width)

    sources = tuple(mixed_sources.Partial(*map(flat, value)) if isinstance(value, mixed_sources.Partial)
                    else flat(value) for value in values)
    partials = tuple(isinstance(source, mixed_sources.Partial) for source in sources)
    leaves = mixed_sources._rowed(sources)
    tokens = leaves[0].shape[0]
    shares_flat = jnp.asarray(shares, wide).reshape(tokens, count)
    low_flat = jnp.asarray(low, compute).reshape(tokens, knots * rank)
    adapter_b_flat = jnp.asarray(adapter_b, compute).reshape(knots * rank, width)
    folded = starts if isinstance(starts, tuple) else None
    weighed = None if folded is not None else jnp.asarray(starts, wide).reshape(1, count)

    weights_and_per = (mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
                       if anchored else None)
    fwd_walk, rev_walk = _sparse_walk_specs(
        len(leaves), count, tuple(each.dtype for each in leaves), out_dtype, extra_state=extra_state)
    sparse_cols = (rows.row_walked(width, fwd_walk)
                   if anchored and mixed_sources.walks(sources, interpret)
                   and rows.row_walked(width, rev_walk, kept=count) is not None else None)
    if (weights_and_per is not None and sparse_cols is not None
            and not _dense_epilogue_cheaper(
                knots, rank, count, tokens, width, len(leaves), extra_state, compute, wide, out_dtype,
                active_rows=active_rows, has_offsets=weighed is not None,
                weight_rows=weights_and_per[0].shape[0], columns=sparse_cols)):
        weights, per = weights_and_per
        starts_row = jnp.asarray(starts, wide).reshape(1, count)
        bias_wide = jnp.asarray(bias, wide)
        state_flat = flat(state) if extra_state and state is not None else None
        out = _sparse_anchored_shift(
            sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat,
            width=width, count=count, knots=knots, per=per, state_is_partial=state_is_partial,
            out_dtype=out_dtype, fwd_walk=fwd_walk, rev_walk=rev_walk, interpret=interpret)
        return out.reshape(*lead, width)

    sides: list[Side] = []
    if extra_state:
        assert state is not None
        sides.append(Side(flat(state), ("rows", "columns")))
    elif state_is_partial:
        assert isinstance(sources[-1], mixed_sources.Partial)
        sides.append(Side(sources[-1].state, ("rows", "columns")))
    single_knot = False
    if weights_and_per is not None:
        weights, per = weights_and_per
        if weights.shape[0] == 1:
            # Scalar or single-batch-row `at` (`R_a == 1`): pre-contract `weights @ bias` into `n` tables
            # once instead of mixing `r` knots per token in the store epilogue (row 18759).
            single_betas = jnp.einsum("ar,rnd->and", weights, jnp.asarray(bias, wide)).reshape(count, width)
            sides.append(Side(single_betas, ("whole", "columns")))
            single_knot = True
        else:
            if per > 1:
                weights = jnp.repeat(weights, per, axis=0)
            sides.append(Side(jnp.asarray(bias, wide).reshape(knots * count, width), ("whole", "columns")))
            sides.append(Side(jnp.swapaxes(weights, 0, 1), ("whole", "rows")))
        sides.append(Side(jnp.swapaxes(shares_flat, 0, 1), ("whole", "rows")))
        if weighed is not None:
            sides.append(Side(jnp.swapaxes(weighed * (shares_flat - 1.0), 0, 1), ("whole", "rows")))
    else:
        coeff = shares_flat if weighed is None else shares_flat - weighed
        sides.append(Side(jnp.swapaxes(coeff, 0, 1), ("whole", "rows")))
    for position, source in enumerate(sources):
        if isinstance(source, mixed_sources.Partial):
            if not (state_is_partial and position == count - 1):
                sides.append(Side(source.state, ("rows", "columns")))
            sides.append(Side(source.anchor, ("rows", "columns")))
        else:
            sides.append(Side(source, ("rows", "columns")))

    shift = functools.partial(
        _packed_shift, partials=partials, stated=extra_state, state_is_partial=state_is_partial,
        anchored=anchored, single_knot=single_knot, folded=folded)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), tuple(sides))
    out = gemm.gemm(low_flat, adapter_b_flat, None, epilogue=epilogue, out_dtype=out_dtype,
                    interpret_on_cpu=bool(interpret))
    return out.reshape(*lead, width)


def _sparse_anchored_shift(sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat,
                           state_flat, *, width: int, count: int, knots: int, per: int,
                           state_is_partial: bool, out_dtype: jnp.dtype, fwd_walk, rev_walk,
                           interpret) -> jax.Array:
    """Sparse zero-knot-skipping `row_walk` (`TableMix.fold`) combining wide-accumulated tensor-core adapter
    product `low_flat @ adapter_b_flat` with anchored per-knot `bias` and sources, bound with its compact
    row/table VJP that narrows `out_bar` to `out_dtype` before transposed GEMMs (rows 18028, 18031).
    Admitted `fwd_walk` and `rev_walk` descriptors are carried directly from `packed_shifted`."""
    from dew.nn.derivatives import Realization, Statement, bind

    from . import mixed_sources
    from .templates import rows

    wide = bias_wide.dtype
    extra_state = state_flat is not None

    def meaning(sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat):
        acc = gemm.gemm(low_flat, adapter_b_flat, None, out_dtype=wide, interpret_on_cpu=bool(interpret))
        vals = [mixed_sources._whole(src) for src in sources]
        departed = mixed_sources._portable_departure_from_shares(
            vals, starts_row[0], shares_flat, mixed_sources._flat_mixer(weights, per, wide), bias=bias_wide)
        departed = departed + acc.astype(wide)
        if state_flat is not None:
            departed = mixed_sources._wide(state_flat) + departed
        elif state_is_partial:
            departed = mixed_sources._wide(sources[-1].state) + departed
        return departed.astype(out_dtype)

    def walked_fn(sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat,
                  state_flat):
        acc = gemm.gemm(low_flat, adapter_b_flat, None, out_dtype=wide, interpret_on_cpu=bool(interpret))
        rowed_args = (*mixed_sources._rowed(sources), acc, *((state_flat,) if state_flat is not None else ()))

        def finished(_totals, parts_read, scalars, tables):
            vals, rest, partial_state = mixed_sources._taken(sources, parts_read)
            shares_row, omega = scalars
            acc_tile = rest[0][0]
            out = acc_tile if not (state_is_partial or extra_state) else (
                (partial_state if state_is_partial else rest[1][0]) + acc_tile)
            for source, value in enumerate(vals):
                out = out + ((shares_row[source] - 1.0) * omega[source]) * value
            return ((mixed_sources.anchored_bias_fold(tables, 0, vals, shares_row, out),),), ()

        return rows.row_walk(rowed_args, (shares_flat, starts_row), None, finished, fwd_walk, width=width,
                             name="mixed_anchored_shift", interpret=interpret,
                             weighted=(weights, (bias_wide.reshape(knots, count * width),))).outputs[0]

    def forward(*ops):
        return walked_fn(*ops), ops

    def pulled(saved, _ops, cotangent, live):
        places = mixed_sources._leaf_places(saved)
        weighed = any(index in live for index in places[1])
        need_low = any(index in live for index in places[5])
        need_b = any(index in live for index in places[6])
        found = _sparse_anchored_reverse(
            saved, cotangent, width=width, count=count, knots=knots, per=per,
            state_is_partial=state_is_partial, out_dtype=out_dtype, walk=rev_walk, weighed=weighed,
            need_low=need_low, need_b=need_b, interpret=interpret)
        leaves_grad = jax.tree.leaves(found)
        return tuple(leaves_grad[index] for index in live)

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(walked_fn, launch=True, forward=forward, pulled=pulled))(
        sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat)


def _sparse_anchored_reverse(operands, cotangent, *, width: int, count: int, knots: int, per: int,
                             state_is_partial: bool, out_dtype: jnp.dtype, walk, weighed: bool,
                             need_low: bool, need_b: bool, interpret) -> tuple:
    """Compact sparse `TableMix.fold` VJP of `_sparse_anchored_shift`: narrows `out_bar` to `out_dtype`
    before the transposed adapter GEMMs so BF16 shifted training runs `dB` and `d_low` on BF16 tensor cores
    without materializing `[R, n, D]` intermediates or promoting `dB` to FP32 (row 18028)."""
    from . import mixed_sources
    from .templates import rows

    sources, weights, shares_flat, starts_row, bias_wide, low_flat, adapter_b_flat, state_flat = operands
    leaves = mixed_sources._rowed(sources)
    rows_count = leaves[0].shape[0]
    out_bar = mixed_sources._zeroed(cotangent, (rows_count, width))
    weighted = (weights, (bias_wide.reshape(knots, count * width),))

    def mix_betas(tables):
        return tables.fold((tables.zero,) * count, lambda knot, weight, accs: tuple(
            running + weight * tables.read(0, knot, source) for source, running in enumerate(accs)))

    def summed(parts_read, _scalars, tables):
        vals, rest, _ = mixed_sources._taken(sources, parts_read)
        out_cotangent = rest[0][0]
        yield from (value * out_cotangent for value in vals)
        betas = mix_betas(tables)
        yield from (betas[source] * value * out_cotangent for source, value in enumerate(vals))

    def per_row(totals, scalars):
        shares_row, omega = scalars
        against, biased = list(totals[:count]), list(totals[count:2 * count])
        d_shares = [omega[source] * against[source] + biased[source] for source in range(count)]
        d_starts = [(shares_row[source] - 1.0) * against[source] for source in range(count)]
        return d_shares, d_starts

    def finished(_row, parts_read, scalars, tables):
        vals, rest, _ = mixed_sources._taken(sources, parts_read)
        out_cotangent = rest[0][0]
        shares_row, omega = scalars
        betas = mix_betas(tables)
        made = []
        for source, (src_spec, _val) in enumerate(zip(sources, vals, strict=True)):
            term = (shares_row[source] * (omega[source] + betas[source]) - omega[source]) * out_cotangent
            if isinstance(src_spec, mixed_sources.Partial):
                made += [term + out_cotangent if state_is_partial else term, -term]
            else:
                made.append(term)
        return tuple((grad,) for grad in made), ()

    walked = rows.row_walk(
        (*leaves, out_bar), (shares_flat, starts_row), summed, finished, walk, width=width,
        name="mixed_anchored_shift_reverse", interpret=interpret,
        keeping=(count, lambda row, _s: tuple(row[1])), noting=(count, lambda row, _s: tuple(row[0])),
        per_row=per_row, weighted=weighted)
    assert walked.kept is not None and walked.noted is not None
    places = iter(walked.outputs)
    source_bars = tuple(mixed_sources.Partial(next(places), next(places))
                        if isinstance(source, mixed_sources.Partial) else next(places)
                        for source in sources)
    shares_bar = walked.noted.astype(shares_flat.dtype)
    starts_bar = jnp.sum(walked.kept, axis=0).reshape(1, count).astype(starts_row.dtype)
    bias_bar = mixed_sources.table_gradients(
        sources, weights, shares_flat, width=width, per_source=True,
        name="mixed_anchored_bgrad", out_bar=out_bar, interpret=interpret).astype(bias_wide.dtype)
    weights_bar = (mixed_sources.table_weight_gradients(
        sources, bias_wide, shares_flat, per=per, width=width, per_source=True,
        name="mixed_anchored_swgrad", out_bar=out_bar, interpret=interpret).astype(weights.dtype)
        if weighed else jnp.zeros_like(weights))
    d_out = out_bar.astype(out_dtype)
    grad_dtype = jnp.promote_types(d_out.dtype, adapter_b_flat.dtype)
    low_bar = (gemm.gemm(d_out.astype(grad_dtype), adapter_b_flat.astype(grad_dtype), None,
                         transpose_rhs=True, out_dtype=low_flat.dtype,
                         interpret_on_cpu=bool(interpret))
               if need_low else jnp.zeros_like(low_flat))
    adapter_b_bar = (gemm.gemm_t(low_flat, d_out, None, out_dtype=adapter_b_flat.dtype,
                                 interpret_on_cpu=bool(interpret))[0]
                     if need_b else jnp.zeros_like(adapter_b_flat))
    state_bar = None if state_flat is None else out_bar.astype(state_flat.dtype)
    return (source_bars, weights_bar, shares_bar, starts_bar, bias_bar, low_bar, adapter_b_bar, state_bar)


def _packed_shift(acc: jax.Array, *sides, partials: tuple[bool, ...], stated: bool,
                  state_is_partial: bool, anchored: bool, single_knot: bool = False,
                  folded: tuple[float, ...] | None) -> jax.Array:
    """`packed_shifted`'s epilogue on a tile: interpolates packed per-knot bias tables in exact FP32
    (`tables[k * n + s]` weighed by `weights[k]`, or pre-contracted `tables[s]` when `single_knot`), folds
    `Partial(state, anchor)` sources in registers, adds the contraction accumulator `acc`, and adds the
    shifted state before the launch's single rounding."""
    from . import mixed_sources

    given = iter(sides)
    state = next(given) if (stated or state_is_partial) else None
    tables = next(given) if anchored else ()
    weights = next(given) if anchored and not single_knot else ()
    shares = next(given)
    offsets = next(given) if anchored and folded is None else ()
    wide = shares[0].dtype
    count = len(partials)
    departed = acc.astype(wide)
    if state is not None:
        departed = state.astype(wide) + departed

    def next_source(index: int, is_partial: bool) -> jax.Array:
        if is_partial:
            raw_state = state if (state_is_partial and index == count - 1) else next(given)
            assert raw_state is not None
            return mixed_sources.partial_offset(raw_state.astype(wide), next(given), raw_state.dtype, wide)
        return next(given).astype(wide)

    if anchored and not single_knot and len(weights) > count:
        assert weights and tables
        scaled: list[jax.Array] = []
        for source, is_partial in enumerate(partials):
            value = next_source(source, is_partial)
            base = (shares[source][:, None] - 1.0) * folded[source] if folded is not None else offsets[
                source][:, None]
            departed = departed + base * value
            scaled.append(shares[source][:, None] * value)
        for knot in range(len(weights)):
            weight = weights[knot][:, None]
            for source, value in enumerate(scaled):
                departed = departed + (weight * tables[knot * count + source][None, :]) * value
        return departed

    for source, is_partial in enumerate(partials):
        value = next_source(source, is_partial)
        if anchored:
            assert tables
            if single_knot:
                mixed = tables[source][None, :]
            else:
                assert weights
                mixed = weights[0][:, None] * tables[source][None, :]
                for knot in range(1, len(weights)):
                    mixed = mixed + weights[knot][:, None] * tables[knot * count + source][None, :]
            base = (shares[source][:, None] - 1.0) * folded[source] if folded is not None else offsets[
                source][:, None]
            weight = base + shares[source][:, None] * mixed
        else:
            share = shares[source][:, None]
            weight = share - folded[source] if folded is not None else share
        departed = departed + weight * value
    return departed
