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

import dataclasses
import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32, computed_einsum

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


def _sparse_walk_plan(sources: tuple, weights_and_per, *, anchored: bool, knots: int, rank: int,
                      count: int, tokens: int, width: int, leaves: tuple, extra_state: bool,
                      compute: jnp.dtype, wide: jnp.dtype, out_dtype: jnp.dtype,
                      active_rows: int | None, has_offsets: bool, interpret):
    """Return `(fwd_walk, rev_walk)` when `_sparse_anchored_shift` is legal and prices cheaper than the
    dense GEMM epilogue, else None (shared by `uses_sparse_walk` and `packed_shifted`)."""
    from . import mixed_sources
    from .templates import rows

    if not anchored or weights_and_per is None or not mixed_sources.walks(sources, interpret):
        return None
    fwd_walk, rev_walk = _sparse_walk_specs(
        len(leaves), count, tuple(each.dtype for each in leaves), out_dtype, extra_state=extra_state)
    sparse_cols = (rows.row_walked(width, fwd_walk)
                   if rows.row_walked(width, rev_walk, kept=count, fused_outputs=True) is not None
                   else None)
    if sparse_cols is None or _dense_epilogue_cheaper(
            knots, rank, count, tokens, width, len(leaves), extra_state, compute, wide, out_dtype,
            active_rows=active_rows, has_offsets=has_offsets,
            weight_rows=weights_and_per[0].shape[0], columns=sparse_cols):
        return None
    return fwd_walk, rev_walk


def uses_sparse_walk(values, at, bias, adapter_b, *, starts, state=None,
                     active_rows: int | None = None, interpret=None) -> bool:
    """Whether `packed_shifted` would dispatch to the sparse `TableMix.fold` `row_walk` rather than the
    dense GEMM store epilogue."""
    from . import mixed_sources

    if bias is None:
        return False
    values = tuple(values)
    leaf = mixed_sources._leaves(values[0])[0]
    lead, width, count = leaf.shape[:-1], leaf.shape[-1], len(values)
    knots, rank = adapter_b.shape[0], adapter_b.shape[1]
    wide, compute = jnp.promote_types(leaf.dtype, jnp.float32), leaf.dtype
    out_dtype = jnp.dtype(wide if state is None else state.dtype)
    state_is_partial = (state is not None and isinstance(values[-1], mixed_sources.Partial)
                        and state is values[-1].state)
    extra_state = state is not None and not state_is_partial

    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(-1, width)

    sources = tuple(mixed_sources.Partial(*map(flat, value)) if isinstance(value, mixed_sources.Partial)
                    else flat(value) for value in values)
    leaves = mixed_sources._rowed(sources)
    weights_and_per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
    return _sparse_walk_plan(
        sources, weights_and_per, anchored=True, knots=knots, rank=rank, count=count,
        tokens=leaves[0].shape[0], width=width, leaves=leaves, extra_state=extra_state, compute=compute,
        wide=wide, out_dtype=out_dtype, active_rows=active_rows, has_offsets=not isinstance(starts, tuple),
        interpret=interpret) is not None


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
    if (plan := _sparse_walk_plan(
            sources, weights_and_per, anchored=anchored, knots=knots, rank=rank, count=count,
            tokens=tokens, width=width, leaves=leaves, extra_state=extra_state, compute=compute,
            wide=wide, out_dtype=out_dtype, active_rows=active_rows, has_offsets=weighed is not None,
            interpret=interpret)) is not None:
        assert weights_and_per is not None
        fwd_walk, rev_walk = plan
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

    def summed(parts_read, scalars, tables):
        vals, rest, _ = mixed_sources._taken(sources, parts_read)
        out_cotangent = rest[0][0]
        shares_row, omega = scalars
        betas = mix_betas(tables)
        terms = (*(value * out_cotangent for value in vals),
                 *(betas[source] * value * out_cotangent for source, value in enumerate(vals)))
        made = []
        for source, src_spec in enumerate(sources):
            term = (shares_row[source] * (omega[source] + betas[source]) - omega[source]) * out_cotangent
            if isinstance(src_spec, mixed_sources.Partial):
                made += [term + out_cotangent if state_is_partial else term, -term]
            else:
                made.append(term)
        return terms, tuple((grad,) for grad in made), ()

    def per_row(totals, scalars):
        shares_row, omega = scalars
        against, biased = list(totals[:count]), list(totals[count:2 * count])
        d_shares = [omega[source] * against[source] + biased[source] for source in range(count)]
        d_starts = [(shares_row[source] - 1.0) * against[source] for source in range(count)]
        return d_shares, d_starts

    walked = rows.row_walk(
        (*leaves, out_bar), (shares_flat, starts_row), summed, None, walk, width=width,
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


@dataclasses.dataclass(frozen=True)
class _ShiftTileConfig:
    """Typed static configuration for `_shift_tile_pullback`."""

    width: int
    pre: int
    scaled: bool
    compute: jnp.dtype
    wide: jnp.dtype
    shifted_partial: bool
    need_a: bool
    need_queries: bool
    need_bias: bool
    weighed: bool


def _add_opt(acc: jax.Array | None, part: jax.Array | None) -> jax.Array | None:
    return None if acc is None or part is None else acc + part


def _add_opt_tuple(accs: tuple[jax.Array | None, ...],
                   parts: tuple[jax.Array | None, ...]) -> tuple[jax.Array | None, ...]:
    return tuple(_add_opt(a, p) for a, p in zip(accs, parts, strict=True))


def _shift_epilogue_tile(
    vals: list[jax.Array], d_out_w: jax.Array, shares_c: jax.Array, starts_row: jax.Array, *,
    w_c: jax.Array, bias_w: jax.Array | None, beta_group: jax.Array | None, w_part: jax.Array | None,
    grouped: bool, cfg: _ShiftTileConfig,
) -> tuple[jax.Array, list[jax.Array], list[jax.Array], list[jax.Array], jax.Array | None]:
    """Per-tile epilogue cotangents `(d_shares_c, st_parts, b_parts, ew_list, w_part)`."""
    d_shares_list: list[jax.Array] = []
    st_parts: list[jax.Array] = []
    b_parts: list[jax.Array] = []
    ew_list: list[jax.Array] = []
    for pos, v_c in enumerate(vals):
        ov = d_out_w * v_c
        dot_ov = jnp.sum(ov, axis=-1)
        if bias_w is not None:
            if grouped:
                assert beta_group is not None
                beta_s = beta_group[pos][None, :]
                if cfg.need_bias or cfg.weighed:
                    b_parts.append(jnp.sum(shares_c[:, pos:pos + 1] * ov, axis=0))
            else:
                beta_s = jnp.einsum("tr,rd->td", w_c, bias_w[:, pos, :], preferred_element_type=cfg.wide)
                if cfg.need_bias:
                    b_parts.append(jnp.einsum("tr,td->rd", w_c * shares_c[:, pos:pos + 1], ov,
                                              preferred_element_type=cfg.wide))
                if w_part is not None:
                    w_part = w_part + shares_c[:, pos:pos + 1] * jnp.einsum(
                        "td,rd->tr", ov, bias_w[:, pos, :], preferred_element_type=cfg.wide)
            dot_obv = jnp.sum(ov * beta_s, axis=-1)
            d_shares_list.append(starts_row[0, pos] * dot_ov + dot_obv)
            st_parts.append(jnp.sum((shares_c[:, pos] - 1.0) * dot_ov))
            ew_list.append(shares_c[:, pos:pos + 1] * (starts_row[0, pos] + beta_s) - starts_row[0, pos])
        else:
            d_shares_list.append(dot_ov)
            st_parts.append(-jnp.sum(dot_ov))
            ew_list.append(shares_c[:, pos:pos + 1] - starts_row[0, pos])
    return jnp.stack(d_shares_list, axis=-1), st_parts, b_parts, ew_list, w_part


def _shift_tile_pullback(
    sources: Sequence, src_pieces: Sequence, d_out_c: jax.Array, shares_c: jax.Array,
    dots_c: jax.Array, rms_inv_c: jax.Array, sri_c: jax.Array, d_low_c: jax.Array | None,
    starts_row: jax.Array, a_mat: jax.Array, valid_w: jax.Array | None, *,
    w_c: jax.Array, queries_w: jax.Array, bias_w: jax.Array | None, known_w: jax.Array | None,
    q_group: jax.Array | None, beta_group: jax.Array | None, cfg: _ShiftTileConfig,
) -> tuple:
    """Single L2-tiled pullback combining adapted epilogue, scoring, RMSNorm, and adapter-A cotangents in
    one pass over `sources` (row 18901): zero saved `[R, D]` `normed` and zero duplicate full-width source
    cotangent joins."""
    from . import mixed_sources

    n, grouped = len(sources), q_group is not None
    d_out_w = d_out_c.astype(cfg.wide)
    vals = [mixed_sources._piece_whole(src, piece, cfg.wide)
            for src, piece in zip(sources, src_pieces, strict=True)]
    stream_c = mixed_sources._weighed([starts_row[0, pos] for pos in range(n)], vals)
    normed_c = (stream_c * sri_c[:, None]).astype(cfg.compute)

    if d_low_c is not None:
        d_low_raw_c = d_low_c.astype(cfg.wide) * (w_c[None, :, None] if grouped else w_c[..., None])
        a_part = (computed_einsum("td,trk->rdk", normed_c, d_low_raw_c, dtype=cfg.compute)
                  if cfg.need_a else None)
        d_normed_c = jnp.asarray(
            computed_einsum("trk,rdk->td", d_low_raw_c, a_mat, dtype=cfg.compute), cfg.wide)
        d_stream_c = mixed_sources._stream_pullback(d_normed_c, stream_c, sri_c)
        if cfg.weighed:
            low_raw_c = computed_einsum("td,rdk->trk", normed_c, a_mat, dtype=cfg.compute)
            w_part = jnp.sum(d_low_c.astype(cfg.wide) * low_raw_c, axis=(0, 2) if grouped else -1)
        else:
            w_part = None
    else:
        a_part = d_stream_c = None
        w_part = jnp.zeros_like(w_c) if cfg.weighed else None

    d_shares_c, st_parts, b_parts, ew_list, w_part = _shift_epilogue_tile(
        vals, d_out_w, shares_c, starts_row, w_c=w_c, bias_w=bias_w, beta_group=beta_group,
        w_part=w_part, grouped=grouped, cfg=cfg)
    d_scores_c = mixed_sources._scores_cotangent(
        shares_c, d_shares_c, anchored=bias_w is not None, valid=valid_w, n=n, wide=cfg.wide)
    d_fixed_c = d_scores_c[:, :cfg.pre] if cfg.pre > 0 else None
    inv_sqrt_d = jnp.asarray(cfg.width ** -0.5, cfg.wide) if cfg.scaled else jnp.asarray(1.0, cfg.wide)
    if cfg.pre < n:
        d_tail = d_scores_c[:, cfg.pre:]
        cd_c = d_tail * inv_sqrt_d * rms_inv_c
        cr_c = -d_tail * inv_sqrt_d * dots_c * (rms_inv_c ** 3) / jnp.asarray(cfg.width, cfg.wide)
    else:
        cd_c = cr_c = jnp.zeros((d_out_w.shape[0], 0), cfg.wide)

    if grouped:
        assert q_group is not None
        q_part = jnp.zeros((cfg.width,), cfg.wide) if (cfg.need_queries or cfg.weighed) else None
        k_part = jnp.sum(d_scores_c, axis=0) if (known_w is not None or cfg.weighed) else None
        q_rows_c = q_group[None, :]
    else:
        q_part = jnp.zeros_like(queries_w) if cfg.need_queries else None
        k_part = w_c.T @ d_scores_c if known_w is not None else None
        if w_part is not None and known_w is not None:
            w_part = w_part + d_scores_c @ known_w.T
        q_rows_c = jnp.einsum("tr,rd->td", w_c, queries_w, preferred_element_type=cfg.wide)

    out_sources = []
    for pos, (src, v_c) in enumerate(zip(sources, vals, strict=True)):
        dv = ew_list[pos] * d_out_w
        if d_stream_c is not None:
            dv = dv + starts_row[0, pos] * d_stream_c
            st_parts[pos] = st_parts[pos] + jnp.sum(d_stream_c * v_c)
        if pos >= cfg.pre:
            t_idx = pos - cfg.pre
            c_dot = cd_c[:, t_idx:t_idx + 1]
            dv = dv + c_dot * q_rows_c + cr_c[:, t_idx:t_idx + 1] * v_c
            if grouped:
                if q_part is not None:
                    q_part = q_part + jnp.sum(c_dot * v_c, axis=0)
            else:
                if q_part is not None:
                    q_part = q_part + jnp.einsum("tr,td->rd", c_dot * w_c, v_c,
                                                 preferred_element_type=cfg.wide)
                if w_part is not None:
                    w_part = w_part + c_dot * jnp.einsum("td,rd->tr", v_c, queries_w,
                                                         preferred_element_type=cfg.wide)
        if cfg.shifted_partial and pos == n - 1:
            assert isinstance(src, mixed_sources.Partial)
            out_sources.append(((dv + d_out_w).astype(src.state.dtype), (-dv).astype(src.anchor.dtype)))
        else:
            out_sources.append(mixed_sources._cast_source_bar(src, dv))

    b_out = jnp.stack(b_parts, axis=0 if grouped else 1) if b_parts else None
    return tuple(out_sources), a_part, q_part, b_out, k_part, w_part, jnp.stack(st_parts), d_fixed_c


def _concat_sources(sources: Sequence, head_outs: Sequence, tail_outs: Sequence | None,
                    full: int, width: int) -> list:
    from . import mixed_sources

    if tail_outs is None:
        return [
            mixed_sources.Partial(out[0].reshape(full, width), out[1].reshape(full, width))
            if isinstance(src, mixed_sources.Partial) else out.reshape(full, width)
            for src, out in zip(sources, head_outs, strict=True)
        ]
    return [
        mixed_sources.Partial(jnp.concatenate([out[0].reshape(full, width), tail[0]], axis=0),
                              jnp.concatenate([out[1].reshape(full, width), tail[1]], axis=0))
        if isinstance(src, mixed_sources.Partial)
        else jnp.concatenate([out.reshape(full, width), tail], axis=0)
        for src, out, tail in zip(sources, head_outs, tail_outs, strict=True)
    ]


def _pull_one_group(
    srcs: Sequence, src_g, d_out_g, sh_g, do_g, ri_g, sri_g, dl_g, *,
    w_g, q_g, beta_g, st_arr, a_m, va, qs, bs, kn, sub_tile: int, per: int, knots: int, rank: int,
    cfg: _ShiftTileConfig,
) -> tuple:
    """L2-tiled pullback for one weight-sharing group of `per` rows (`per > 1`)."""
    from . import mixed_sources

    n, tail_n = len(srcs), len(srcs) - cfg.pre

    def run_slice(sp, d_o, sh, do, ri, sri, dl):
        return _shift_tile_pullback(
            srcs, sp, d_o, sh, do, ri, sri, dl, st_arr, a_m, va,
            w_c=w_g, queries_w=qs, bias_w=bs, known_w=kn, q_group=q_g, beta_group=beta_g, cfg=cfg)

    if sub_tile >= per:
        raw_s, a_g, dq_g, db_g, ds_g, dw_g, st_g, fx_g = run_slice(
            src_g, d_out_g, sh_g, do_g, ri_g, sri_g, dl_g)
        s_out = [mixed_sources.Partial(o[0], o[1]) if isinstance(src, mixed_sources.Partial) else o
                 for src, o in zip(srcs, raw_s, strict=True)]
        return s_out, a_g, dq_g, db_g, ds_g, dw_g, st_g, fx_g

    blocks, rem = divmod(per, sub_tile)
    full = blocks * sub_tile

    def piece_blocks(src, piece):
        if isinstance(src, mixed_sources.Partial):
            return (piece[0][:full].reshape(blocks, sub_tile, cfg.width),
                    piece[1][:full].reshape(blocks, sub_tile, cfg.width))
        return piece[:full].reshape(blocks, sub_tile, cfg.width)

    def piece_tail(src, piece):
        return (piece[0][full:], piece[1][full:]) if isinstance(src, mixed_sources.Partial) else piece[full:]

    init_carry = (
        jnp.zeros(a_m.shape, cfg.wide) if cfg.need_a else None,
        jnp.zeros((cfg.width,), cfg.wide) if (cfg.need_queries or cfg.weighed) else None,
        jnp.zeros((n, cfg.width), cfg.wide) if (bs is not None and (cfg.need_bias or cfg.weighed)) else None,
        jnp.zeros((n,), cfg.wide) if (kn is not None or cfg.weighed) else None,
        jnp.zeros((knots,), cfg.wide) if cfg.weighed else None,
        jnp.zeros((n,), cfg.wide),
    )

    def g_body(carry, sl):
        out_s, *parts, fx_p = run_slice(*sl)
        return _add_opt_tuple(carry, tuple(parts)), (out_s, fx_p)

    sl_in = (
        tuple(piece_blocks(s, p) for s, p in zip(srcs, src_g, strict=True)),
        d_out_g[:full].reshape(blocks, sub_tile, cfg.width),
        sh_g[:full].reshape(blocks, sub_tile, n),
        do_g[:full].reshape(blocks, sub_tile, tail_n),
        ri_g[:full].reshape(blocks, sub_tile, tail_n),
        sri_g[:full].reshape(blocks, sub_tile),
        None if dl_g is None else dl_g[:full].reshape(blocks, sub_tile, knots, rank),
    )
    carry, (s_outs, fx_outs) = jax.lax.scan(g_body, init_carry, sl_in)
    if rem:
        t_s, *t_parts, fx_t = run_slice(
            tuple(piece_tail(s, p) for s, p in zip(srcs, src_g, strict=True)),
            d_out_g[full:], sh_g[full:], do_g[full:], ri_g[full:], sri_g[full:],
            None if dl_g is None else dl_g[full:])
        carry = _add_opt_tuple(carry, tuple(t_parts))
        s_out = _concat_sources(srcs, s_outs, t_s, full, cfg.width)
        fx_g = None if fx_outs is None else jnp.concatenate([fx_outs.reshape(full, cfg.pre), fx_t], axis=0)
    else:
        s_out = _concat_sources(srcs, s_outs, None, full, cfg.width)
        fx_g = None if fx_outs is None else fx_outs.reshape(full, cfg.pre)
    return (s_out, *carry, fx_g)


def _pull_grouped_shift(
    srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low, *,
    tokens: int, per: int, knots: int, rank: int, pull_row_bytes: int, cfg: _ShiftTileConfig,
) -> tuple:
    """Group-shared (`per > 1`) L2-tiled pullback over `rows_a` groups."""
    from . import mixed_sources

    rows_a, n, tail_n = ws.shape[0], len(srcs), len(srcs) - cfg.pre
    q_mix = ws @ qs
    betas_mix = None if bs is None else jnp.einsum("ar,rnd->and", ws, bs, preferred_element_type=cfg.wide)
    sub_tile = mixed_sources._tile_rows(per, pull_row_bytes)
    one_group = functools.partial(
        _pull_one_group, srcs, st_arr=st_arr, a_m=a_m, va=va, qs=qs, bs=bs, kn=kn,
        sub_tile=sub_tile, per=per, knots=knots, rank=rank, cfg=cfg)

    if rows_a == 1:
        s_bars, a_bar_w, dq_0, db_0, ds_0, dw_0, starts_bar, fixed_bar = one_group(
            tuple(mixed_sources._source_slice(s, None, None) for s in srcs),
            out_bar, shares, dots, rms_inv, stream_rms_inv, d_low,
            w_g=ws[0], q_g=q_mix[0], beta_g=None if betas_mix is None else betas_mix[0])
        d_q_mix = None if dq_0 is None else dq_0[None]
        d_betas_mix = None if db_0 is None else db_0[None]
        d_scores_grouped = None if ds_0 is None else ds_0[None]
        d_at_low = None if dw_0 is None else dw_0[None]
    else:
        def grp_src(src):
            if isinstance(src, mixed_sources.Partial):
                return (src.state.reshape(rows_a, per, cfg.width),
                        src.anchor.reshape(rows_a, per, cfg.width))
            return src.reshape(rows_a, per, cfg.width)

        def outer_body(carry, gx):
            src_g, d_o_g, sh_g, do_g, ri_g, sri_g, dl_g, w_g, q_g, beta_g = gx
            s_o, a_g, dq_g, db_g, ds_g, dw_g, st_g, fx_g = one_group(
                src_g, d_o_g, sh_g, do_g, ri_g, sri_g, dl_g, w_g=w_g, q_g=q_g, beta_g=beta_g)
            return (_add_opt(carry[0], a_g), carry[1] + st_g), (s_o, dq_g, db_g, ds_g, dw_g, fx_g)

        outer_in = (
            tuple(grp_src(s) for s in srcs), out_bar.reshape(rows_a, per, cfg.width),
            shares.reshape(rows_a, per, n), dots.reshape(rows_a, per, tail_n),
            rms_inv.reshape(rows_a, per, tail_n), stream_rms_inv.reshape(rows_a, per),
            None if d_low is None else d_low.reshape(rows_a, per, knots, rank), ws, q_mix, betas_mix,
        )
        (a_bar_w, starts_bar), (s_all, d_q_mix, d_betas_mix, d_scores_grouped, d_at_low, fx_all) = (
            jax.lax.scan(
                outer_body,
                (jnp.zeros(a_m.shape, cfg.wide) if cfg.need_a else None, jnp.zeros((n,), cfg.wide)),
                outer_in))
        s_bars = [
            mixed_sources.Partial(o.state.reshape(tokens, cfg.width), o.anchor.reshape(tokens, cfg.width))
            if isinstance(o, mixed_sources.Partial) else o.reshape(tokens, cfg.width)
            for o in s_all]
        fixed_bar = None if fx_all is None else fx_all.reshape(tokens, cfg.pre)

    queries_bar = ws.T @ d_q_mix if (cfg.need_queries and d_q_mix is not None) else jnp.zeros_like(qs)
    bias_bar = (None if bs is None else (
        jnp.einsum("ar,and->rnd", ws, d_betas_mix, preferred_element_type=cfg.wide)
        if (cfg.need_bias and d_betas_mix is not None) else jnp.zeros_like(bs)))
    known_bar = (None if kn is None else (
        ws.T @ d_scores_grouped if d_scores_grouped is not None else jnp.zeros_like(kn)))
    if cfg.weighed:
        w_bar = d_at_low if d_at_low is not None else jnp.zeros_like(ws)
        if d_q_mix is not None:
            w_bar = w_bar + d_q_mix @ qs.T
        if bs is not None and d_betas_mix is not None:
            w_bar = w_bar + jnp.einsum("and,rnd->ar", d_betas_mix, bs, preferred_element_type=cfg.wide)
        if kn is not None and d_scores_grouped is not None:
            w_bar = w_bar + d_scores_grouped @ kn.T
    else:
        w_bar = jnp.zeros_like(ws)
    return s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar


def _pull_token_shift(
    srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low, *,
    tokens: int, knots: int, rank: int, pull_row_bytes: int, cfg: _ShiftTileConfig,
) -> tuple:
    """Per-token (`per == 1`) L2-tiled pullback over `tokens` rows."""
    from . import mixed_sources

    n, tail_n = len(srcs), len(srcs) - cfg.pre
    tile = mixed_sources._tile_rows(tokens, pull_row_bytes)
    if tile >= tokens:
        raw_s, a_bar_w, q_bar, b_bar, k_bar, w_bar_c, starts_bar, fixed_bar = _shift_tile_pullback(
            srcs, tuple(mixed_sources._source_slice(s, None, None) for s in srcs),
            out_bar, shares, dots, rms_inv, stream_rms_inv, d_low, st_arr, a_m, va,
            w_c=ws, queries_w=qs, bias_w=bs, known_w=kn, q_group=None, beta_group=None, cfg=cfg)
        s_bars = [mixed_sources.Partial(o[0], o[1]) if isinstance(src, mixed_sources.Partial) else o
                  for src, o in zip(srcs, raw_s, strict=True)]
    else:
        blocks, rem = divmod(tokens, tile)
        full = blocks * tile
        init_carry = (
            jnp.zeros(a_m.shape, cfg.wide) if cfg.need_a else None,
            jnp.zeros_like(qs) if cfg.need_queries else None,
            jnp.zeros_like(bs) if (bs is not None and cfg.need_bias) else None,
            jnp.zeros_like(kn) if kn is not None else None,
            jnp.zeros((n,), cfg.wide),
        )

        def t_body(carry, sl):
            sp, w_c, d_o, sh, do, ri, sri, dl = sl
            out_s, a_p, q_p, b_p, k_p, w_p, st_p, fx_p = _shift_tile_pullback(
                srcs, sp, d_o, sh, do, ri, sri, dl, st_arr, a_m, va,
                w_c=w_c, queries_w=qs, bias_w=bs, known_w=kn, q_group=None, beta_group=None, cfg=cfg)
            return _add_opt_tuple(carry, (a_p, q_p, b_p, k_p, st_p)), (out_s, w_p, fx_p)

        slices = (
            tuple(mixed_sources._source_blocks(s, blocks, tile) for s in srcs),
            ws[:full].reshape(blocks, tile, knots), out_bar[:full].reshape(blocks, tile, cfg.width),
            shares[:full].reshape(blocks, tile, n), dots[:full].reshape(blocks, tile, tail_n),
            rms_inv[:full].reshape(blocks, tile, tail_n), stream_rms_inv[:full].reshape(blocks, tile),
            None if d_low is None else d_low[:full].reshape(blocks, tile, knots, rank),
        )
        carry, (s_outs, w_outs, fx_outs) = jax.lax.scan(t_body, init_carry, slices)
        if rem:
            t_s, a_t, q_t, b_t, k_t, w_t, st_t, fx_t = _shift_tile_pullback(
                srcs, tuple(mixed_sources._source_slice(s, full, None) for s in srcs),
                out_bar[full:], shares[full:], dots[full:], rms_inv[full:], stream_rms_inv[full:],
                None if d_low is None else d_low[full:], st_arr, a_m, va,
                w_c=ws[full:], queries_w=qs, bias_w=bs, known_w=kn, q_group=None, beta_group=None, cfg=cfg)
            carry = _add_opt_tuple(carry, (a_t, q_t, b_t, k_t, st_t))
            s_bars = _concat_sources(srcs, s_outs, t_s, full, cfg.width)
            w_bar_c = None if w_outs is None else jnp.concatenate([w_outs.reshape(full, knots), w_t], axis=0)
            fixed_bar = None if fx_outs is None else jnp.concatenate(
                [fx_outs.reshape(full, cfg.pre), fx_t], axis=0)
        else:
            s_bars = _concat_sources(srcs, s_outs, None, full, cfg.width)
            w_bar_c = None if w_outs is None else w_outs.reshape(full, knots)
            fixed_bar = None if fx_outs is None else fx_outs.reshape(full, cfg.pre)
        a_bar_w, q_bar, b_bar, k_bar, starts_bar = carry
    queries_bar = jnp.zeros_like(qs) if q_bar is None else q_bar
    bias_bar = None if bs is None else (jnp.zeros_like(bs) if b_bar is None else b_bar)
    known_bar = None if kn is None else (jnp.zeros_like(kn) if k_bar is None else k_bar)
    w_bar = jnp.zeros_like(ws) if w_bar_c is None else w_bar_c
    return s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar


def _adapted_shift_pulled(
    saved, _ops, cotangent, live, *,
    tokens: int, width: int, knots: int, rank: int, per: int, pre: int, scaled: bool,
    compute: jnp.dtype, wide: jnp.dtype, out_dtype: jnp.dtype, stated: bool,
    shifted_partial: bool, use_shifted: bool, interpret,
) -> tuple:
    """Unified reverse pass for `adapted_shift_bound` (row 18901): runs `gemm_t` for `dB`, `gemm` for
    `d_low`, and one L2-tiled pass over `sources` combining epilogue, scoring, RMSNorm, and `dA`."""
    from . import mixed_sources

    given, shares, dots, rms_inv, stream_rms_inv, low = saved
    (srcs, ws, st_f, st_arr, qs, bs, kn, va, a_m, b_m, fx) = given
    places = mixed_sources._leaf_places(given)
    need_sources = any(i in live for i in places[0])
    weighed = any(i in live for i in places[1])
    need_starts = (not stated) and any(i in live for i in places[3])
    need_queries = any(i in live for i in places[4])
    need_bias = bs is not None and any(i in live for i in places[5])
    need_known = kn is not None and any(i in live for i in places[6])
    need_a = any(i in live for i in places[8])
    need_b = any(i in live for i in places[9])
    need_fixed = fx is not None and any(i in live for i in places[10])

    out_bar = mixed_sources._zeroed(cotangent, (tokens, width))
    d_out_narrow = out_bar.astype(out_dtype)
    grad_dtype = jnp.promote_types(d_out_narrow.dtype, compute)
    low_flat = low.reshape(tokens, knots * rank)
    b_flat = b_m.astype(compute).reshape(knots * rank, width)
    if need_b:
        sizes_t = jnp.asarray([tokens], jnp.int32) if use_shifted else None
        b_bar = gemm.gemm_t(
            low_flat.astype(grad_dtype), d_out_narrow.astype(grad_dtype), sizes_t,
            out_dtype=grad_dtype, interpret_on_cpu=interpret is not None)[0].reshape(
                b_m.shape).astype(b_m.dtype)
    else:
        b_bar = jnp.zeros_like(b_m)

    need_low = need_sources or need_starts or need_a or weighed
    d_low = (gemm.gemm(
        d_out_narrow.astype(grad_dtype), b_flat.astype(grad_dtype), None,
        transpose_rhs=True, out_dtype=compute, interpret_on_cpu=interpret is not None,
    ).reshape(tokens, knots, rank) if need_low else None)
    state_bar = None if st_f is None else out_bar.astype(st_f.dtype)

    if not (need_sources or weighed or need_starts or need_queries or need_bias
            or need_known or need_a or need_fixed):
        found = (
            jax.tree.map(jnp.zeros_like, srcs), jnp.zeros_like(ws), state_bar,
            jnp.zeros_like(st_arr), jnp.zeros_like(qs),
            None if bs is None else jnp.zeros_like(bs),
            None if kn is None else jnp.zeros_like(kn),
            None if va is None else jnp.zeros_like(va),
            jnp.zeros_like(a_m), b_bar, None if fx is None else jnp.zeros_like(fx),
        )
        leaves_g = jax.tree.leaves(found)
        return tuple(leaves_g[i] for i in live)

    pull_row_bytes = (7 * width + 3 * knots * rank) * wide.itemsize + 2 * sum(
        mixed_sources._row_bytes(s) for s in srcs)
    cfg = _ShiftTileConfig(width, pre, scaled, compute, wide, shifted_partial,
                           need_a, need_queries, need_bias, weighed)
    if per > 1:
        s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar = _pull_grouped_shift(
            srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low,
            tokens=tokens, per=per, knots=knots, rank=rank, pull_row_bytes=pull_row_bytes, cfg=cfg)
    else:
        s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar = _pull_token_shift(
            srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low,
            tokens=tokens, knots=knots, rank=rank, pull_row_bytes=pull_row_bytes, cfg=cfg)

    a_bar = jnp.zeros_like(a_m) if a_bar_w is None else a_bar_w.astype(a_m.dtype)
    starts_out = jnp.zeros_like(st_arr) if stated else starts_bar.reshape(1, len(srcs)).astype(st_arr.dtype)
    found = (
        tuple(s_bars), w_bar.astype(ws.dtype), state_bar, starts_out,
        queries_bar.astype(qs.dtype),
        None if (bs is None or bias_bar is None) else bias_bar.astype(bs.dtype),
        None if (kn is None or known_bar is None) else known_bar.astype(kn.dtype),
        None if va is None else jnp.zeros_like(va),
        a_bar, b_bar,
        None if (fx is None or fixed_bar is None) else fixed_bar.astype(fx.dtype),
    )
    leaves_g = jax.tree.leaves(found)
    assert len(leaves_g) == len(jax.tree.leaves(given))
    return tuple(leaves_g[i] for i in live)


def adapted_shift_bound(
    values, at, state: jax.Array | None, starts, queries: jax.Array, bias: jax.Array | None,
    known: jax.Array | None, valid: jax.Array | None, adapter_a: jax.Array, adapter_b: jax.Array,
    fixed_scores: jax.Array | None, *, norm_eps: float, scaled: bool, shifted_partial: bool,
    use_shifted: bool, active_rows: int | None = None, interpret=None,
) -> jax.Array:
    """Unified forward and single-pass L2-tiled reverse for dense-epilogue adapted shifts (row 18901): runs
    factored scoring + `shifted`/`packed_shifted` forward without retaining full-width `normed`, and combines
    epilogue, scoring, RMSNorm, and adapter-A cotangents in one pass over `sources` alongside one `gemm_t`
    for `adapter_b` (`sizes=(1,)` when `use_shifted`, `None` otherwise)."""
    from . import mixed_sources

    values = tuple(values)
    leaf = mixed_sources._leaves(values[0])[0]
    lead, width, n = leaf.shape[:-1], leaf.shape[-1], len(values)
    knots, _, rank = adapter_a.shape
    compute = leaf.dtype
    wide = at_least_fp32(compute)
    anchored = bias is not None

    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(-1, width)

    sources = tuple(mixed_sources.Partial(*map(flat, v)) if isinstance(v, mixed_sources.Partial)
                    else flat(v) for v in values)
    tokens = mixed_sources._leaves(sources[0])[0].shape[0]
    weights, per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
    rows_a = weights.shape[0]
    stated = isinstance(starts, tuple)
    starts_arr = jnp.asarray(starts, wide).reshape(1, n)
    state_flat = None if (shifted_partial or state is None) else flat(state)
    if shifted_partial:
        last_source = sources[-1]
        assert isinstance(last_source, mixed_sources.Partial)
        out_dtype = jnp.dtype(last_source.state.dtype)
    else:
        out_dtype = jnp.dtype(wide if state is None else state.dtype)
    fixed_flat = (None if fixed_scores is None
                  else jnp.asarray(fixed_scores, wide).reshape(tokens, fixed_scores.shape[-1]))
    pre = 0 if fixed_flat is None else fixed_flat.shape[-1]
    ops = (sources, weights, state_flat, starts_arr, queries.astype(wide),
           None if bias is None else bias.astype(wide),
           None if known is None else known.astype(wide),
           None if valid is None else jnp.asarray(valid, wide),
           adapter_a, adapter_b, fixed_flat)

    def meaning(*given):
        (srcs, ws, st_f, st_arr, qs, bs, kn, va, a_m, b_m, fx) = given
        shares, normed, *_ = mixed_sources._factored_read(
            srcs, ws, per, qs, starts=st_arr[0], known=kn, valid=va, norm_eps=norm_eps,
            scaled=scaled, anchored=anchored, dtype=compute, fixed_scores=fx)
        assert normed is not None
        vals = [mixed_sources._whole(s) for s in srcs]
        departed = mixed_sources._portable_departure_from_shares(
            vals, st_arr[0], shares, mixed_sources._flat_mixer(ws, per, wide), bias=bs)
        low_raw = computed_einsum("td,rdk->trk", normed, a_m, dtype=compute)
        low = low_raw * mixed_sources._expanded_rows(per, ws)[..., None]
        departed = departed + computed_einsum("trk,rkd->td", low, b_m, dtype=compute)
        held = srcs[-1].state if shifted_partial else st_f
        return ((held.astype(wide) + departed) if held is not None else departed).astype(out_dtype)

    def forward(*given):
        (srcs, ws, st_f, st_arr, qs, bs, kn, va, a_m, b_m, fx) = given
        shares, normed, dots, rms_inv, stream_rms_inv = mixed_sources._factored_read(
            srcs, ws, per, qs, starts=st_arr[0], known=kn, valid=va, norm_eps=norm_eps,
            scaled=scaled, anchored=anchored, dtype=compute, fixed_scores=fx)
        assert normed is not None and stream_rms_inv is not None
        low_raw = computed_einsum("td,rdk->trk", normed, a_m, dtype=compute)
        low = (low_raw * mixed_sources._expanded_rows(per, ws)[..., None]).astype(compute)
        held = srcs[-1].state if shifted_partial else st_f
        if use_shifted:
            formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v for v in srcs)
            betas = None if bs is None else jnp.einsum("ar,rnd->and", ws, bs)
            out = shifted(
                formed, shares, low.reshape(tokens, knots * rank), b_m.reshape(knots * rank, width),
                starts=starts if stated else st_arr[0], betas=betas, state=held,
                interpret_on_cpu=interpret is not None)
        else:
            at_packed = (ws[0] if rows_a == 1
                         else (ws if per == 1 else mixed_sources._expanded_rows(per, ws)))
            out = packed_shifted(
                srcs, at_packed, shares, starts if stated else st_arr[0], bs, low, b_m, state=held,
                active_rows=active_rows, interpret=interpret)
        return out, (given, shares, dots, rms_inv, stream_rms_inv, low)

    def value(*given):
        return forward(*given)[0]

    pulled = functools.partial(
        _adapted_shift_pulled, tokens=tokens, width=width, knots=knots, rank=rank, per=per, pre=pre,
        scaled=scaled, compute=compute, wide=wide, out_dtype=out_dtype, stated=stated,
        shifted_partial=shifted_partial, use_shifted=use_shifted, interpret=interpret)
    call = bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(value, forward=forward, pulled=pulled))
    return call(*ops).reshape(*lead, width)
