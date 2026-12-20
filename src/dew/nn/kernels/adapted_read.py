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


def _dense_epilogue_cheaper(knots: int, count: int, tokens: int, width: int, leaves: int,
                            extra_state: bool, compute: jnp.dtype, wide: jnp.dtype,
                            out_dtype: jnp.dtype) -> bool:
    """Whether computing all `knots` packed bias rows in `gemm.gemm`'s epilogue is no slower than writing
    the wide tensor-core adapter product `[tokens, width]` once and running sparse 2-active-knot
    interpolation (`TableMix.fold`) in a `row_walk`."""
    if knots <= 2:
        return True
    from dew._rime import facts as cost

    from . import generation

    target = generation.gpu_target()
    rated = cost.rates(target, device=True)
    if not rated.cuda or not rated.device:
        return True
    elements = tokens * width
    launch = target.launch_seconds or 0.0
    base_bytes = (leaves + int(extra_state)) * elements * compute.itemsize + elements * out_dtype.itemsize
    acc_bytes = elements * wide.itemsize
    dense_alu_s = knots * count * 2.0 * elements / rated.cuda
    sparse_alu_s = 2 * count * 2.0 * elements / rated.cuda
    fused_s = max(base_bytes / rated.device, dense_alu_s) + launch
    split_s = (acc_bytes / rated.device + launch
               + max((base_bytes + acc_bytes) / rated.device, sparse_alu_s) + launch)
    return fused_s <= split_s


def packed_shifted(values, at, shares, starts, bias, low, adapter_b, *, state=None,
                   interpret=None) -> jax.Array:
    """Adapted packed-document shift on the shared GEMM contraction (`gemm.gemm`): multiplies `low`
    `[..., r, k]` by `adapter_b` `[r, k, D]` under the ambient matmul precision policy (`operand_precision`)
    on tensor cores. When dense `r`-knot bias interpolation fits under the launch's memory floor
    (`_dense_epilogue_cheaper`), folds compact `bias` `[r·n, D]` (`('whole', 'columns')`), knot weights
    `[r, T]` (`('whole', 'rows')`), `shares` `[n, T]`, and sources in exact FP32 inside `gemm.gemm`'s
    column-local store epilogue (`_packed_shift`); when large sparse knot counts make dense epilogue ALU
    costlier than one `[T, D]` pass, keeps `low @ adapter_b` on tensor-core `gemm.gemm` and runs zero-knot-
    skipping `TableMix.fold` (`_sparse_anchored_shift`)."""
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

    if anchored and not _dense_epilogue_cheaper(knots, count, tokens, width, len(leaves), extra_state,
                                                compute, wide, out_dtype):
        weights, per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
        starts_row = jnp.asarray(starts, wide).reshape(1, count)
        bias_wide = jnp.asarray(bias, wide)
        state_flat = flat(state) if extra_state and state is not None else None
        acc = gemm.gemm(low_flat, adapter_b_flat, None, out_dtype=wide,
                        interpret_on_cpu=bool(interpret))
        out = _sparse_anchored_shift(
            sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat,
            width=width, count=count, knots=knots, per=per, state_is_partial=state_is_partial,
            out_dtype=out_dtype, interpret=interpret)
        return out.reshape(*lead, width)

    sides: list[Side] = []
    if extra_state:
        assert state is not None
        sides.append(Side(flat(state), ("rows", "columns")))
    if anchored:
        weights, per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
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
    for source in sources:
        if isinstance(source, mixed_sources.Partial):
            sides.append(Side(source.state, ("rows", "columns")))
            sides.append(Side(source.anchor, ("rows", "columns")))
        else:
            sides.append(Side(source, ("rows", "columns")))

    shift = functools.partial(
        _packed_shift, partials=partials, stated=extra_state, state_is_partial=state_is_partial,
        anchored=anchored, folded=folded)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), tuple(sides))
    out = gemm.gemm(low_flat, adapter_b_flat, None, epilogue=epilogue, out_dtype=out_dtype,
                    interpret_on_cpu=bool(interpret))
    return out.reshape(*lead, width)


def _sparse_anchored_shift(sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat, *,
                           width: int, count: int, knots: int, per: int, state_is_partial: bool,
                           out_dtype: jnp.dtype, interpret) -> jax.Array:
    """Sparse zero-knot-skipping `row_walk` (`TableMix.fold`) combining pre-computed tensor-core adapter
    output `acc` with anchored per-knot `bias` and sources, bound with its compact row/table VJP."""
    from dew.nn.derivatives import Realization, Statement, bind

    from . import mixed_sources
    from .templates import rows

    wide = bias_wide.dtype
    leaves = mixed_sources._rowed(sources)
    extra_state = state_flat is not None

    def meaning(sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat):
        vals = [mixed_sources._whole(src) for src in sources]
        departed = mixed_sources._portable_departure_from_shares(
            vals, starts_row[0], shares_flat, mixed_sources._flat_mixer(weights, per, wide), bias=bias_wide)
        departed = departed + acc.astype(wide)
        if state_flat is not None:
            departed = mixed_sources._wide(state_flat) + departed
        elif state_is_partial:
            departed = mixed_sources._wide(sources[-1].state) + departed
        return departed.astype(out_dtype)

    walk = rows.ColumnWalk(rowed=(1,) * (len(leaves) + 1 + extra_state), scalars=(count, count), tables=(),
                           outputs=((1, out_dtype),), sums=0, accumulated=(), held=3)
    if not mixed_sources.walks(sources, interpret) or rows.row_walked(width, walk) is None:
        return meaning(sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat)

    def walked_fn(sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat):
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

        return rows.row_walk(rowed_args, (shares_flat, starts_row), None, finished, walk, width=width,
                             name="mixed_anchored_shift", interpret=interpret,
                             weighted=(weights, (bias_wide.reshape(knots, count * width),))).outputs[0]

    def forward(*ops):
        return walked_fn(*ops), ops

    def pulled(saved, _ops, cotangent, live):
        weighed = any(index in live for index in mixed_sources._leaf_places(saved)[1])
        found = _sparse_anchored_reverse(
            saved, cotangent, width=width, count=count, knots=knots, per=per,
            state_is_partial=state_is_partial, weighed=weighed, interpret=interpret)
        if found is None:
            found = jax.vjp(meaning, *saved)[1](cotangent)
        leaves_grad = jax.tree.leaves(found)
        return tuple(leaves_grad[index] for index in live)

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(walked_fn, launch=True, forward=forward, pulled=pulled))(
        sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat)


def _sparse_anchored_reverse(operands, cotangent, *, width: int, count: int, knots: int, per: int,
                             state_is_partial: bool, weighed: bool, interpret) -> tuple | None:
    """Compact sparse `TableMix.fold` VJP of `_sparse_anchored_shift`: returns `out_bar.astype(acc.dtype)`
    straight into `gemm.gemm`'s tensor-core backward without materializing `[R, n, D]` intermediates."""
    from . import mixed_sources
    from .templates import rows

    sources, weights, shares_flat, starts_row, bias_wide, acc, state_flat = operands
    leaves = mixed_sources._rowed(sources)
    rows_count = leaves[0].shape[0]
    out_bar = mixed_sources._zeroed(cotangent, (rows_count, width))
    walk = rows.ColumnWalk(
        rowed=(*(1,) * len(leaves), 1), scalars=(count, count), tables=(),
        outputs=tuple((1, leaf.dtype) for leaf in leaves), sums=2 * count, accumulated=(), held=3)
    if rows.row_walked(width, walk, kept=count) is None:
        return None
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
    acc_bar = out_bar.astype(acc.dtype)
    state_bar = None if state_flat is None else out_bar.astype(state_flat.dtype)
    return (source_bars, weights_bar, shares_bar, starts_bar, bias_bar, acc_bar, state_bar)


def _packed_shift(acc: jax.Array, *sides, partials: tuple[bool, ...], stated: bool,
                  state_is_partial: bool, anchored: bool, folded: tuple[float, ...] | None) -> jax.Array:
    """`packed_shifted`'s epilogue on a tile: interpolates packed per-knot bias tables in exact FP32
    (`tables[k * n + s]` weighed by `weights[k]`), folds `Partial(state, anchor)` sources in registers, adds
    the contraction accumulator `acc`, and adds the shifted state before the launch's single rounding."""
    from . import mixed_sources

    given = iter(sides)
    state = next(given) if stated else None
    tables = next(given) if anchored else ()
    weights = next(given) if anchored else ()
    shares = next(given)
    offsets = next(given) if anchored and folded is None else ()
    wide = shares[0].dtype
    count = len(partials)
    departed = acc.astype(wide)
    if state is not None:
        departed = state.astype(wide) + departed

    def next_source(is_partial: bool) -> tuple[jax.Array, jax.Array | None]:
        if is_partial:
            raw_state = next(given)
            part_state = raw_state.astype(wide)
            return mixed_sources.partial_offset(part_state, next(given), raw_state.dtype, wide), part_state
        return next(given).astype(wide), None

    if anchored and len(weights) > count:
        assert weights and tables
        scaled: list[jax.Array] = []
        for source, is_partial in enumerate(partials):
            value, part_state = next_source(is_partial)
            if state_is_partial and source == count - 1:
                assert part_state is not None
                departed = part_state + departed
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
        value, part_state = next_source(is_partial)
        if state_is_partial and source == count - 1:
            assert part_state is not None
            departed = part_state + departed
        if anchored:
            assert weights and tables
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
