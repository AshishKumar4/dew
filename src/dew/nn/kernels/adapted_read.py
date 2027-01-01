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
time rows vary per token (a packed batch's document times, `adapted_shift_bound`), the second projection
stays on the same tensor-core contraction while compact packed `bias` (`('whole', 'columns')`), knot weights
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
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.precision import at_least_fp32, computed_dot, float32_dot_general, operand_precision

from . import gemm
from ._gemm.hooks import ColumnLocal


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
    # `gemm._held`), every group the one matrix (`grouped_rows.shares_matrix`): its groups the epilogue's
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


@dataclasses.dataclass(frozen=True)
class _ShiftPlan:
    """The static facts of a shift. Sources, weights and dynamic starts are arguments of its bound
    functions so a cached trace never holds a previous call's operands."""

    lead: tuple[int, ...]
    width: int
    count: int
    knots: int
    rank: int
    compute: jnp.dtype
    wide: jnp.dtype
    out_dtype: jnp.dtype
    anchored: bool
    state_is_partial: bool
    extra_state: bool
    partials: tuple[bool, ...]
    tokens: int
    device_rows: int
    """The rows a device holds of its sources as they were placed (`mixed_sources._source_rows`), before
    they were flattened: what its XLA mixes of knots are sized by."""
    per: int


def _prepare_shift(values, at, bias, adapter_b, *, state=None) -> tuple[_ShiftPlan, tuple, jax.Array]:
    """Flatten `values` and compute `row_weights` once."""
    from . import mixed_sources

    values = tuple(values)
    leaf = mixed_sources._leaves(values[0])[0]
    lead, width, count = leaf.shape[:-1], leaf.shape[-1], len(values)
    knots, rank = adapter_b.shape[0], adapter_b.shape[1]
    wide = at_least_fp32(leaf.dtype)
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
    weights, per = mixed_sources.row_weights(jnp.asarray(at, wide), lead, knots)
    plan = _ShiftPlan(
        lead=lead, width=width, count=count, knots=knots, rank=rank, compute=compute, wide=wide,
        out_dtype=out_dtype, anchored=anchored, state_is_partial=state_is_partial, extra_state=extra_state,
        partials=partials, tokens=tokens, device_rows=mixed_sources._source_rows(values), per=per)
    return plan, sources, weights


def _packed_shifted_with_plan(prep: _ShiftPlan, sources, weights, shares, starts, bias, low, adapter_b, *,
                              state=None, interpret=None) -> jax.Array:
    """Execute the shift of `prep`'s operands (`_prepare_shift`) without re-flattening them."""
    from . import mixed_sources

    width, count, knots, rank = prep.width, prep.count, prep.knots, prep.rank
    wide, compute, out_dtype = prep.wide, prep.compute, prep.out_dtype
    tokens = prep.tokens
    shares_flat = jnp.asarray(shares, wide).reshape(tokens, count)
    low_flat = jnp.asarray(low, compute).reshape(tokens, knots * rank)
    adapter_b_flat = jnp.asarray(adapter_b, compute).reshape(knots * rank, width)
    folded = starts if isinstance(starts, tuple) else None
    weighed = None if folded is not None else jnp.asarray(starts, wide).reshape(1, count)

    sides: list[Side] = []
    if prep.extra_state:
        assert state is not None
        sides.append(Side(state.reshape(-1, width), ("rows", "columns")))
    elif prep.state_is_partial:
        assert isinstance(sources[-1], mixed_sources.Partial)
        sides.append(Side(sources[-1].state, ("rows", "columns")))
    single_knot = False
    grouped_betas = False
    if prep.anchored:
        per = prep.per
        if weights.shape[0] == 1:
            # Scalar or single-batch-row `at` (`R_a == 1`): mix `weights` and `bias` in FP32 elementwise
            # (`knot_mix`) once instead of mixing `r` knots per token in the epilogue (rows 18759, 21544).
            single_betas = mixed_sources.knot_mix(weights, jnp.asarray(bias, wide)).reshape(count, width)
            sides.append(Side(single_betas, ("whole", "columns")))
            single_knot = True
        elif per > 1:
            # Batch-row `at` (`[B, 1, r]` with `B > 1`): mix `weights` and `bias` in FP32 elementwise
            # (`knot_mix`) into `[B, n, D]` once and pass compact `("groups", "columns")` sides over a
            # shared `[1, r·k, D]` matrix via `rime.grouped_gmm` `shared_matrix` (rows 20922, 21544).
            betas = mixed_sources.knot_mix(weights, jnp.asarray(bias, wide))
            sides.extend(Side(betas[:, at], ("groups", "columns")) for at in range(count))
            grouped_betas = True
        else:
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
            if not (prep.state_is_partial and position == count - 1):
                sides.append(Side(source.state, ("rows", "columns")))
            sides.append(Side(source.anchor, ("rows", "columns")))
        else:
            sides.append(Side(source, ("rows", "columns")))

    shift = functools.partial(
        _packed_shift, partials=prep.partials, stated=prep.extra_state,
        state_is_partial=prep.state_is_partial, anchored=prep.anchored, single_knot=single_knot,
        grouped_betas=grouped_betas, folded=folded)
    epilogue = Hook(ColumnLocal(shift, rows_local=True), tuple(sides))
    if grouped_betas:
        sizes = np.full((weights.shape[0],), prep.per, np.int32)
        return gemm.gemm(low_flat, adapter_b_flat[None], sizes, epilogue=epilogue, out_dtype=out_dtype,
                         interpret_on_cpu=bool(interpret))
    return gemm.gemm(low_flat, adapter_b_flat, None, epilogue=epilogue, out_dtype=out_dtype,
                     interpret_on_cpu=bool(interpret))


def _packed_shift(acc: jax.Array, *sides, partials: tuple[bool, ...], stated: bool,
                  state_is_partial: bool, anchored: bool, single_knot: bool = False,
                  grouped_betas: bool = False, folded: tuple[float, ...] | None) -> jax.Array:
    """Packed-shift epilogue on a tile: interpolates packed per-knot bias tables in exact FP32
    (`tables[k * n + s]` weighed by `weights[k]`, pre-contracted `tables[s]` when `single_knot`, or
    per-group `("groups", "columns")` `tables[s]` when `grouped_betas`), folds `Partial(state, anchor)`
    sources in registers, adds the contraction accumulator `acc`, and adds the shifted state before the
    launch's single rounding."""
    from . import mixed_sources

    given = iter(sides)
    state = next(given) if (stated or state_is_partial) else None
    count = len(partials)
    tables = (tuple(next(given) for _ in range(count)) if grouped_betas
              else next(given) if anchored else ())
    weights = next(given) if anchored and not (single_knot or grouped_betas) else ()
    shares = next(given)
    offsets = next(given) if anchored and folded is None else ()
    wide = shares[0].dtype
    departed = acc.astype(wide)
    if state is not None:
        departed = state.astype(wide) + departed

    def next_source(index: int, is_partial: bool) -> jax.Array:
        if is_partial:
            raw_state = state if (state_is_partial and index == count - 1) else next(given)
            assert raw_state is not None
            return mixed_sources.partial_offset(raw_state.astype(wide), next(given), raw_state.dtype, wide)
        return next(given).astype(wide)

    if anchored and not (single_knot or grouped_betas) and len(weights) > count:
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
            if grouped_betas:
                mixed = tables[source]
            elif single_knot:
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
    knots: int
    rank: int
    pre: int
    scaled: bool
    compute: jnp.dtype
    wide: jnp.dtype
    shifted_partial: bool
    need_a: bool
    need_queries: bool
    need_bias: bool
    need_starts: bool
    weighed: bool


def _flat_adapter_a(adapter_a: jax.Array) -> jax.Array:
    """Pack `[knots, width, rank]` adapter-A weights to contiguous 2D `[width, knots * rank]` once outside
    row-tile loops so every forward/backward contraction runs as a 2D GEMM with contiguous axes."""
    knots, width, rank = adapter_a.shape
    return jnp.swapaxes(adapter_a, 0, 1).reshape(width, knots * rank)


def _shift_epilogue_tile(
    vals: list[jax.Array], d_out_w: jax.Array, shares_c: jax.Array, starts_row: jax.Array, *,
    w_c: jax.Array, bias_w: jax.Array | None, beta_group: jax.Array | None,
    w_part: jax.Array | None, grouped: bool, cfg: _ShiftTileConfig,
) -> tuple[jax.Array, list[jax.Array], list[jax.Array], jax.Array | None]:
    """Per-tile epilogue cotangents `(d_shares_c, st_parts, b_parts, w_part)`: each source's share's one row
    reduction (`starts + bias` weighing its product with the output's cotangent, its bias at the tile's rows
    `_bias_rows`), and its start's sum (`st_parts`) where the starts take a cotangent (`need_starts`)
    alone."""
    d_shares_list: list[jax.Array] = []
    st_parts: list[jax.Array] = []
    b_parts: list[jax.Array] = []
    for pos, v_c in enumerate(vals):
        ov = d_out_w * v_c
        if bias_w is not None:
            beta_s = _bias_rows(w_c, bias_w, beta_group, pos)
            if grouped:
                if cfg.need_bias or cfg.weighed:
                    b_parts.append(jnp.sum(shares_c[:, pos:pos + 1] * ov, axis=0))
            else:
                from . import mixed_sources

                prec = mixed_sources.knot_precision()
                if cfg.need_bias:
                    b_parts.append(jnp.einsum("tr,td->rd", w_c * shares_c[:, pos:pos + 1], ov,
                                              precision=prec, preferred_element_type=cfg.wide))
                if w_part is not None:
                    w_part = w_part + shares_c[:, pos:pos + 1] * jnp.einsum(
                        "td,rd->tr", ov, bias_w[:, pos, :], precision=prec,
                        preferred_element_type=cfg.wide)
            d_shares_list.append(jnp.sum(ov * (starts_row[0, pos] + beta_s), axis=-1))
            if cfg.need_starts:
                st_parts.append(jnp.sum((shares_c[:, pos] - 1.0) * jnp.sum(ov, axis=-1)))
        else:
            dot_ov = jnp.sum(ov, axis=-1)
            d_shares_list.append(dot_ov)
            if cfg.need_starts:
                st_parts.append(-jnp.sum(dot_ov))
    return jnp.stack(d_shares_list, axis=-1), st_parts, b_parts, w_part


def _bias_rows(w_c: jax.Array, bias_w: jax.Array, beta_group: jax.Array | None, pos: int) -> jax.Array:
    """Source `pos`'s bias at a tile's rows: its group's `[1, D]` row where the rows share their weights
    (`beta_group`), else each row's elementwise mix (`mixed_sources.knot_mix`) of the bias's table by its
    weights `w_c` (`[rows, knots]`)."""
    from . import mixed_sources

    if beta_group is not None:
        return beta_group[pos][None, :]
    return mixed_sources.knot_mix(w_c, bias_w[:, pos, :])


def _shift_adapter_tile(
    vals: list[jax.Array], d_low_c: jax.Array | None, starts_row: jax.Array, sri_c: jax.Array,
    a_flat: jax.Array, *, w_c: jax.Array, grouped: bool, cfg: _ShiftTileConfig,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Per-tile adapter-A and stream-norm pullback `(a_part, d_stream_c, w_part)` using canonical
    `mixed_sources.normalized_stream_tile` reconstruction so forward and recomputation round identically."""
    from . import mixed_sources

    if d_low_c is None:
        return None, None, (jnp.zeros_like(w_c) if cfg.weighed else None)
    starts_list = [starts_row[0, pos] for pos in range(len(vals))]
    stream_c = mixed_sources._weighed(starts_list, vals)
    normed_c = mixed_sources.normalized_stream_tile(stream_c, sri_c[:, None], dtype=cfg.compute)
    d_low_w = d_low_c.astype(cfg.compute).astype(cfg.wide)
    d_low_raw_c = (d_low_w * (w_c[None, :, None] if grouped else w_c[..., None])).astype(cfg.compute)
    d_low_flat = d_low_raw_c.reshape(d_low_raw_c.shape[0], -1)
    a_flat_c = a_flat.astype(cfg.compute)
    prec = operand_precision(cfg.compute)
    a_part = (float32_dot_general(normed_c, d_low_flat, (((0,), (0,)), ((), ())),
                                  precision=prec, preferred_element_type=cfg.wide)
              if cfg.need_a else None)
    d_normed_c = float32_dot_general(
        d_low_flat, a_flat_c, (((1,), (1,)), ((), ())),
        precision=prec, preferred_element_type=cfg.wide).astype(cfg.compute).astype(cfg.wide)
    d_stream_c = mixed_sources._stream_pullback(d_normed_c, stream_c, sri_c)
    if not cfg.weighed:
        return a_part, d_stream_c, None
    low_raw_c = computed_dot(normed_c, a_flat_c, dtype=cfg.compute).reshape(
        normed_c.shape[0], cfg.knots, cfg.rank)
    w_per_tok = jnp.sum(d_low_w * low_raw_c, axis=-1)
    return a_part, d_stream_c, (jnp.sum(w_per_tok, axis=0) if grouped else w_per_tok)


def _shift_tile_pullback(
    sources: Sequence, d_out_c: jax.Array, shares_c: jax.Array,
    dots_c: jax.Array, rms_inv_c: jax.Array, sri_c: jax.Array, d_low_c: jax.Array | None,
    starts_row: jax.Array, a_flat: jax.Array, valid_w: jax.Array | None, *,
    w_c: jax.Array, queries_w: jax.Array, bias_w: jax.Array | None, known_w: jax.Array | None,
    q_group: jax.Array | None, beta_group: jax.Array | None, cfg: _ShiftTileConfig,
) -> tuple:
    """One pullback over `sources`' rows, every row or a trip's (`mixed_sources.over_row_tiles`), combining
    adapted epilogue (its bias's table mixed), scoring, RMSNorm, and adapter-A cotangents in
    one pass over them (rows 18901, 19476, 19479): zero saved `[R, D]` `normed` and zero duplicate
    full-width source cotangent joins."""
    from . import mixed_sources

    n, grouped = len(sources), q_group is not None
    d_out_w = d_out_c.astype(cfg.wide)
    vals = [mixed_sources.wide_source(src, cfg.wide) for src in sources]
    a_part, d_stream_c, w_part = _shift_adapter_tile(
        vals, d_low_c, starts_row, sri_c, a_flat, w_c=w_c, grouped=grouped, cfg=cfg)

    d_shares_c, st_parts, b_parts, w_part = _shift_epilogue_tile(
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
        need_q = cfg.need_queries or cfg.weighed
        k_part = jnp.sum(d_scores_c, axis=0) if (known_w is not None or cfg.weighed) else None
        q_rows_c = q_group[None, :]
    else:
        need_q = cfg.need_queries
        prec = mixed_sources.knot_precision()
        k_part = (jnp.matmul(w_c.T, d_scores_c, precision=prec, preferred_element_type=cfg.wide)
                  if known_w is not None else None)
        if w_part is not None and known_w is not None:
            w_part = w_part + jnp.matmul(d_scores_c, known_w.T, precision=prec,
                                         preferred_element_type=cfg.wide)
        q_rows_c = mixed_sources.knot_mix(w_c, queries_w)

    need_q_acc = need_q or (not grouped and w_part is not None)
    q_acc: jax.Array | None = None
    out_sources = []
    for pos, (src, v_c) in enumerate(zip(sources, vals, strict=True)):
        beta_s = None if bias_w is None else _bias_rows(w_c, bias_w, beta_group, pos)
        share = shares_c[:, pos:pos + 1]
        dv = (share - starts_row[0, pos] if beta_s is None
              else share * (starts_row[0, pos] + beta_s) - starts_row[0, pos]) * d_out_w
        if d_stream_c is not None:
            dv = dv + starts_row[0, pos] * d_stream_c
            if cfg.need_starts:
                st_parts[pos] = st_parts[pos] + jnp.sum(d_stream_c * v_c)
        if pos >= cfg.pre:
            dv, q_acc = mixed_sources.score_source_cotangent(
                dv, v_c, q_rows_c, cd_c, cr_c, pos - cfg.pre, q_acc, need_q_acc=need_q_acc)
        if cfg.shifted_partial and pos == n - 1:
            assert isinstance(src, mixed_sources.Partial)
            out_sources.append(mixed_sources.Partial((dv + d_out_w).astype(src.state.dtype),
                                                     (-dv).astype(src.anchor.dtype)))
        else:
            out_sources.append(mixed_sources.cast_source_bar(src, dv))

    q_part, w_q_part = mixed_sources.contract_query_cotangents(
        q_acc, w_c, queries_w, wide=cfg.wide, need_q=need_q,
        need_w=(not grouped and w_part is not None), grouped=grouped)
    if w_part is not None and w_q_part is not None:
        w_part = w_part + w_q_part

    b_out = jnp.stack(b_parts, axis=0 if grouped else 1) if b_parts else None
    st_out = jnp.stack(st_parts) if st_parts else None
    return tuple(out_sources), a_part, q_part, b_out, k_part, w_part, st_out, d_fixed_c


def _pull_one_group(
    group: Sequence, d_out_g, sh_g, do_g, ri_g, sri_g, dl_g, *,
    w_g, q_g, beta_g, st_arr, a_m, va, qs, bs, kn, cfg: _ShiftTileConfig,
) -> tuple:
    """The pullback of one weight-sharing group of `per` rows (`per > 1`), a tile of its rows a trip
    (`mixed_sources.over_row_tiles`, `fitting_tile`)."""
    from . import mixed_sources

    def pull(rowed):
        sources, d_o, sh, do, ri, sri, dl = rowed
        out_s, *parts, fx_p = _shift_tile_pullback(
            sources, d_o, sh, do, ri, sri, dl, st_arr, a_m, va, w_c=w_g, queries_w=qs, bias_w=bs, known_w=kn,
            q_group=q_g, beta_group=beta_g, cfg=cfg)
        return tuple(parts), (out_s, fx_p)

    rowed = (tuple(group), d_out_g, sh_g, do_g, ri_g, sri_g, dl_g)
    parts, (s_out, fx_g) = mixed_sources.over_row_tiles(pull, rowed)
    return (list(s_out), *parts, fx_g)


def _pull_grouped_shift(
    srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low, *,
    tokens: int, per: int, knots: int, rank: int, cfg: _ShiftTileConfig,
) -> tuple:
    """Group-shared (`per > 1`) pullback over `rows_a` groups, a trip a group (`_pull_one_group`)."""
    from . import mixed_sources

    rows_a, n, tail_n = ws.shape[0], len(srcs), len(srcs) - cfg.pre
    q_mix = mixed_sources.knot_mix(ws, qs)
    betas_mix = None if bs is None else mixed_sources.knot_mix(ws, bs)
    one_group = functools.partial(_pull_one_group, st_arr=st_arr, a_m=a_m, va=va, qs=qs, bs=bs, kn=kn,
                                  cfg=cfg)

    def pull(rowed):
        group, d_o_g, sh_g, do_g, ri_g, sri_g, dl_g, w_g, q_g, beta_g = jax.tree.map(
            lambda leaf: leaf[0], rowed)
        s_o, a_g, dq_g, db_g, ds_g, dw_g, st_g, fx_g = one_group(
            group, d_o_g, sh_g, do_g, ri_g, sri_g, dl_g, w_g=w_g, q_g=q_g, beta_g=beta_g)
        return (a_g, st_g), jax.tree.map(lambda leaf: leaf[None], (s_o, dq_g, db_g, ds_g, dw_g, fx_g))

    def grouped(leaf, *trailing):
        return leaf.reshape(rows_a, per, *trailing)

    rowed = (tuple(jax.tree.map(lambda leaf: grouped(leaf, cfg.width), s) for s in srcs),
             grouped(out_bar, cfg.width), grouped(shares, n), grouped(dots, tail_n), grouped(rms_inv, tail_n),
             grouped(stream_rms_inv), None if d_low is None else grouped(d_low, knots, rank), ws, q_mix,
             betas_mix)
    (a_bar_w, starts_bar), (s_all, d_q_mix, d_betas_mix, d_scores_grouped, d_at_low, fx_all) = (
        mixed_sources.over_row_tiles(pull, rowed, 1))
    s_bars = [jax.tree.map(lambda leaf: leaf.reshape(tokens, cfg.width), o) for o in s_all]
    fixed_bar = None if fx_all is None else fx_all.reshape(tokens, cfg.pre)

    prec = mixed_sources.knot_precision()
    queries_bar = (jnp.matmul(ws.T, d_q_mix, precision=prec, preferred_element_type=cfg.wide)
                   if (cfg.need_queries and d_q_mix is not None) else jnp.zeros_like(qs))
    bias_bar = (None if bs is None else (
        jnp.einsum("ar,and->rnd", ws, d_betas_mix, precision=prec, preferred_element_type=cfg.wide)
        if (cfg.need_bias and d_betas_mix is not None) else jnp.zeros_like(bs)))
    known_bar = (None if kn is None else (
        jnp.matmul(ws.T, d_scores_grouped, precision=prec, preferred_element_type=cfg.wide)
        if d_scores_grouped is not None else jnp.zeros_like(kn)))
    if cfg.weighed:
        w_bar = d_at_low if d_at_low is not None else jnp.zeros_like(ws)
        if d_q_mix is not None:
            w_bar = w_bar + jnp.matmul(d_q_mix, qs.T, precision=prec,
                                       preferred_element_type=cfg.wide)
        if bs is not None and d_betas_mix is not None:
            w_bar = w_bar + jnp.einsum("and,rnd->ar", d_betas_mix, bs, precision=prec,
                                       preferred_element_type=cfg.wide)
        if kn is not None and d_scores_grouped is not None:
            w_bar = w_bar + jnp.matmul(d_scores_grouped, kn.T, precision=prec,
                                       preferred_element_type=cfg.wide)
    else:
        w_bar = jnp.zeros_like(ws)
    return s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar


def _pull_token_shift(
    srcs, ws, st_arr, qs, bs, kn, va, a_m, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low, *,
    tokens: int, cfg: _ShiftTileConfig,
) -> tuple:
    """Per-token (`per == 1`) pullback over `tokens` rows, a tile of them a trip
    (`mixed_sources.over_row_tiles`, `fitting_tile`)."""
    from . import mixed_sources

    def pull(rowed):
        sources, w_c, d_o, sh, do, ri, sri, dl = rowed
        out_s, a_p, q_p, b_p, k_p, w_p, st_p, fx_p = _shift_tile_pullback(
            sources, d_o, sh, do, ri, sri, dl, st_arr, a_m, va, w_c=w_c, queries_w=qs, bias_w=bs, known_w=kn,
            q_group=None, beta_group=None, cfg=cfg)
        return (a_p, q_p, b_p, k_p, st_p), (out_s, w_p, fx_p)

    rowed = (tuple(srcs), ws, out_bar, shares, dots, rms_inv, stream_rms_inv, d_low)
    (a_bar_w, q_bar, b_bar, k_bar, starts_bar), (s_bars, w_bar_c, fixed_bar) = mixed_sources.over_row_tiles(
        pull, rowed)
    queries_bar = jnp.zeros_like(qs) if q_bar is None else q_bar
    bias_bar = None if bs is None else (jnp.zeros_like(bs) if b_bar is None else b_bar)
    known_bar = None if kn is None else (jnp.zeros_like(kn) if k_bar is None else k_bar)
    w_bar = jnp.zeros_like(ws) if w_bar_c is None else w_bar_c
    return list(s_bars), a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar


def _rime_shift_inputs(
    srcs, ws, st_arr, qs, bs, kn, va, d_out_narrow, d_stream, *,
    tokens: int, per: int, knots: int, norm_eps: float, src_dtype: jnp.dtype,
    cfg: _ShiftTileConfig,
) -> tuple[tuple, dict, bool, jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Assemble `rime.mixed_sources(..., backward=True)` operands and attrs for `_pull_rime_shift`,
    collapsing scalar-time (`per == tokens`, `ws.shape[0] == 1`) knot tables to `table_rows=1`."""
    from . import mixed_sources

    n = len(srcs)
    partial = srcs[-1] if isinstance(srcs[-1], mixed_sources.Partial) else None
    explicit = srcs[:-1] if partial is not None else srcs
    scalar_time = per == tokens and ws.shape[0] == 1 and knots > 1
    ws_f = ws.astype(jnp.float32)
    qs_f = qs.astype(jnp.float32)
    bs_f = None if bs is None else bs.astype(jnp.float32).reshape(knots, -1)
    kn_f = None if kn is None else kn.astype(jnp.float32)
    if scalar_time:
        ws_in = jnp.ones((1, 1), jnp.float32)
        q_in = mixed_sources.knot_mix(ws_f, qs_f)
        b_in = None if bs_f is None else mixed_sources.knot_mix(ws_f, bs_f)
        k_in = None if kn_f is None else mixed_sources.knot_mix(ws_f, kn_f)
        table_r, want_dw = 1, False
    else:
        ws_in, q_in, b_in, k_in = ws_f, qs_f, bs_f, kn_f
        table_r, want_dw = knots, cfg.weighed
    out_ms_dtype = src_dtype if cfg.shifted_partial else jnp.float32
    d_out_ms = d_out_narrow.astype(out_ms_dtype)
    d_stream_ms = None if d_stream is None else d_stream.astype(out_ms_dtype)
    operands = (
        *(() if not explicit else (jnp.concatenate(explicit, axis=1),)),
        ws_in, q_in, st_arr[0].astype(jnp.float32),
        *(() if b_in is None else (b_in,)),
        *(() if k_in is None else (k_in,)),
        *(() if va is None else (va.astype(jnp.float32),)),
        *(() if partial is None else (partial.state, partial.anchor)),
        d_out_ms,
        *(() if d_stream_ms is None else (d_stream_ms,)),
    )
    attrs = {
        "kind": "anchored" if bs is not None else "mixture",
        "sources": n,
        "table_rows": table_r,
        "scaled": cfg.scaled,
        "backward": True,
        "last_partial": partial is not None,
        "emit_stream": d_stream_ms is not None,
        "want_dweights": want_dw,
        "has_known": kn is not None,
        "has_valid": va is not None,
        "shifted": cfg.shifted_partial,
        "groups": mixed_sources._groups(tokens),
        "eps": norm_eps,
    }
    return operands, attrs, scalar_time, ws_f, qs_f, bs_f, kn_f


def _pull_rime_shift(
    srcs, ws, st_arr, qs, bs, kn, va, a_flat, d_out_narrow, stream_rms_inv, d_low, *,
    tokens: int, per: int, knots: int, norm_eps: float, src_dtype: jnp.dtype, cfg: _ShiftTileConfig,
    folded_starts: tuple[float, ...] | None = None,
) -> tuple | None:
    """Fused full-row Rime pullback for `adapted_shift_bound` (when `fx is None` and Rime admits the launch):
    runs adapter-A contractions once over all `tokens` rows and delegates the multi-source epilogue, scoring,
    RMSNorm, and partial-offset cotangents to one `rime.mixed_sources(..., backward=True)` launch."""
    from dew._rime.composites import common as rime_common, rows as composite_rows

    from . import mixed_sources
    from .selection import select

    partial = srcs[-1] if isinstance(srcs[-1], mixed_sources.Partial) else None
    explicit = srcs[:-1] if partial is not None else srcs
    if d_low is not None:
        stream_c: jax.Array | None = None
        for pos, src in enumerate(srcs):
            if folded_starts is not None:
                w = folded_starts[pos]
                if w == 0.0:
                    continue
                v_c = mixed_sources.wide_source(src, cfg.wide)
                term = v_c if w == 1.0 else jnp.asarray(w, cfg.wide) * v_c
            else:
                term = st_arr[0, pos] * mixed_sources.wide_source(src, cfg.wide)
            stream_c = term if stream_c is None else stream_c + term
        if stream_c is None:
            stream_c = jnp.zeros((tokens, cfg.width), cfg.wide)
        normed_c = mixed_sources.normalized_stream_tile(stream_c, stream_rms_inv[:, None], dtype=cfg.compute)
        d_low_w = d_low.astype(cfg.compute).astype(cfg.wide)
        w_exp = mixed_sources._expanded_rows(per, ws)
        d_low_raw = (d_low_w * w_exp[..., None]).astype(cfg.compute)
        d_low_flat = d_low_raw.reshape(tokens, knots * cfg.rank)
        a_flat_c = a_flat.astype(cfg.compute)
        a_bar_w = (gemm.gemm_t(normed_c, d_low_flat, None, out_dtype=cfg.compute, derived=True)[0]
                   if cfg.need_a else None)
        d_normed = gemm.gemm(
            d_low_flat, a_flat_c, None, transpose_rhs=True, out_dtype=cfg.compute)
        d_stream = mixed_sources._normed_stream_pullback(d_normed, normed_c, stream_rms_inv)
        if cfg.weighed:
            low_raw = computed_dot(normed_c, a_flat_c, dtype=cfg.compute).reshape(tokens, knots, cfg.rank)
            w_low = jnp.sum(d_low_w * low_raw, axis=-1)
            w_low_bar = jnp.sum(w_low.reshape(ws.shape[0], per, knots), axis=1) if per > 1 else w_low
        else:
            w_low_bar = None
    else:
        a_bar_w = d_stream = w_low_bar = None

    operands, attrs, scalar_time, ws_f, qs_f, bs_f, kn_f = _rime_shift_inputs(
        srcs, ws, st_arr, qs, bs, kn, va, d_out_narrow, d_stream,
        tokens=tokens, per=per, knots=knots, norm_eps=norm_eps, src_dtype=src_dtype, cfg=cfg)
    case = mixed_sources.MixedCase(
        frozenset({jnp.dtype(src_dtype)}),
        rime_common.launch(composite_rows.mixed_sources, *operands, **attrs))
    if select(mixed_sources.MIXED_SOURCES, case).kernel != "rime":
        return None

    found = iter(composite_rows.mixed_sources(*operands, **attrs))
    d_explicit = jnp.split(next(found), len(explicit), axis=1) if explicit else []
    prec = mixed_sources.knot_precision()
    if scalar_time:
        dq_eff = jnp.sum(next(found), axis=0)
        starts_bar = jnp.sum(next(found), axis=0)
        db_eff = None if bs_f is None else jnp.sum(next(found), axis=0)
        dk_eff = None if kn_f is None else jnp.sum(next(found), axis=0, keepdims=True)
        d_partial = () if partial is None else (mixed_sources.Partial(next(found), next(found)),)
        queries_bar = float32_dot_general(ws_f.T, dq_eff, (((1,), (0,)), ((), ())), precision=prec)
        bias_bar = (None if db_eff is None else float32_dot_general(
            ws_f.T, db_eff, (((1,), (0,)), ((), ())), precision=prec).reshape(bs.shape))
        known_bar = (None if dk_eff is None else float32_dot_general(
            ws_f.T, dk_eff, (((1,), (0,)), ((), ())), precision=prec))
        if cfg.weighed:
            w_ms = float32_dot_general(dq_eff, qs_f.T, (((1,), (0,)), ((), ())), precision=prec)
            if db_eff is not None:
                assert bs_f is not None
                w_ms = w_ms + float32_dot_general(db_eff, bs_f.T, (((1,), (0,)), ((), ())), precision=prec)
            if dk_eff is not None:
                assert kn_f is not None
                w_ms = w_ms + float32_dot_general(dk_eff, kn_f.T, (((1,), (0,)), ((), ())), precision=prec)
        else:
            w_ms = None
    else:
        queries_bar = jnp.sum(next(found), axis=0)
        starts_bar = jnp.sum(next(found), axis=0)
        bias_bar = None if bs is None else jnp.sum(next(found), axis=0).reshape(bs.shape)
        known_bar = (None if kn is None else float32_dot_general(
            mixed_sources._expanded_rows(per, ws_f).T, next(found),
            (((1,), (0,)), ((), ())), precision=prec))
        d_partial = () if partial is None else (mixed_sources.Partial(next(found), next(found)),)
        w_ms = (jnp.sum(next(found).reshape(ws.shape[0], per, knots), axis=1) if cfg.weighed else None)

    if cfg.weighed:
        assert w_ms is not None
        w_bar = w_ms if w_low_bar is None else (w_ms + w_low_bar)
    else:
        w_bar = jnp.zeros_like(ws)
    s_bars = [
        *(each.astype(src.dtype) for each, src in zip(d_explicit, explicit, strict=True)),
        *d_partial,
    ]
    return s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, None


def _adapted_shift_pulled(
    saved, _ops, cotangent, live, *,
    tokens: int, width: int, knots: int, rank: int, per: int, pre: int, norm_eps: float, scaled: bool,
    compute: jnp.dtype, wide: jnp.dtype, out_dtype: jnp.dtype, stated: bool,
    folded_starts: tuple[float, ...] | None, shifted_partial: bool, use_shifted: bool, interpret,
) -> tuple:
    """Unified reverse pass for `adapted_shift_bound` (rows 18901, 19476, 19479): runs `gemm_t` for `dB`,
    `gemm` for `d_low`, and one pass over `sources`, a tile of rows a trip (`mixed_sources.fitting_tile`),
    combining epilogue (its bias's table mixed), scoring, RMSNorm, and `dA`."""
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
    d_out_compute = d_out_narrow.astype(compute)
    low_flat = low.reshape(tokens, knots * rank)
    b_flat = b_m.astype(compute).reshape(knots * rank, width)
    if need_b:
        sizes_t = jnp.asarray([tokens], jnp.int32) if use_shifted else None
        b_bar = gemm.gemm_t(
            low_flat, d_out_compute, sizes_t,
            out_dtype=compute, interpret_on_cpu=interpret is not None, derived=True)[0].reshape(
                b_m.shape).astype(b_m.dtype)
    else:
        b_bar = jnp.zeros_like(b_m)

    need_low = need_sources or need_starts or need_a or weighed
    d_low = (gemm.gemm(
        d_out_compute, b_flat, None,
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

    cfg = _ShiftTileConfig(width, knots, rank, pre, scaled, compute, wide, shifted_partial,
                           need_a, need_queries, need_bias, need_starts, weighed)
    a_flat = _flat_adapter_a(a_m)
    last_partial = srcs[-1] if isinstance(srcs[-1], mixed_sources.Partial) else None
    explicit_srcs = srcs[:-1] if last_partial is not None else srcs
    src_dtype = last_partial.state.dtype if last_partial is not None else explicit_srcs[0].dtype
    can_rime = (
        pre == 0
        and mixed_sources.launches(srcs)
        and interpret is None
        and wide == jnp.float32
        and src_dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
        and all(not isinstance(s, mixed_sources.Partial) and s.dtype == src_dtype for s in explicit_srcs)
        and (last_partial is None
             or (last_partial.state.dtype == src_dtype and last_partial.anchor.dtype == src_dtype))
        and (not shifted_partial or (last_partial is not None and out_dtype == src_dtype))
    )
    rime_res = (
        _pull_rime_shift(
            srcs, ws, st_arr, qs, bs, kn, va, a_flat, d_out_narrow, stream_rms_inv, d_low,
            tokens=tokens, per=per, knots=knots, norm_eps=norm_eps, src_dtype=src_dtype, cfg=cfg,
            folded_starts=folded_starts)
        if can_rime else None
    )
    if rime_res is not None:
        s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar = rime_res
    else:
        pull = (functools.partial(_pull_grouped_shift, per=per, knots=knots, rank=rank) if per > 1
                else _pull_token_shift)
        s_bars, a_bar_w, queries_bar, bias_bar, known_bar, w_bar, starts_bar, fixed_bar = pull(
            srcs, ws, st_arr, qs, bs, kn, va, a_flat, d_out_narrow, shares, dots, rms_inv,
            stream_rms_inv, d_low, tokens=tokens, cfg=cfg)

    a_bar = (jnp.zeros_like(a_m) if a_bar_w is None
             else a_bar_w.reshape(width, knots, rank).swapaxes(0, 1).astype(compute).astype(a_m.dtype))
    starts_out = (jnp.zeros_like(st_arr) if starts_bar is None
                  else starts_bar.reshape(1, len(srcs)).astype(st_arr.dtype))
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
    use_shifted: bool, xla_epilogue: bool = False, axes=None, interpret=None,
) -> jax.Array:
    """Unified forward and single-pass row-tiled reverse for adapted shifts (rows 18901, 19476, 19479):
    prepares operands once (`_prepare_shift`), its forward the GEMM's epilogue, its reverse the shared
    single-source-cotangent pullback."""
    from . import mixed_sources

    del axes
    values = tuple(values)
    held_in = values[-1].state if shifted_partial else state
    prep, sources, weights = _prepare_shift(values, at, bias, adapter_b, state=held_in)
    lead, width, n = prep.lead, prep.width, prep.count
    knots, rank, compute, wide = prep.knots, prep.rank, prep.compute, prep.wide
    anchored, per, tokens, out_dtype = prep.anchored, prep.per, prep.tokens, prep.out_dtype
    folded = starts if isinstance(starts, tuple) else None
    starts_arr = jnp.asarray(starts, wide).reshape(1, n)
    state_flat = None if (shifted_partial or state is None) else state.reshape(-1, width)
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
            scaled=scaled, anchored=anchored, dtype=compute, fixed_scores=fx, device_rows=prep.device_rows)
        assert normed is not None
        vals = [mixed_sources._whole(s) for s in srcs]
        departed = mixed_sources._portable_departure_from_shares(
            vals, st_arr[0], shares, mixed_sources._flat_mixer(ws, per, wide, prep.device_rows), bias=bs)
        low_raw = computed_dot(normed, _flat_adapter_a(a_m), dtype=compute).reshape(tokens, knots, rank)
        low = low_raw * mixed_sources._expanded_rows(per, ws)[..., None]
        departed = departed + computed_dot(low.reshape(tokens, knots * rank),
                                           b_m.reshape(knots * rank, width), dtype=compute)
        held = srcs[-1].state if shifted_partial else st_f
        return ((held.astype(wide) + departed) if held is not None else departed).astype(out_dtype)

    def forward(*given):
        (srcs, ws, st_f, st_arr, qs, bs, kn, va, a_m, b_m, fx) = given
        shares, normed, dots, rms_inv, stream_rms_inv = mixed_sources._factored_read(
            srcs, ws, per, qs, starts=folded if folded is not None else st_arr[0], known=kn, valid=va,
            norm_eps=norm_eps, scaled=scaled, anchored=anchored, dtype=compute, fixed_scores=fx,
            device_rows=prep.device_rows)
        assert normed is not None and stream_rms_inv is not None
        low_raw = computed_dot(normed, _flat_adapter_a(a_m), dtype=compute).reshape(tokens, knots, rank)
        low = (low_raw * mixed_sources._expanded_rows(per, ws)[..., None]).astype(compute)
        held = srcs[-1].state if shifted_partial else st_f
        if xla_epilogue:
            # The sources whole in at least float32, as the read's meaning forms them (`_whole`), so each
            # start weighs its source unrounded.
            formed = [mixed_sources._whole(v) for v in srcs]
            departed = mixed_sources._portable_departure_from_shares(
                formed, st_arr[0], shares,
                mixed_sources._flat_mixer(ws, per, wide, prep.device_rows), bias=bs)
            departed = departed + computed_dot(low.reshape(tokens, knots * rank),
                                               b_m.reshape(knots * rank, width), dtype=compute)
            out = ((held.astype(wide) + departed) if held is not None else departed).astype(out_dtype)
        elif use_shifted:
            formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v for v in srcs)
            betas = None if bs is None else mixed_sources.knot_mix(ws, bs)
            out = shifted(
                formed, shares, low.reshape(tokens, knots * rank), b_m.reshape(knots * rank, width),
                starts=folded if folded is not None else st_arr[0], betas=betas, state=held,
                interpret_on_cpu=interpret is not None)
        else:
            out = _packed_shifted_with_plan(
                prep, srcs, ws, shares, folded if folded is not None else st_arr[0], bs, low, b_m,
                state=held, interpret=interpret)
        return out, (given, shares, dots, rms_inv, stream_rms_inv, low)

    def value(*given):
        return forward(*given)[0]

    pulled = functools.partial(
        _adapted_shift_pulled, tokens=tokens, width=width, knots=knots, rank=rank, per=per, pre=pre,
        norm_eps=norm_eps, scaled=scaled, compute=compute, wide=wide, out_dtype=out_dtype,
        stated=folded is not None, folded_starts=folded, shifted_partial=shifted_partial,
        use_shifted=use_shifted, interpret=interpret)
    call = bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(value, forward=forward, pulled=pulled))
    return call(*ops).reshape(*lead, width)
