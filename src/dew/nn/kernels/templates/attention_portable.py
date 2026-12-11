"""Plain-JAX attention mainloop (docs/design/kernel-templates.md §9): executes `attention_algebra`
over the same tiles, order, and products as the kernel mainloops in XLA ops."""

import dataclasses
import functools
from typing import Literal, overload

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    attention_program,
    axes,
    band,
)
from dew.nn.kernels.templates.attention import (
    ACCURATE,
    DKV_GRADS,
    DQ_GRADS,
    NATURAL,
    TILED,
    BlockMap,
    Dropout,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Kind,
    PaddedCall,
    Split,
    band_origins_of,
    block_map,
    by_power,
    interpreted_dot,
    interpreted_rows,
    key_tiles,
    kinds_of,
    padded_call,
    prescaled,
    prologues_taken,
    ranges_walk,
    shared_place,
    sums_units,
    within,
)


def _tile_params(params: tuple, kinds: tuple[Kind, ...], row, head, rows: jax.Array,
                 keys: jax.Array) -> tuple:
    """Slice score hook parameters for `(row, head, rows, keys)` by `Kind`."""
    pairs = band_origins_of(kinds)
    out = []
    for index, (value, kind) in enumerate(zip(params, kinds, strict=True)):
        if kind is Kind.OUTPUT:
            raise ValueError("an output hook's parameter has no score tile")
        r, h = (row, head) if kind is Kind.HEAD else shared_place(value.shape, row, head)
        if kind is Kind.BAND:
            origins = params[pairs[index]]
            origin_row, _ = shared_place(origins.shape, row, 0)
            out.append(band.band_read(value[r, h, rows], origins[origin_row, 0, rows], keys))
        else:
            places = {"batch": r, "heads": h, "queries": rows[:, None], "keys": keys[None, :]}
            out.append(value[axes.named(kind, places)])
    return tuple(out)


def _grid_place(index, batch: int, heads: int):
    block, rest = index // (batch * heads), index % (batch * heads)
    return block, rest // heads, rest % heads


def _head_slice(x: jax.Array, row, head, first, count: int) -> jax.Array:
    return jax.lax.dynamic_slice_in_dim(x[row, :, head], first, count)


def _ungrid(x: jax.Array, blocks: int, batch: int, heads: int) -> jax.Array:
    """Map `[blocks * batch * heads, tile, ...]` program outputs back to `[B, H, blocks * tile, ...]`."""
    return jnp.moveaxis(x.reshape(blocks, batch, heads, *x.shape[1:]), 0, 2).reshape(
        batch, heads, blocks * x.shape[1], *x.shape[2:])


def forward(spec: algebra.Forward, query: jax.Array, key: jax.Array, value: jax.Array, start: jax.Array,
            end: jax.Array, query_ids: jax.Array | None, key_ids: jax.Array | None, score_params,
            score_kinds: tuple[Kind, ...], output_params, output_kinds: tuple[Kind, ...], initial, *,
            block_q: int, block_k: int, output_mod=None, residuals: bool = True,
            drop: Dropout | None = None):
    """Run padded forward attention in XLA over `(block_q, block_k)` tiles, returning `(out, residuals)`."""
    batch, queries, heads, _ = query.shape
    keys, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    group = heads // kv_heads
    blocks = queries // block_q
    blocks_map = block_map(KeySpans(start, end, query_ids, key_ids, keys), block_q, block_k)
    ids = None if query_ids is None or key_ids is None else (query_ids, key_ids)
    stored = jnp.promote_types(query.dtype, jnp.float32) if spec.narrowed is None else spec.narrowed

    def program(index):
        i, row, head = _grid_place(index, batch, heads)
        draw = None if drop is None else drop.draw(row, head)
        first_query = i * block_q
        rows = first_query + jnp.arange(block_q)
        q_pos = rows[:, None]
        q = _head_slice(query, row, head, first_query, block_q)
        kv_head = head // group
        spans = (start[row, rows], end[row, rows]) if spec.form == "spans" else None
        row_ids = None if ids is None else (ids[0][row, rows], ids[1][row])

        def keys_at(form: algebra.Forward, j) -> algebra.Keys:
            columns = j * block_k + jnp.arange(block_k)
            coords = algebra.Coords(q_pos, columns[None, :],
                                    None if spans is None else algebra.intervals(*spans),
                                    None if row_ids is None else (row_ids[0], row_ids[1][columns]), draw)
            params = _tile_params(score_params, score_kinds, row, head, rows, columns)
            k_tile = _head_slice(key, row, kv_head, j * block_k, block_k)
            v_tile = _head_slice(value, row, kv_head, j * block_k, block_k)
            return algebra.Keys(coords, algebra.modify(form, interpreted_dot(q, k_tile.T), coords, params),
                                algebra.Operand(v_tile.shape, v_tile.dtype, lambda: v_tile), interpreted_dot)

        def anchor_rows(keys):
            return value[row, keys, kv_head]

        resumed = None if initial is None else tuple(part[row, head, rows] for part in initial)
        tile_of = None
        if spec.form == "spans" and blocks_map.ranges is not None:
            hi, tile_of = ranges_walk(blocks_map.ranges[row, i])
            lo = 0
        elif spec.form == "spans":
            lo, hi = blocks_map.lo[row, i], blocks_map.hi[row, i]
        else:
            lo, hi = key_tiles(spec.form, first_query, block_q, block_k, spec.keys)
        placed_outputs = []
        for param, kind in zip(output_params, output_kinds, strict=True):
            if "keys" in kind:
                raise ValueError("an output hook's parameter has no key axis")
            queries_idx = rows if "width" in kind else rows[:, None]
            placed_outputs.append(
                param[axes.placed(kind, {"batch": row, "heads": head, "queries": queries_idx})])
        out_params = tuple(placed_outputs)

        def walk(form: algebra.Forward):
            def tiles_of(step):
                return keys_at(form, step if tile_of is None else tile_of(step))

            return attention_program.walk(form, lo, hi, tiles_of, anchor_rows, resumed, block_q, value_width,
                                          training=residuals, dropping=drop is not None,
                                          most=keys // block_k)

        def finished(form: algebra.Forward, carry):
            out, *kept = attention_program.finished(form, carry, anchor_rows, resumed, training=residuals,
                                                    output_mod=output_mod, output_params=out_params)
            out = out.astype(stored)
            return (out, *kept) if residuals else out

        return algebra.walked(spec, walk, finished)

    mapped = jax.lax.map(program, jnp.arange(blocks * batch * heads))
    rowwise = functools.partial(_ungrid, blocks=blocks, batch=batch, heads=heads)
    out = jnp.swapaxes(rowwise(mapped[0] if residuals else mapped), 1, 2)
    if not residuals:
        return out, None
    _, m, denominator, anchors, others, own, others_total, shift = mapped
    split = Split(rowwise(others), rowwise(own), rowwise(others_total), rowwise(shift))
    return out, (rowwise(m), rowwise(denominator), rowwise(anchors), split)


@dataclasses.dataclass(frozen=True)
class Tiles:
    """Plain-JAX mainloop tile sizes `(block_q, block_k)` and call padding unit `pad`."""

    block_q: int
    block_k: int
    pad: int


@overload
def xla_mainloop(config: Tiles, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                 hooks: Hooks | None = None, *, scale: float | None = None, residuals: Literal[False] = False,
                 natural: bool = NATURAL, out_dtype=None) -> jax.Array:
    ...


@overload
def xla_mainloop(config: Tiles, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                 hooks: Hooks | None = None, *, scale: float | None = None, residuals: Literal[True],
                 natural: bool = NATURAL, out_dtype=None
                 ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, Split]:
    ...


def xla_mainloop(config: Tiles, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                 hooks: Hooks | None = None, *, scale: float | None = None, residuals: bool = False,
                 natural: bool = NATURAL, out_dtype=None):
    """Run forward attention on the plain-JAX mainloop at `config`."""
    query, key, hooks = prologues_taken(query, key, Hooks() if hooks is None else hooks)
    block_q, block_k = config.block_q, config.block_k
    query, scale, power = prescaled(query, scale)
    call = padded_call(query, key, value, spans, hooks, config.pad)
    queries, value_width = call.queries, value.shape[-1]
    headroom = hooks.rounds is None and algebra.headroom(value.dtype)
    spec = algebra.Forward(spans.form, spans.keys, call.query_ids is not None, scale, hooks.score.fn,
                           natural, headroom, hooks.initial is not None,
                           compensated=algebra.compensates(value.dtype), prescale=power, rounds=hooks.rounds,
                           dropped=1.0 if hooks.drop is None else hooks.drop.bound,
                           units=sums_units(hooks.drop, headroom=headroom,
                                            initial=hooks.initial is not None),
                           largest=algebra.largest_of(value.dtype, hooks),
                           narrowed=algebra.narrowed_of(query.dtype if out_dtype is None else out_dtype),
                           excluded=spans.excluded)
    # Quantized weights round at each row's maximum, which the training walk finds first.
    if not residuals and hooks.rounds is None:
        out, _ = padded_walk(spec, call, hooks, block_q=block_q, block_k=block_k, residuals=False)
        return attention_program.unpad_forward(out, Kept.NONE, queries, value_width)
    out, (m, denominator, anchors, split) = padded_walk(spec, call, hooks, block_q=block_q, block_k=block_k,
                                                        residuals=True)
    if not residuals:
        return attention_program.unpad_forward(out, Kept.NONE, queries, value_width)
    return attention_program.unpad_forward(
        (out, m, denominator, anchors, split.others, split.own, split.others_total, split.shift),
        Kept.SPLIT, queries, value_width)


@overload
def padded_walk(spec: algebra.Forward, call: PaddedCall, hooks: Hooks, *, block_q: int, block_k: int,
                residuals: Literal[False]) -> tuple[jax.Array, None]:
    ...


@overload
def padded_walk(spec: algebra.Forward, call: PaddedCall, hooks: Hooks, *, block_q: int, block_k: int,
                residuals: Literal[True]) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, Split]]:
    ...


def padded_walk(spec: algebra.Forward, call: PaddedCall, hooks: Hooks, *, block_q: int, block_k: int,
                residuals: bool):
    """Walk a `PaddedCall` in `spec`'s form at `(block_q, block_k)`."""
    initial = attention_program.padded_initial(call, hooks.initial)
    return forward(
        spec, call.query, call.key, call.value, call.start, call.end, call.query_ids, call.key_ids,
        call.score_params, kinds_of(hooks.score.sides), call.output_params,
        kinds_of(hooks.output.sides), initial, block_q=block_q, block_k=block_k,
        output_mod=hooks.output.fn, residuals=residuals, drop=hooks.drop)


def _seen(spans: tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None], row, rows: jax.Array,
          columns: jax.Array) -> jax.Array:
    """The entries `[len(rows), len(columns)]` of batch row `row` its spans let each query see."""
    start, end, query_ids, key_ids = spans
    ids = (None if query_ids is None or key_ids is None
           else (query_ids[row, rows][:, None], key_ids[row, columns][None, :]))
    return within(columns[None, :], start[row, rows][:, None], end[row, rows][:, None], ids)


def _dq_launch(query, key, value, dout, peak, total, initial_term, maximum, key_index, anchor_value, shift,
               sums, spans, score_params, *, score_mod, score_kinds: tuple[Kind, ...], scale: float,
               prescale: float, grad_scale: float, how: algebra.Recompute, block_q: int, block_k: int,
               split: bool, accurate: bool, drop=None, offset=None):
    """Run the plain-JAX dQ program across query blocks and heads."""
    batch, queries, heads, _ = query.shape
    keys = key.shape[1]
    factor, group, bounds = _launched(query, key, spans, scale, how, block_q, block_k)
    blocks = queries // block_q

    def program(index):
        i, row, head = _grid_place(index, batch, heads)
        draw = None if drop is None else drop.draw(row, head)
        rows = i * block_q + jnp.arange(block_q)
        q_pos = rows[:, None]
        kv_head = head // group
        q = _head_slice(query, row, head, i * block_q, block_q)
        lo, hi, tile_of = bounds.lo[row, i], bounds.hi[row, i], None
        if bounds.ranges is not None:
            hi, tile_of = ranges_walk(bounds.ranges[row, i])
            lo = 0

        def formed(step, *, slopes: bool = False):
            j = step if tile_of is None else tile_of(step)
            columns = j * block_k + jnp.arange(block_k)
            params = _tile_params(score_params, score_kinds, row, head, rows, columns)
            k_tile = _head_slice(key, row, kv_head, j * block_k, block_k)
            v_tile = _head_slice(value, row, kv_head, j * block_k, block_k)
            seen = _seen(spans, row, rows, columns)
            logits, slope = gradient.tile_logits(score_mod, interpreted_dot(q, k_tile.T), seen,
                                                 q_pos, columns[None, :], params, scale=factor, slopes=slopes)
            return columns[None, :], seen, k_tile, v_tile, logits, slope

        found_rows = attention_program.DqRows(
            q, _head_slice(dout, row, head, i * block_q, block_q),
            peak[row, head, rows], total[row, head, rows], initial_term[row, head, rows],
            maximum[row, head, rows], key_index[row, head, rows], shift[row, head, rows],
            _head_slice(anchor_value, row, head, i * block_q, block_q),
            tuple(part[row, head, rows] for part in sums),
            None if offset is None else offset[row, head, rows])
        found = attention_program.dq_program(
            found_rows, lo, hi, formed, score_mod=score_mod, score_kinds=score_kinds,
            prescale=prescale, grad_scale=grad_scale, how=how, accurate=accurate, dot=interpreted_dot,
            row_products=interpreted_rows, keys=keys, value_width=value.shape[-1], split=split,
            draw=None if draw is None else functools.partial(draw, q_pos), most=keys // block_k)
        written = tuple(jnp.sum(grad)[None] if kind == Kind.HEAD else grad
                        for grad, kind in zip(found.grads, score_kinds, strict=True) if kind in DQ_GRADS)
        softmax = (found.delta, found.anchor, found.peak, found.total, found.mass, found.lost)
        return found.dq, softmax, found.chosen, written

    dq, rows_out, chosen, written = jax.lax.map(program, jnp.arange(blocks * batch * heads))
    queried = functools.partial(_ungrid, blocks=blocks, batch=batch, heads=heads)
    held = iter(written)
    grads = [next(held).reshape(blocks, batch, heads, 1) if kind == Kind.HEAD else queried(next(held))
             for kind in score_kinds if kind in DQ_GRADS]
    return (jnp.swapaxes(queried(dq), 1, 2), *(queried(x) for x in rows_out), queried(chosen), *grads)


def _launched(query, key, spans: tuple, scale: float, how: algebra.Recompute, block_q: int, block_k: int
              ) -> tuple[float, int, BlockMap]:
    """Return `(logit_scale, group_size, block_map)` for a backward launch."""
    start, end, query_ids, key_ids = spans
    return (scale if how.factor is None else 1.0, query.shape[2] // key.shape[2],
            block_map(KeySpans(start, end, query_ids, key_ids, key.shape[1]), block_q, block_k))


def _query_tile(i, *, block_q: int, row, head, columns: jax.Array, k_tile: jax.Array, query: jax.Array,
                dout: jax.Array, spans, score_mod, prescale: float, factor: float, statistics: tuple,
                key_index: jax.Array, score_params: tuple = (), score_kinds: tuple = (), draw=None):
    """Build query tile `i`'s operands for `dkv_sums` and `fused_sums`."""
    rows = i * block_q + jnp.arange(block_q)
    q = _head_slice(query, row, head, i * block_q, block_q)
    do = _head_slice(dout, row, head, i * block_q, block_q)
    seen = _seen(spans, row, rows, columns)
    params = _tile_params(score_params, score_kinds, row, head, rows, columns)
    logits, slopes = gradient.tile_logits(score_mod, interpreted_dot(by_power(q, prescale), k_tile.T), seen,
                                          rows[:, None], columns[None, :], params, scale=factor, slopes=True)
    return attention_program.query_tiles(
        logits, slopes, seen, q, do, tuple(part[row, head, rows] for part in statistics),
        columns[None, :] == key_index[row, head, rows][:, None],
        None if draw is None else draw(rows[:, None], columns[None, :]))


def _dkv_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans, score_params, *,
                score_mod, score_kinds: tuple[Kind, ...], scale: float, prescale: float, grad_scale: float,
                how: algebra.Recompute, block_q: int, block_k: int, accurate: bool, drop=None):
    """Run the plain-JAX dK/dV program across key blocks and query heads."""
    batch, queries, heads, _ = query.shape
    keys = key.shape[1]
    factor, group, ranges = _launched(query, key, spans, scale, how, block_q, block_k)
    blocks = keys // block_k

    def program(j, row, head):
        draw = None if drop is None else drop.draw(row, head)
        columns = j * block_k + jnp.arange(block_k)
        kv_head = head // group
        k_tile = _head_slice(key, row, kv_head, j * block_k, block_k)
        v_tile = _head_slice(value, row, kv_head, j * block_k, block_k)
        formed = functools.partial(
            _query_tile, block_q=block_q, row=row, head=head, columns=columns, k_tile=k_tile, query=query,
            dout=dout, spans=spans, score_mod=score_mod, prescale=prescale, factor=factor,
            statistics=(peak, total, anchor, delta), key_index=key_index, score_params=score_params,
            score_kinds=score_kinds, draw=draw)

        def pulled(i, hooks, pieces):
            tiled, *grads = hooks
            tiled = tuple(jax.lax.dynamic_update_slice_in_dim(entries, piece, i * block_q, axis=0)
                          for entries, piece in zip(tiled, (piece for kind, piece in zip(score_kinds, pieces,
                                                                                       strict=True)
                                                            if kind in TILED), strict=True))
            return (tiled, *(grad + piece if kind == Kind.KEY else grad
                             for grad, kind, piece in zip(grads, score_kinds, pieces, strict=True)))

        tiled = tuple(jnp.zeros((queries, block_k), jnp.float32) for kind in score_kinds if kind in TILED)
        hooks = (tiled, *(jnp.zeros((block_k,) if kind == Kind.KEY else (), jnp.float32)
                          for kind in score_kinds))
        dk, dv, (tiled, *grads) = attention_program.dkv_sums(
            formed, k_tile, v_tile, ranges.q_lo[row, j], ranges.q_hi[row, j], pulled, hooks,
            hooked=score_mod is not None, dropped=draw is not None, grad_scale=grad_scale, how=how,
            accurate=accurate, score_kinds=score_kinds, dot=interpreted_dot, most=queries // block_q)
        keyed = iter(grad for grad, kind in zip(grads, score_kinds, strict=True) if kind == Kind.KEY)
        columns_of = iter(tiled)
        return dk, dv, tuple(next(keyed) if kind == Kind.KEY else next(columns_of)
                             for kind in score_kinds if kind in DKV_GRADS)

    graded = [index for index, kind in enumerate(score_kinds) if kind in DKV_GRADS]
    pairs = band_origins_of(score_kinds)
    banded = {index: score_params[pairs[index]] for index in graded if score_kinds[index] is Kind.BAND}

    def step(bands, index):
        # Accumulate band gradients directly into compact `[B, H, Qp, Kb]` without holding `[B, H, Qp, Kp]`.
        j, row, head = _grid_place(index, batch, heads)
        dk, dv, written = program(j, row, head)
        held, kept, added = iter(bands), [], []
        for place, grad in zip(graded, written, strict=True):
            if place in banded:
                added.append(_band_added(next(held), grad, banded[place], row, head, j * block_k))
            else:
                kept.append(grad)
        return tuple(added), (dk, dv, tuple(kept))

    start = tuple(jnp.zeros((batch, heads, queries, score_params[index].shape[-1]), jnp.float32)
                  for index in banded)
    bands, (dk, dv, written) = jax.lax.scan(step, start, jnp.arange(blocks * batch * heads))
    keyed = functools.partial(_ungrid, blocks=blocks, batch=batch, heads=heads)
    held, banded_iter = iter(written), iter(bands)
    grads = tuple(
        next(banded_iter) if kind is Kind.BAND
        else keyed(next(held)) if kind == Kind.KEY
        else jnp.moveaxis(next(held).reshape(blocks, batch, heads, queries, block_k), 0, 3).reshape(
            batch, heads, queries, keys)
        for kind in score_kinds if kind in DKV_GRADS)
    return keyed(dk).swapaxes(1, 2), keyed(dv).swapaxes(1, 2), *grads


def _band_added(band: jax.Array, piece: jax.Array, origins: jax.Array, row, head, k_first) -> jax.Array:
    """Write a key block's gradient `piece` into its compact `[B, H, Qp, Kb]` band buffer."""
    origin_row, _ = shared_place(origins.shape, row, 0)
    origin = origins[origin_row, 0].astype(jnp.int32)
    column = k_first - origin[:, None] + jnp.arange(piece.shape[1], dtype=jnp.int32)[None, :]
    width = band.shape[-1]
    inside = (column >= 0) & (column < width)
    rows = jnp.arange(piece.shape[0])[:, None]
    return band.at[row, head, rows, jnp.where(inside, column, width)].set(piece, mode="drop")


def _fused_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans, *, score_mod,
                  scale: float, prescale: float, grad_scale: float, how: algebra.Recompute, block_q: int,
                  block_k: int):
    """Run the fast-form single-pass fused backward across key blocks per query head."""
    batch, queries, heads, width = query.shape
    keys = key.shape[1]
    factor, group, ranges = _launched(query, key, spans, scale, how, block_q, block_k)
    blocks = keys // block_k

    def program(index):
        row, head = index // heads, index % heads
        kv_head = head // group

        def block(j, carry):
            dq, dk_all, dv_all = carry
            columns = j * block_k + jnp.arange(block_k)
            k_tile = _head_slice(key, row, kv_head, j * block_k, block_k)
            v_tile = _head_slice(value, row, kv_head, j * block_k, block_k)
            formed = functools.partial(
                _query_tile, block_q=block_q, row=row, head=head, columns=columns, k_tile=k_tile, query=query,
                dout=dout, spans=spans, score_mod=score_mod, prescale=prescale, factor=factor,
                statistics=(peak, total, anchor, delta), key_index=key_index)

            def add_dq(i, dq, tile):
                held = jax.lax.dynamic_slice_in_dim(dq, i * block_q, block_q)
                return jax.lax.dynamic_update_slice_in_dim(dq, held + tile, i * block_q, axis=0)

            dk, dv, dq = attention_program.fused_sums(
                formed, k_tile, v_tile, ranges.q_lo[row, j], ranges.q_hi[row, j], dq, add_dq,
                hooked=score_mod is not None, grad_scale=grad_scale, how=how, dot=interpreted_dot,
                most=queries // block_q)
            return (dq, jax.lax.dynamic_update_slice_in_dim(dk_all, dk, j * block_k, axis=0),
                    jax.lax.dynamic_update_slice_in_dim(dv_all, dv, j * block_k, axis=0))

        start = (jnp.zeros((queries, width), jnp.float32), jnp.zeros((keys, width), jnp.float32),
                 jnp.zeros((keys, value.shape[-1]), jnp.float32))
        return jax.lax.fori_loop(0, blocks, block, start)

    dq, dk, dv = jax.lax.map(program, jnp.arange(batch * heads))
    return tuple(jnp.swapaxes(x.reshape(batch, heads, *x.shape[1:]), 1, 2) for x in (dq, dk, dv))


def _launch(query, key, value, dout, peak, total, initial_term, maximum, key_index, anchor_value, shift,
            others, own, others_total, forward_total, offset, start, end, query_ids, key_ids, score_params,
            *,
            score_mod, score_kinds: tuple[Kind, ...], score_dtypes: tuple[str, ...], scale: float,
            prescale: float, block_q: int, block_k: int, split: bool, natural: bool, accurate: bool,
            initial: bool, drop=None):
    """Run plain-JAX backward launches (single fused pass when eligible, else dQ then dK/dV)."""
    del score_dtypes
    spans = start, end, query_ids, key_ids
    how = attention_program.recompute_for(scale, score_mod, natural=natural, initial=initial,
                                          prescale=prescale)
    shared = {"score_mod": score_mod, "score_kinds": score_kinds, "scale": scale, "prescale": prescale,
              "grad_scale": scale * prescale, "how": how,
              "block_q": block_q, "block_k": block_k, "accurate": accurate, "drop": drop}
    sums = others, own, others_total, forward_total
    if not accurate and split and not score_kinds and drop is None:
        _, state_total = gradient.off_anchor_start(peak, total, maximum, value.shape[-1], shift)
        values = jnp.swapaxes(anchor_value, 1, 2)
        anchor, delta, chosen = gradient.split_delta(others, own, others_total, forward_total, state_total,
                                                     values, jnp.swapaxes(dout, 1, 2).astype(jnp.float32),
                                                     key_index, shift, rows=interpreted_rows)
        if offset is not None:
            delta = delta - offset
        dq, dk, dv = _fused_launch(query, key, value, dout, maximum, forward_total, anchor, delta, chosen,
                                   spans, score_mod=score_mod, scale=scale, prescale=prescale,
                                   grad_scale=scale * prescale, how=how, block_q=block_q, block_k=block_k)
        mass = gradient.split_mass(own, others_total, forward_total, shift)
        return (dq, delta, anchor, maximum, forward_total, mass, jnp.zeros_like(mass), chosen, dk, dv)
    return attention_program.two_pass_backward(
        lambda queried, off: _dq_launch(
            by_power(query, prescale), key, value, queried, peak, total, initial_term, maximum, key_index,
            anchor_value, shift, sums, spans, score_params, split=split, offset=off, **shared),
        lambda m, tot, anc, dlt, ch: _dkv_launch(
            query, key, value, dout, m, tot, anc, dlt, ch, spans, score_params, **shared),
        dout, value, offset, scale=scale * prescale, accurate=accurate, keys_dtype=key.dtype,
        score_kinds=score_kinds, reach=1.0 if drop is None else drop.reach,
        per_head=Kind.HEAD in score_kinds)


def backward(config: Tiles, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
             hooks: Hooks | None, dout: jax.Array, *,
             residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | None = None, split: bool = True,
             scale: float | None = None, natural: bool = NATURAL, accurate: bool = ACCURATE,
             rounded: bool = True, offset: jax.Array | None = None) -> Gradients:
    """Run backward attention on the plain-JAX mainloop at `config`."""
    block_q, block_k, pad = config.block_q, config.block_k, config.pad
    initial = hooks is not None and hooks.initial is not None
    if hooks is not None and hooks.drop is not None and not split:
        raise ValueError("the first-pass D (split=False) takes no probability dropout; the split sums do")
    # Unexcluded massless rows read NaN in the forward denominator, which a first pass recomputes as 0.
    split = split or not spans.excluded
    launch = functools.partial(_launch, block_q=block_q, block_k=block_k, split=split, natural=natural,
                               accurate=accurate, initial=initial, drop=None if hooks is None else hooks.drop)
    return attention_program.backward_call(
        lambda q, k, v, sp, h: xla_mainloop(config, q, k, v, sp, h, scale=scale, residuals=True,
                                            natural=natural),
        launch, query, key, value, spans, hooks, dout, residuals, block=pad, scale=scale, rounded=rounded,
        offset=offset, keep_drop=True)
