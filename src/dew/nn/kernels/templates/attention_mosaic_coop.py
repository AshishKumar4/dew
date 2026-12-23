"""Shared-keys fused Mosaic backward (`BackwardTiles.shared_keys`): consumers split one resident key block
and exchange weights/cotangents through shared memory."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import targets, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    mosaic,
    mosaic_sm80,
    ring_family,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention_mosaic_fused import (
    add_dq_strips,
    fit_streamed,
    fused_called,
    fused_kernel,
    opened_query_streams,
    refill_names,
    staged_parts,
    staged_products,
    staging_fits,
    stream_blocks,
    walked_sums,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    _coords,
    _Spans,
    _streamed,
    reducing,
    scopes_products,
    streamed_statistics_order,
)
from dew.nn.kernels.templates.attention_mosaic_registers import dq_strip_width
from dew.nn.kernels.templates.attention_mosaic_scores import (
    _Backward,
    _parts_dq,
    _rescaled_parts,
    _tile_scores,
    k_working_bytes,
    launch_grid,
    rotary_stored,
)


class CoopGeometry(NamedTuple):
    """A shared-keys program's (`_coop_launch`) channel plan (`coop_geometry`): each consumer's `columns`
    share of the head, whose dK and dV it adds whole, and the `dq_chunk` strip of that share each of its dQ
    adds takes whole (`dq_strip_width`)."""

    columns: int
    dq_chunk: int


def coop_geometry(family: mosaic.Family, consumers: int, width: int, dtype) -> CoopGeometry:
    """The one channel plan of a shared-keys program that its launch's adds, scratch and staging
    (`_coop_launch`, `coop_products`, `coop_staging`) and its rotary admission (`coop_dq_spans`,
    `attention_mosaic_scores.backward_rotary_ownership`) read."""
    columns = width // consumers
    return CoopGeometry(columns, dq_strip_width(family, columns, dtype))


def coop_products(family: mosaic.Family, config: BackwardTiles, columns: int) -> tuple | None:
    """Product scratch tuple for `_coop_launch` on consumer-issued scoped-product families (`tcgen05.chunks`),
    else None: each consumer holds two concurrent `(block_q, block_k / consumers)` score tiles (`S`, `dP`) in
    `together`, persistent `(block_k, columns)` `dK`/`dV` accumulators in `sums`, and one fresh
    `(block_q, columns)` `dQ` accumulator in `tmem`, `columns` a consumer's share (`coop_geometry`)."""
    if not scopes_products(family) or family.places_on_role:
        return None
    keys = config.block_k // config.consumers
    return (config.consumers, (columns,), (), (), (columns, columns), (keys, keys))


def coop_staging(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                 reduced: int, products: tuple | None, target: targets.GpuTarget | None = None
                 ) -> tuple[int, int, tuple[list, dict]]:
    """Budget shared keys once, then fit query statistics in the remaining ring storage."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    columns = coop_geometry(family, consumers, width, dtype).columns
    chunk = stores.staged_columns(columns, (jnp.float32,))
    # A dedicated producer can hold douts one deep and spend the saved tile on overlapping dQ adds.
    buffers = 1
    if (isinstance(family, ring_family.RingFamily) and family.bulk_exchange
            and not family.operands_in_registers and not family.feeds_itself
            and stages >= 2 and columns > chunk):
        buffers = min(3, columns // chunk)
    out_shape = ((consumers, buffers, max(block_q, block_k), chunk) if buffers > 1
                 else (consumers, max(block_q, block_k), chunk))
    out_stage = family.added_staging(out_shape)
    swizzle = (family.relay_swizzle if family.operands_in_registers
               else swizzling.swizzle_for(dtype, block_k // consumers, block_q, block_k))
    parts = staged_parts(dtype)
    # S and dP read transposed K and V over one consumer's keys. Each half-lane
    # group must take a whole swizzle there and across dQ's share of the width.
    kv_swizzle = (min(family.right_swizzle(dtype, block_k // consumers), family.right_swizzle(dtype, columns))
                  if scopes_products(family) else None)
    scoped = [family.staged_memory((block_k, width), dtype, kv_swizzle),
              family.staged_memory((block_k, width), dtype, kv_swizzle),
              family.staged_memory((2 * parts, block_q, block_k), dtype, swizzle),
              out_stage,
              family.load_barriers(2), *family.exchange(consumers)]
    if parts > 1:
        scoped.append(family.staged_memory((2, consumers, block_q), jnp.float32))

    def allocate(streamed: int) -> tuple[list, dict]:
        blocks = stream_blocks(block_q, width, dtype, streamed, anchored=False)
        if buffers > 1:
            joined = tuple(name for name in blocks if name != "douts")
            return scoped, family.streams(blocks, stages, consumers, joined=joined, depths={"douts": 1})
        return scoped, family.streams(blocks, stages, consumers, joined=tuple(blocks))

    count = len(streamed_statistics_order(anchored=False)) if family.copies_vectors else 0
    fits = staging_fits(family, config, reduced, target, products)
    streamed, allocations = fit_streamed(count, allocate, fits)
    return streamed, buffers, allocations


def _share_scores(walk: _Backward, share: int | jax.Array, resident: tuple, rows_of, coords_of, whole,
                  index, slots, *, masked: bool | None, whole_operands: bool = False) -> tuple:
    """Consumer `share`'s scores of query tile `index` over its share of the resident keys and values
    (`_tile_scores`, `[bq, bk / consumers]`, `whole_operands` as it takes them), and the shares it reads:
    its keys' `pl.ds` of the block and the tile's first query."""
    k_smem, v_smem = resident
    tiles = walk.program.tiles
    keys = tiles.block_k // walk.consumers
    q_first = index * tiles.block_q
    own = pl.ds(share * keys, keys)
    coords = functools.partial(coords_of, q_first, read=walk.places_read(masked=masked))
    scores = _tile_scores(walk, (slots["queries"], functools.partial(slots.__getitem__, "douts")),
                          (k_smem.at[own], v_smem.at[own]),
                          rows_of(slots, q_first), coords, whole(index), (tiles.block_q, keys),
                          masked=masked, whole_operands=whole_operands)
    return scores, own, q_first


def _coop_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, rows_of, coords_of,
               whole, add_dq, exchange: mosaic.Exchange, refill_names: tuple[str, ...], columns: int,
               dq_chunk: int, index, slots, carry, accumulators, *, overlap_douts: bool = False,
               masked: bool | None = None):
    """Shared-keys consumer step for query tile `index` (exchanging weights/cotangents across warpgroups),
    adding dQ over its share's `columns` in `dq_chunk` strips (`coop_geometry`)."""
    k_smem = resident[0]
    family = walk.program.family
    mine = pl.ds(share * columns, columns)
    (narrowed, part), own, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole,
                                                   index, slots, masked=masked)
    q_slot, do_slot = slots["queries"], slots["douts"]
    weights_ref, cotangents_ref = exchanged.at[0], exchanged.at[1]
    exchange.claim()
    with family.staged_together():
        family.staged(narrowed, weights_ref.at[:, own])
        family.staged(part, cotangents_ref.at[:, own])
    exchange.publish()
    accumulators = staged_products(walk, accumulators, (weights_ref, cotangents_ref), (q_slot, do_slot),
                                   (cotangents_ref, k_smem, columns, dq_chunk), add_dq, q_first, slots,
                                   refill_names, looped=False, whole=mine, overlap_douts=overlap_douts)
    if family.products_overlap:
        family.settled(0)
    return carry, accumulators


def _sixteen_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, exponents, rows_of,
                  coords_of, whole, add_dq, exchange: mosaic.Exchange, refill_names: tuple[str, ...],
                  columns: int, dq_chunk: int, index, slots, carry, accumulators, *,
                  overlap_douts: bool = False, masked: bool | None = None):
    """Shared-keys fp16 consumer step exchanging per-share running exponents and two-part operands, adding
    dQ over its share's `columns` in `dq_chunk` strips (`coop_geometry`)."""
    k_smem = resident[0]
    family, tiles, consumers = walk.program.family, walk.program.tiles, walk.consumers
    mine = pl.ds(share * columns, columns)
    operands, own, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole, index,
                                           slots, masked=masked, whole_operands=True)
    q_slot, do_slot = slots["queries"], slots["douts"]
    exchange.claim()
    with family.staged_together():
        for operand, left in enumerate(operands):
            exponent = jnp.full((tiles.block_q,), algebra.tile_exponent(left), jnp.float32)
            family.staged(family.as_row(exponent), exponents.at[operand, share])
    exchange.publish()
    joined = tuple(functools.reduce(jnp.maximum, (jnp.max(family.rows_of(exponents.at[operand, other]))
                                                  for other in range(consumers)), last)
                   for operand, last in enumerate(carry))
    with family.staged_together():
        for operand, left in enumerate(operands):
            for offset, part in enumerate(algebra.parts_at(left, joined[operand])):
                family.staged(part, exchanged.at[2 * operand + offset, :, own])
    exchange.publish()
    dk_acc, dv_acc = accumulators
    issued = [_rescaled_parts(walk, acc, algebra.running_shift(carry[operand], joined[operand]), rhs,
                              (exchanged.at[2 * operand], exchanged.at[2 * operand + 1]))
              for operand, (acc, rhs) in enumerate(((dv_acc, do_slot.at[:, mine]),
                                                    (dk_acc, q_slot.at[:, mine])))]
    released = (*refill_names, "douts") if overlap_douts and "douts" not in refill_names else refill_names
    if released:
        if not walk.interpret:
            family.settled(0)
        for name in released:
            slots.release(name)
    add_dq_strips(
        k_smem, columns, dq_chunk,
        lambda rhs, cols: _parts_dq(walk, (exchanged.at[2], exchanged.at[3]), rhs,
                                    (tiles.block_q, cols), joined[1]),
        add_dq, q_first, whole=mine)
    return joined, (issued[1], issued[0])


def _load_shared_kv(family: mosaic.Family, k_ref, v_ref, k_smem, v_smem, loads, exchange: mosaic.Exchange,
                    row, k_first, key_head, block_k: int, share: int | jax.Array, consumers: int) -> None:
    """Load a shared-keys program's key and value tiles into shared memory: each consumer copies its own
    slice on CpAsync (where `loaded` takes no shared TMA barrier, published via `exchange`), else consumer 0
    issues one whole TMA load on `loads` for every ring family (including `MmaFed`)."""
    if isinstance(family, mosaic_sm80.CpAsync):
        own_k = block_k // consumers
        own = pl.ds(share * own_k, own_k)
        keys_view = (row, pl.ds(k_first + share * own_k, own_k), key_head)
        family.loaded(((k_ref.at[keys_view], k_smem.at[own], loads.at[0]),
                       (v_ref.at[keys_view], v_smem.at[own], loads.at[1])), issued=True)
        exchange.publish()
    else:
        keys_view = (row, pl.ds(k_first, block_k), key_head)
        family.loaded(((k_ref.at[keys_view], k_smem, loads.at[0]),
                       (v_ref.at[keys_view], v_smem, loads.at[1])), issued=share == 0)


def coop_dq_spans(family: mosaic.Family, consumers: int, width: int, dtype) -> tuple[tuple[int, int], ...]:
    """Logical `(first_col, count)` channel strips each consumer adds whole in `_coop_launch`."""
    dq_chunk = coop_geometry(family, consumers, width, dtype).dq_chunk
    return tuple((col, dq_chunk) for col in range(0, width, dq_chunk))


def _coop_add_rotated(family: mosaic.Family, consumers: int, index, tile: jax.Array, ref, smem, *,
                      spec, rotary_refs, row, head, first_pos, block: int, columns: int,
                      span, col_off: int = 0, interpret: bool) -> None:
    """Apply optional inverse-RoPE + scale to `tile` and atomically add it into `ref`, dispatching via
    `mosaic.per_role` only when a consumer's strip overlaps `spec` and chunking wide (`dK`) tiles by
    staging width to keep register pressure bounded on `sm80` `mma.sync`."""
    from dew.nn.kernels.templates.attention_mosaic_scores import rotary_register_chunk

    width = tile.shape[1]
    if spec is None or rotary_refs is None:
        family.added(tile, ref.at[row, pl.ds(first_pos, block), head, span], interpret, smem=smem)
        return
    rot_start, rot_end = spec.start, spec.start + 2 * spec.count
    overlapping = [
        role for role in range(consumers)
        if not (rot_end <= role * columns + col_off or rot_start >= role * columns + col_off + width)
    ]
    if not overlapping:
        out = tile if spec.scale == 1.0 else tile * jnp.float32(spec.scale)
        family.added(out, ref.at[row, pl.ds(first_pos, block), head, span], interpret, smem=smem)
        return

    def _add_role(role, _index=None):
        share_first = role * columns + col_off
        if (not interpret and smem is not None and isinstance(family, mosaic_sm80.CpAsync)
                and width > smem.shape[-1]):
            chunk_w = smem.shape[-1]
            if width % chunk_w == 0:
                cos_ref, sin_ref = rotary_refs
                for c_off, c_w in stores.column_spans(width, chunk_w):
                    chunk = rotary_register_chunk(
                        family, tile, c_off, c_w, spec, cos_ref, sin_ref, row, first_pos,
                        share_first=share_first)
                    dst = pl.ds(share_first + c_off, c_w)
                    family.added(chunk, ref.at[row, pl.ds(first_pos, block), head, dst], interpret,
                                 smem=smem)
                return
        rot = rotary_stored(family, tile, spec, rotary_refs, row, first_pos, share_first=share_first)
        dst = pl.ds(share_first, width)
        family.added(rot, ref.at[row, pl.ds(first_pos, block), head, dst], interpret, smem=smem)

    if isinstance(index, int):
        _add_role(index)
    elif len(overlapping) == 1:
        owner = overlapping[0]
        pl.when(index == owner)(lambda: _add_role(owner))
        pl.when(index != owner)(lambda: family.added(
            tile if spec.scale == 1.0 else tile * jnp.float32(spec.scale),
            ref.at[row, pl.ds(first_pos, block), head, span], interpret, smem=smem))
    else:
        mosaic.per_role(index, consumers, _add_role)


@tuning.lowered_once(("walk",))
def _coop_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None, *,
                 walk: _Backward, query_rotary: tuple | None = None, key_rotary: tuple | None = None
                 ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fast form's shared-keys launch (`BackwardTiles.shared_keys`): one resident key block per program
    walked by its reading query tiles (`_coop_step`), with each consumer adding its column share of dQ per
    tile and dK/dV into one shared ref (`stacked.zeros`). Returns fp32 dQ `[B, Qp, H, D]` and dK/dV
    `[B, Kp, KV, D]`."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads = key.shape[1], key.shape[2]
    program, consumers = walk.program, walk.consumers
    family = program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    columns, dq_chunk = coop_geometry(family, consumers, width, query.dtype)
    q_steps = queries // block_q
    leaves, treedef = jax.tree.flatten((spans, query_rotary, key_rotary))
    # dK's and dV's zeros one ref of both, the program's views and the host's read of one grouping.
    shapes = [(batch, keys_padded, kv_heads, width)] * 2
    groups = stacked.groups(shapes)
    grid, grid_names = launch_grid(
        family, heads, batch, keys_padded // block_k, "k_tiles", causal=walk.spec.form == "causal",
        working_bytes=k_working_bytes(queries, width, value.shape[-1], query.dtype, dout.dtype, fused=True))

    def body(*refs, streams):
        (q_ref, k_ref, v_ref, do_ref, *stat_refs), refs = refs[:9], refs[9:]
        (spans_of, q_rotary_refs, k_rotary_refs), refs = (
            treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):])
        dq_ref, dkv_ref, k_smem, v_smem, exchanged, out_smem, loads, staged_meet, read_meet, *exponents = refs
        dk_ref, dv_ref = stacked.views([dkv_ref], groups)
        exchange = mosaic.Exchange(staged_meet, read_meet)
        row, head, key_head, rows_of, views, streams = opened_query_streams(
            family, streams, q_ref, do_ref, stat_refs, heads=heads, kv_heads=kv_heads, grid=grid,
            grid_names=grid_names, block_q=block_q, streamed=stats_streamed, anchored=False)
        k_first = family.program_index("k_tiles") * block_k
        lo, hi, whole = program.readers(k_first, q_steps, spans_of, row)
        streamed = _streamed([(lo, hi)] * consumers, walked=family.walks_streamed and spans is not None)
        run = program.whole_run(k_first, q_steps, spans_of)
        def consumer(index):
            # One walk across consumers: every consumer shares the same loop and barrier sites while slicing
            # its own keys and head columns by `index`.
            own_k = block_k // consumers
            _load_shared_kv(family, k_ref, v_ref, k_smem, v_smem, loads, exchange,
                            row, k_first, key_head, block_k, index, consumers)
            coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first + index * own_k,
                                          shape=(block_q, own_k), tile_keys=block_k)
            mine = pl.ds(index * columns, columns)
            smem = out_smem.at[index]
            dq_smem = smem.at[:, pl.ds(0, block_q)] if smem.ndim == 3 else smem.at[pl.ds(0, block_q)]
            dkv_smem = smem.at[:, pl.ds(0, block_k)] if smem.ndim == 3 else smem.at[pl.ds(0, block_k)]

            def add_dq(q_first, dq, span=mine, col_off: int = 0):
                _coop_add_rotated(
                    family, consumers, index, dq, dq_ref, dq_smem, spec=walk.query_rotary,
                    rotary_refs=q_rotary_refs, row=row, head=head, first_pos=q_first, block=block_q,
                    columns=columns, span=span, col_off=col_off, interpret=walk.interpret)

            release_names = refill_names(family, stages, stats_streamed, anchored=False)
            overlap_douts = out_buffers > 1
            if exponents:
                step = functools.partial(_sixteen_step, walk, index, (k_smem, v_smem), exchanged,
                                         exponents[0], rows_of, coords_of, whole, add_dq, exchange,
                                         release_names, columns, dq_chunk, overlap_douts=overlap_douts)
            else:
                step = functools.partial(_coop_step, walk, index, (k_smem, v_smem), exchanged, rows_of,
                                         coords_of, whole, add_dq, exchange, release_names, columns, dq_chunk,
                                         overlap_douts=overlap_douts)

            segments = functools.partial(program.segmented, step, run)

            shapes = ((block_k, columns), (block_k, columns))
            dk, dv = walked_sums(walk, streams, views, (lo, hi), streamed, index, segments, shapes,
                                 scaled=bool(exponents), common=family.walks_streamed)
            if not walk.interpret:
                family.store_wait(0)
            _coop_add_rotated(
                family, consumers, index, dk, dk_ref, dkv_smem, spec=walk.key_rotary,
                rotary_refs=k_rotary_refs, row=row, head=key_head, first_pos=k_first, block=block_k,
                columns=columns, span=mine, interpret=walk.interpret)
            family.added(dv, dv_ref.at[row, pl.ds(k_first, block_k), key_head, mine], walk.interpret,
                         smem=dkv_smem)

        def producer():
            family.stream(streams, views, *streamed)

        run_consumer = (functools.partial(mosaic.per_role, roles=consumers,
                                          run=lambda role, _index: consumer(role))
                        if scopes_products(family) else consumer)
        family.scheduled(consumers, run_consumer, producer, static_consumers=scopes_products(family))

    stages = min(program.tiles.stages, q_steps)
    reduced = reducing(family, consumers, walk.reduces, scaled=staged_parts(query.dtype) > 1)
    products = coop_products(family, program.tiles, columns)
    tmem = family.product_columns(products) if products is not None else 0
    stats_streamed, out_buffers, (scoped, rings) = coop_staging(
        family, program.tiles, width, query.dtype, stages, reduced=reduced, products=products)

    def entry(*refs):
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings, products=products)

    launch, dq_shape = fused_kernel(walk, entry, (query, key, value), reduced, grid=grid,
                                    grid_names=grid_names,
                                    grouped=True, typed=False, shared=True, tmem=tmem)
    operands = (query, key, value, dout, peak, total, anchor, delta, key_index, *leaves)
    return fused_called(launch, operands, (shapes, groups), copies=None, grouped=True, dq_shape=dq_shape)
