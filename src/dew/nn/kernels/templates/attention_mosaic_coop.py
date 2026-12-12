"""Shared-keys fused Mosaic backward (`BackwardTiles.shared_keys`): consumers split one resident key block
and exchange weights/cotangents through shared memory."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import launches, targets, tuning
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    mosaic,
    mosaic_sm80,
    resources,
    ring_family,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention_mosaic_fused import (
    add_dq_strips,
    fused_reduces,
    opened_query_streams,
    refill_names,
    staged_parts,
    staged_products,
    stream_blocks,
    streamed_statistics,
    walked_sums,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    TileWalk,
    _coords,
    _Spans,
    _streamed,
    modelled,
    reducing,
    scopes_products,
    stated,
)
from dew.nn.kernels.templates.attention_mosaic_registers import dq_strip_width
from dew.nn.kernels.templates.attention_mosaic_scores import (
    _Backward,
    _parts_dq,
    _rescaled_parts,
    _tile_scores,
    k_working_bytes,
    launch_grid,
)


def coop_products(family: mosaic.Family, config: BackwardTiles, width: int, dtype) -> tuple | None:
    """Product scratch tuple for `_coop_launch` on consumer-issued scoped-product families (`tcgen05.chunks`),
    else None: each consumer holds two concurrent `(block_q, block_k / consumers)` score tiles (`S`, `dP`) in
    `together`, persistent `(block_k, width / consumers)` `dK`/`dV` accumulators in `sums`, and one fresh
    `(block_q, width / consumers)` `dQ` accumulator in `tmem`."""
    del dtype
    if not scopes_products(family) or family.places_on_role:
        return None
    columns = width // config.consumers
    keys = config.block_k // config.consumers
    return (config.consumers, (columns,), (), (), (columns, columns), (keys, keys))


def _coop_out_buffers(family: mosaic.Family, config: BackwardTiles, width: int, stages: int) -> int:
    """Output-add staging buffers per consumer in `_coop_allocations`: when a dedicated-producer ring family
    walks `stages >= 2` with chunked fp32 dQ adds, holding `douts` one deep frees a full tile stage for
    ringed `out_smem` buffers (`RingFamily.added`)."""
    columns = width // config.consumers
    chunk = stores.staged_columns(columns, (jnp.float32,))
    if (isinstance(family, ring_family.RingFamily) and family.bulk_exchange
            and not family.operands_in_registers and not family.feeds_itself
            and stages >= 2 and columns > chunk):
        return min(3, columns // chunk)
    return 1


def _coop_allocations(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                      reduced: int = 0, streamed: int | None = None,
                      target: targets.GpuTarget | None = None) -> tuple[list, dict]:
    """Scoped shared-memory and stream allocations for `_coop_launch`."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    columns = width // consumers
    chunk = stores.staged_columns(columns, (jnp.float32,))
    buffers = _coop_out_buffers(family, config, width, stages)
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
    if streamed is None:
        streamed = streamed_statistics(family, config, width, dtype, stages, reduced=reduced,
                                       allocations_of=_coop_allocations, anchored=False, target=target,
                                       products=coop_products(family, config, width, dtype))
    blocks = stream_blocks(block_q, width, dtype, streamed, anchored=False)
    if buffers > 1:
        joined = tuple(name for name in blocks if name != "douts")
        return scoped, family.streams(blocks, stages, consumers, joined=joined, depths={"douts": 1})
    # Joined under one barrier pair, as the fused launch's (`_fused_allocations`).
    return scoped, family.streams(blocks, stages, consumers, joined=tuple(blocks))


def _share_scores(walk: _Backward, share: int | jax.Array, resident: tuple, rows_of, coords_of, whole,
                  index, slots, *, masked: bool | None, whole_operands: bool = False) -> tuple:
    """Consumer `share`'s scores of query tile `index` over its share of the resident keys and values
    (`_tile_scores`, `[bq, bk / consumers]`, `whole_operands` as it takes them), and the shares it reads
    and writes: its keys' `pl.ds` of the block, its columns' of the head, and the tile's first query."""
    k_smem, v_smem = resident
    tiles, consumers = walk.program.tiles, walk.consumers
    keys, columns = tiles.block_k // consumers, k_smem.shape[-1] // consumers
    q_first = index * tiles.block_q
    own = pl.ds(share * keys, keys)
    coords = functools.partial(coords_of, q_first, read=walk.places_read(masked=masked))
    scores = _tile_scores(walk, (slots["queries"], functools.partial(slots.__getitem__, "douts")),
                          (k_smem.at[own], v_smem.at[own]),
                          rows_of(slots, q_first), coords, whole(index), (tiles.block_q, keys),
                          masked=masked, whole_operands=whole_operands)
    return scores, own, pl.ds(share * columns, columns), q_first


def _coop_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, rows_of, coords_of,
               whole, add_dq, exchange: mosaic.Exchange, refill_names: tuple[str, ...], index, slots, carry,
               accumulators, *, overlap_douts: bool = False, masked: bool | None = None):
    """Shared-keys consumer step for query tile `index` (exchanging weights/cotangents across warpgroups)."""
    k_smem = resident[0]
    family = walk.program.family
    dk_acc, dv_acc = accumulators
    (narrowed, part), own, mine, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole,
                                                         index, slots, masked=masked)
    q_slot, do_slot = slots["queries"], slots["douts"]
    weights_ref, cotangents_ref = exchanged.at[0], exchanged.at[1]
    exchange.claim()
    with family.staged_together():
        family.staged(narrowed, weights_ref.at[:, own])
        family.staged(part, cotangents_ref.at[:, own])
    exchange.publish()
    dq_chunk = dq_strip_width(family, mine.size, q_slot.dtype)
    if overlap_douts and not (dq_chunk < mine.size or refill_names):
        if family.products_overlap and not family.operands_in_registers and not walk.interpret:
            family.products(dv_acc, weights_ref.transpose((1, 0)), do_slot.at[:, mine])

            def release_and_dk():
                family.settled(1)
                slots.release("douts")
                family.products(dk_acc, cotangents_ref.transpose((1, 0)), q_slot.at[:, mine])

            _, dq = family.product_with(cotangents_ref, k_smem.at[:, mine],
                                        (walk.program.tiles.block_q, mine.size), release_and_dk)
        else:
            dv_acc = family.products(dv_acc, weights_ref.transpose((1, 0)), do_slot.at[:, mine])
            slots.release("douts")
            dk_acc = family.products(dk_acc, cotangents_ref.transpose((1, 0)), q_slot.at[:, mine])
            dq = family.product(cotangents_ref, k_smem.at[:, mine], (walk.program.tiles.block_q, mine.size))
            accumulators = (dk_acc, dv_acc)
        add_dq(q_first, dq)
    else:
        accumulators = staged_products(walk, accumulators, (weights_ref, cotangents_ref), (q_slot, do_slot),
                                       (cotangents_ref, k_smem, mine.size, dq_chunk), add_dq, q_first, slots,
                                       refill_names, looped=False, whole=mine)
    if family.products_overlap:
        family.settled(0)
    return carry, accumulators


def _sixteen_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, exponents, rows_of,
                  coords_of, whole, add_dq, exchange: mosaic.Exchange, refill_names: tuple[str, ...], index,
                  slots, carry, accumulators, *, overlap_douts: bool = False, masked: bool | None = None):
    """Shared-keys fp16 consumer step exchanging per-share running exponents and two-part operands."""
    k_smem = resident[0]
    family, tiles, consumers = walk.program.family, walk.program.tiles, walk.consumers
    operands, own, mine, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole, index,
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
    dq_chunk = dq_strip_width(family, mine.size, q_slot.dtype)
    add_dq_strips(
        k_smem, mine.size, dq_chunk,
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


@tuning.lowered_once(("walk",))
def _coop_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None, *,
                 walk: _Backward) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fast form's shared-keys launch (`BackwardTiles.shared_keys`): one resident key block per program
    walked by its reading query tiles (`_coop_step`), with each consumer adding its column share of dQ per
    tile and dK/dV into one shared ref (`stacked.zeros`). Returns fp32 dQ `[B, Qp, H, D]` and dK/dV
    `[B, Kp, KV, D]`."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads = key.shape[1], key.shape[2]
    program, consumers = walk.program, walk.consumers
    family = program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    columns = width // consumers
    q_steps = queries // block_q
    leaves, treedef = jax.tree.flatten(spans)
    # dK's and dV's zeros one ref of both, the program's views and the host's read of one grouping.
    shapes = [(batch, keys_padded, kv_heads, width)] * 2
    groups = stacked.groups(shapes)
    grid, grid_names = launch_grid(
        family, heads, batch, keys_padded // block_k, "k_tiles", causal=walk.spec.form == "causal",
        working_bytes=k_working_bytes(queries, width, value.shape[-1], query.dtype, dout.dtype, fused=True))

    def body(*refs, streams):
        (q_ref, k_ref, v_ref, do_ref, *stat_refs), refs = refs[:9], refs[9:]
        spans_of, refs = treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):]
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

            def add_dq(q_first, dq, span=mine):
                family.added(dq, dq_ref.at[row, pl.ds(q_first, block_q), head, span], walk.interpret,
                             smem=dq_smem)

            release_names = refill_names(family, stages, stats_streamed, anchored=False)
            overlap_douts = out_buffers > 1
            if exponents:
                step = functools.partial(_sixteen_step, walk, index, (k_smem, v_smem), exchanged,
                                         exponents[0], rows_of, coords_of, whole, add_dq, exchange,
                                         release_names, overlap_douts=overlap_douts)
            else:
                step = functools.partial(_coop_step, walk, index, (k_smem, v_smem), exchanged, rows_of,
                                         coords_of, whole, add_dq, exchange, release_names,
                                         overlap_douts=overlap_douts)

            segments = functools.partial(program.segmented, step, run)

            shapes = ((block_k, columns), (block_k, columns))
            dk, dv = walked_sums(walk, streams, views, (lo, hi), streamed, index, segments, shapes,
                                 scaled=bool(exponents), common=family.walks_streamed)
            if not walk.interpret:
                family.store_wait(0)
            for value, ref in ((dk, dk_ref), (dv, dv_ref)):
                family.added(value, ref.at[row, pl.ds(k_first, block_k), key_head, mine], walk.interpret,
                             smem=dkv_smem)

        def producer():
            family.stream(streams, views, *streamed)

        run_consumer = (functools.partial(mosaic.per_role, roles=consumers,
                                          run=lambda role, _index: consumer(role))
                        if scopes_products(family) else consumer)
        family.scheduled(consumers, run_consumer, producer, static_consumers=scopes_products(family))

    stages = min(program.tiles.stages, q_steps)
    out_buffers = _coop_out_buffers(family, program.tiles, width, stages)
    # Its dQ the accumulator it adds into in place, the one shape its launch states and its zeros take.
    dq_shape = (batch, queries, heads, width)
    reduced = reducing(family, consumers, walk.reduces, scaled=staged_parts(query.dtype) > 1)
    products = coop_products(family, program.tiles, width, query.dtype)
    tmem = family.product_columns(products) if products is not None else 0
    stats_streamed = streamed_statistics(family, program.tiles, width, query.dtype, stages, reduced=reduced,
                                         allocations_of=_coop_allocations, anchored=False, products=products)
    scoped, rings = _coop_allocations(family, program.tiles, width, query.dtype, stages,
                                      reduced=reduced, streamed=stats_streamed)

    def entry(*refs):
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings, products=products)

    launch = family.kernel(
        entry, out_type=(), grid=grid,
        grid_names=grid_names, consumers=consumers, interpret=walk.interpret,
        approx_math=walk.approx_math, name="attention_dkv_shared",
        registers=resources.Counted(walk.registers(dq=False)),
        # A score hook's warpgroups reserve their reduction scratch, and fp16's running scale's (`reducing`).
        reducing_warpgroups=reduced,
        reduces=fused_reduces(family, reduced) if family.operands_in_registers else True, tmem=tmem,
        # Its walk's statement, its work its emission's (`stated`); the model's products it owns
        # (`modelled`): dQ's, dK's, dV's and dP's.
        cost=stated(walk.spec, batch, heads,
                    tile_walk=TileWalk((queries, keys_padded), (block_q, block_k), keyed=True,
                                       sharing=consumers)),
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries,
                             2 * width + 2 * value.shape[-1]))
    # The accumulators' zeros this launch's own (`launches.filled`): unbound, every layer's were one buffer.
    dq = jax.new_ref(launches.filled(dq_shape, jnp.float32, query, dout))
    dkv = stacked.zeros(shapes, groups, query, dout)
    launch(query, key, value, dout, peak, total, anchor, delta, key_index, *leaves, dq, *dkv)
    dk, dv = stacked.read(dkv, groups)
    return jax.freeze(dq), dk, dv
