"""A selection's keys packed as bits on a GPU (`sparse_selection.selected_bits`' launch): each query's words
written where the template's walks read them, `[B, W, Q]`, a block of queries at a time.

XLA lays the packing out as its consumer's words, the words' queries minor: each output word a query's 32
gathers down the selection's columns, a query's row apart from its neighbour's (row 17106: 6.13 ms of a B200's
QSA step at 32768 queries, beside its top-k mask's 5.78 ms and its attention's 3.16 ms). A program here
takes a block of queries and of words: a word's 32 keys' entries read once, each bit's choices gathered along
its queries' rows of the selection (a word's keys' entries adjacent), its words written along the queries.
When `documents` are supplied, each query tile derives its overlapping word-block span `[first_blk, last_blk)`
so the grid launches only over document-local spans instead of every word block of the row (row 19032)."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import outputs, resources

QUERIES = 64
"""The queries a program packs."""
WORDS = 8
"""The words a program packs for each of its queries, 32 keys each."""
PACK_WARPS = 4
"""Warps per CTA for `packed_bits` and `packed_slot_bits`."""


def _doc_word_block_spans(
    query_ids: jax.Array, key_ids: jax.Array, num_q_tiles: int, num_w_blocks: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-`(row, query_tile)` half-open span `[first_blk, last_blk)` and per-block `int8` overlap mask
    `[rows, num_q_tiles, num_w_blocks]` of word blocks whose nonzero document ID intervals overlap the
    query tile's nonzero document IDs (sound for arbitrary document ordering)."""
    rows, queries = query_ids.shape
    keys = key_ids.shape[1]
    q_pad = num_q_tiles * QUERIES - queries
    k_pad = num_w_blocks * (WORDS * 32) - keys
    q_tiles = (jnp.pad(query_ids, ((0, 0), (0, q_pad)), constant_values=0) if q_pad else query_ids).reshape(
        rows, num_q_tiles, QUERIES)
    k_blks = (jnp.pad(key_ids, ((0, 0), (0, k_pad)), constant_values=0) if k_pad else key_ids).reshape(
        rows, num_w_blocks, WORDS * 32)
    hi = jnp.int32(jnp.iinfo(jnp.int32).max)
    lo = jnp.int32(jnp.iinfo(jnp.int32).min)
    q_live, k_live = q_tiles != 0, k_blks != 0
    q_min = jnp.min(jnp.where(q_live, q_tiles, hi), axis=-1)
    q_max = jnp.max(jnp.where(q_live, q_tiles, lo), axis=-1)
    k_min = jnp.min(jnp.where(k_live, k_blks, hi), axis=-1)
    k_max = jnp.max(jnp.where(k_live, k_blks, lo), axis=-1)
    overlap = (
        jnp.any(q_live, axis=-1)[:, :, None]
        & jnp.any(k_live, axis=-1)[:, None, :]
        & (q_min[:, :, None] <= k_max[:, None, :])
        & (k_min[:, None, :] <= q_max[:, :, None])
    )
    has_any = jnp.any(overlap, axis=-1)
    first_blk = jnp.where(has_any, jnp.argmax(overlap, axis=-1).astype(jnp.int32), num_w_blocks)
    last_blk = jnp.where(
        has_any,
        (num_w_blocks - jnp.argmax(overlap[:, :, ::-1], axis=-1)).astype(jnp.int32),
        first_blk,
    )
    return first_blk, last_blk, overlap.astype(jnp.int8)


def _resident_splits(rows: int, num_q_tiles: int, num_w_blocks: int, *,
                     interpret: bool = False) -> tuple[int, bool]:
    """Derive word-block grid parallelism `(splits, direct_blocks)` from usable CTA residency on the active
    GPU target (`row 19554`): when the full `(rows, num_w_blocks, num_q_tiles)` grid fits within two resident
    waves of `PACK_WARPS`-warp CTAs, launch one CTA per word block with no separate zero-fill kernel; at
    longer horizons, launch enough splits to saturate full CTA residency over document-local spans."""
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    processors = target.multiprocessors or 1
    resident = max(1, resources.thread_programs(target, PACK_WARPS * target.multiprocessor.warp_threads, 0))
    target_ctas = processors * resident
    if rows * num_w_blocks * num_q_tiles <= 2 * target_ctas:
        return num_w_blocks, True
    splits = min(num_w_blocks, max(1, pl.cdiv(target_ctas, max(1, rows * num_q_tiles))))
    return splits, splits == num_w_blocks


def _packed_bits_operands(selection, entry_i32, own, documents, words: int, rows: int, queries: int,
                          num_q_tiles: int, num_w_blocks: int, *, interpret: bool = False
                          ) -> tuple[tuple, dict[int, int], tuple[int, int, int], int, bool]:
    """Assemble `(operands, aliases, grid, splits, direct_blocks)` for `packed_bits`."""
    own_op = () if own is None else (own.astype(jnp.int32),)
    if documents is None:
        return (selection, entry_i32, *own_op), {}, (rows, num_w_blocks, num_q_tiles), num_w_blocks, True
    q_ids, k_ids = (ids.astype(jnp.int32) for ids in documents)
    first_blk, last_blk, overlap_i8 = _doc_word_block_spans(q_ids, k_ids, num_q_tiles, num_w_blocks)
    splits, direct_blocks = _resident_splits(rows, num_q_tiles, num_w_blocks, interpret=interpret)
    if direct_blocks:
        operands = (selection, entry_i32, *own_op, q_ids, k_ids, overlap_i8)
        aliases: dict[int, int] = {}
    else:
        out_init = launches.filled((rows, words, queries), jnp.int32, selection, rows=0)
        operands = (selection, entry_i32, *own_op, q_ids, k_ids, first_blk, last_blk, overlap_i8, out_init)
        aliases = {len(operands) - 1: 0}
    return operands, aliases, (rows, splits, num_q_tiles), splits, direct_blocks


def packed_bits(chosen, entry, own=None, documents=None, *, interpret: bool = False):
    """The words `[B, W, Q]` (int32, bit `b` of word `w` key `32 w + b`) of a selection `chosen` `[B, Q, T]`:
    key `k`'s bit its entry's choice (`entry` `[B, 32 W]`, outside `[0, T)` none), or within its query's own
    run (`own` `[B, Q, 2]`, where given), and where `documents` `([B, Q], [B, 32 W])` are given, only for the
    queries of its id, a key of id 0 none's (`sparse_selection._packed_xla`'s bits)."""
    rows, queries, entries = chosen.shape
    words = entry.shape[-1] // 32
    selection = chosen.astype(jnp.int8)
    entry_i32 = entry.astype(jnp.int32)
    if words == 0 or queries == 0 or rows == 0:
        return jnp.zeros((rows, words, queries), jnp.int32)
    num_w_blocks, num_q_tiles = pl.cdiv(words, WORDS), pl.cdiv(queries, QUERIES)
    operands, aliases, grid, splits, direct_blocks = _packed_bits_operands(
        selection, entry_i32, own, documents, words, rows, queries, num_q_tiles, num_w_blocks,
        interpret=interpret)

    def kernel(chosen_ref, entry_ref, *refs):
        own_ref, *rest = (None, *refs) if own is None else refs
        if documents is not None and direct_blocks:
            qid_ref, kid_ref, ov_ref, out_ref = rest
            first_blk_ref = last_blk_ref = None
        elif documents is not None:
            qid_ref, kid_ref, first_blk_ref, last_blk_ref, ov_ref, _aliased_ref, out_ref = rest
        else:
            qid_ref = kid_ref = first_blk_ref = last_blk_ref = ov_ref = None
            (out_ref,) = rest
        row, prog_b, tile = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        query = tile * QUERIES + jnp.arange(QUERIES)
        held = query < queries
        run = None if own_ref is None else tuple(
            triton.load(own_ref.at[row, query, end], mask=held, other=0)[:, None] for end in (0, 1))
        own_id = (triton.load(qid_ref.at[row, query], mask=held, other=0)[:, None]
                  if qid_ref is not None else None)

        def store_block(block, packed):
            word = block * WORDS + jnp.arange(WORDS)
            within = word < words
            triton.store(out_ref.at[row, word[:, None], query[None, :]], packed.T,
                         mask=within[:, None] & held[None, :])

        def pack_block(block):
            word = block * WORDS + jnp.arange(WORDS)
            within = word < words

            def bit_body(bit, packed):
                key = word * 32 + bit
                at = triton.load(entry_ref.at[row, key], mask=within, other=-1)
                named = (at >= 0) & (at < entries)
                if kid_ref is not None:
                    key_id = triton.load(kid_ref.at[row, key], mask=within, other=0)[None, :]
                    same_doc = (key_id == own_id) & (key_id != 0)
                    load_mask = held[:, None] & named[None, :] & same_doc
                else:
                    same_doc = None
                    load_mask = held[:, None] & named[None, :]
                seen = triton.load(chosen_ref.at[row, query[:, None], jnp.clip(at, 0, entries - 1)[None, :]],
                                   mask=load_mask, other=0) != 0
                if run is not None:
                    seen = seen | ((key[None, :] >= run[0]) & (key[None, :] < run[1]))
                if same_doc is not None:
                    seen = seen & same_doc
                return packed | jnp.where(seen, jnp.left_shift(jnp.int32(1), bit), 0)

            packed = jax.lax.fori_loop(0, 32, bit_body, jnp.zeros((QUERIES, WORDS), jnp.int32))
            store_block(block, packed)

        if documents is not None and direct_blocks:
            assert ov_ref is not None
            jax.lax.cond(
                ov_ref[row, tile, prog_b] != 0,
                lambda: pack_block(prog_b),
                lambda: store_block(prog_b, jnp.zeros((QUERIES, WORDS), jnp.int32)),
            )
        elif documents is not None:
            assert first_blk_ref is not None and last_blk_ref is not None and ov_ref is not None
            lo_blk = first_blk_ref[row, tile] + prog_b
            hi_blk = last_blk_ref[row, tile]
            steps = jnp.maximum(0, (hi_blk - lo_blk + splits - 1) // splits)

            def body(step, _):
                block = lo_blk + step * splits
                jax.lax.cond(ov_ref[row, tile, block] != 0, lambda: pack_block(block), lambda: None)

            jax.lax.fori_loop(0, steps, body, None)
        else:
            pack_block(prog_b)

    moved = sum(operand.size * operand.dtype.itemsize for operand in operands) + 4 * rows * words * queries
    return launches.pallas_call(
        kernel, name="packed_bits", grid=grid,
        out_shape=outputs.output(jnp.int32, outputs.axis(selection, 0), words, outputs.axis(selection, 1)),
        input_output_aliases=aliases, interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=PACK_WARPS, num_stages=1),
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=moved))(*operands)


def packed_slot_bits(slots, count, keys: int, documents: tuple[jax.Array, jax.Array], *,
                     interpret: bool = False):
    """Pack each query's ascending kept cache `slots` `[B, Q, K]` (first `count` `[B, Q]` live) filtered by
    `documents` `([B, Q], [B, keys])` directly into `[B, W, Q]` `int32` words (`selected_slot_bits`, rows
    19335, 19417) across a parallel `(rows, ceil(words / WORDS), ceil(queries / tile))` CTA grid: each CTA
    binary-searches its `WORDS * 32` key window in `slots`, accumulates all `WORDS` words in registers, and
    emits one coalesced store with zero zero-init kernel and zero global read-modify-writes."""
    from dew.nn.kernels.templates.attention import bits_words

    rows, queries, kept = slots.shape
    words = bits_words(keys)
    slots_i32 = slots.astype(jnp.int32)
    count_i32 = count.astype(jnp.int32)
    if words == 0 or queries == 0 or rows == 0 or kept == 0:
        return jnp.zeros((rows, words, queries), jnp.int32)
    q_ids, k_ids = documents[0].astype(jnp.int32), documents[1].astype(jnp.int32)
    tile = max(16, min(QUERIES, pl.next_power_of_2(queries)))
    num_w_blocks = pl.cdiv(words, WORDS)
    num_q_tiles = pl.cdiv(queries, tile)
    search_steps = kept.bit_length()
    operands = (slots_i32, count_i32, q_ids, k_ids)

    def kernel(slots_ref, count_ref, qid_ref, kid_ref, out_ref):
        row, w_block, prog_q = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        q = prog_q * tile + jnp.arange(tile)
        held = q < queries
        q_count = jnp.minimum(triton.load(count_ref.at[row, q], mask=held, other=0), jnp.int32(kept))
        q_doc = triton.load(qid_ref.at[row, q], mask=held, other=0)
        word = w_block * WORDS + jnp.arange(WORDS)
        within_w = word < words
        key_lo = jnp.int32(w_block * WORDS * 32)
        key_hi = jnp.minimum(jnp.int32(keys), key_lo + jnp.int32(WORDS * 32))

        def lower_bound(target):
            def step(_, bounds):
                lo, hi = bounds
                mid = (lo + hi) >> 1
                active = held & (lo < hi)
                slot_at = triton.load(slots_ref.at[row, q, jnp.where(active, mid, 0)], mask=active, other=0)
                return jnp.where(active & (slot_at < target), mid + 1, lo), jnp.where(
                    active & (slot_at >= target), mid, hi)

            return jax.lax.fori_loop(0, search_steps, step, (jnp.zeros((tile,), jnp.int32), q_count))[0]

        idx_lo, idx_hi = lower_bound(key_lo), lower_bound(key_hi)
        steps = jnp.max(jnp.where(held, idx_hi - idx_lo, jnp.int32(0)))
        w_range = jnp.arange(WORDS, dtype=jnp.int32)[None, :]

        def pack_step(step, packed):
            slot_pos = idx_lo + step
            in_span = held & (slot_pos < idx_hi)
            slot = triton.load(slots_ref.at[row, q, jnp.where(in_span, slot_pos, 0)], mask=in_span, other=-1)
            valid = in_span & (slot >= key_lo) & (slot < key_hi)
            safe = jnp.where(valid, slot, 0)
            k_doc = triton.load(kid_ref.at[row, safe], mask=valid, other=0)
            live = valid & (k_doc == q_doc) & (k_doc != 0)
            rel = safe - key_lo
            w_off = rel >> 5
            bit = jnp.left_shift(jnp.int32(1), rel & 31)
            return packed | jnp.where(live[:, None] & (w_off[:, None] == w_range), bit[:, None], 0)

        packed = jax.lax.fori_loop(0, steps, pack_step, jnp.zeros((tile, WORDS), jnp.int32))
        triton.store(out_ref.at[row, word[:, None], q[None, :]], packed.T,
                     mask=within_w[:, None] & held[None, :])

    moved = sum(op.size * op.dtype.itemsize for op in operands) + 4 * rows * words * queries
    return launches.pallas_call(
        kernel, name="packed_slot_bits", grid=(rows, num_w_blocks, num_q_tiles),
        out_shape=outputs.output(jnp.int32, outputs.axis(slots_i32, 0), words, outputs.axis(slots_i32, 1)),
        interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=1),
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=moved))(*operands)
