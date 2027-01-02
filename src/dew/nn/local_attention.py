"""Attention over nearby keys in memory linear in the sequence: sliding windows
and chunked local attention, run as one whole call where the attention template
takes it (its spans, a chunk each query's run of keys) or a kernel takes the
window as a flag, else as banded blocks of the span."""

import functools

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from dew.layout import prefix_sum, valid_order
from dew.mesh import SEQUENCE_AXIS, logical_spec

from .attention import (
    AttentionImpl,
    attention_kernel,
    mask_kernel,
    resolve_implementation,
    scaled_dot_product_attention,
)
from .attention_kernels import RIME_ATTENDED, SPLASH_LANES
from .attention_masks import chunk_mask, combined_attention_mask
from .attention_parallel import query_split, split_with_queries, tensor_shards
from .documents import with_documents
from .inputs import sequence_blocks
from .residuals import Residual
from .scatter import gather_positions
from .sharding import (
    HEADS,
    KV_HEADS,
    explicit_spec,
    manual_map,
    rows_like,
    rows_spec,
    sequence_shards,
    spec_partitions,
)
from .visibility import same_chunk, visible


def _banded(x, before=None):
    """Each block of `[B, n, W, ...]` behind the block before it: `[B, n, 2W, ...]`.

    `before` `[B, 1, V, ...]` is the block before the first: under a sequence
    axis, the `V` rows before the shard's first, one block of `W` rows reading
    `[B, 1, V + W, ...]`. None is zeros, whose rows are negative and so outside
    every query's causal reach.
    """
    if before is None:
        before = jnp.zeros_like(x[:, :1])
    previous = before if x.shape[1] == 1 else jnp.concatenate([before, x[:, :-1]], axis=1)
    return jnp.concatenate([previous, x], axis=2)


def local_attention(query, key, value, *, window: int | None = None, chunk: int | None = None,
                    places=None, segment_ids=None, max_segments=None, valid=None, key_valid=None,
                    right_padded: bool = False, dtype=None, precision=None, force_fp32_for_softmax=True,
                    implementation: AttentionImpl = 'auto', sinks=None, softcap=None):
    """Causal self-attention in which each query reads only nearby keys, in
    memory linear in the sequence.

    `window=w` is sliding attention: a query reads itself and the w - 1 keys
    before it (Mistral, Gemma, MaxText's `sliding_window_size`). `chunk=c` is
    chunked local attention: a query reads the keys at or before it in its
    chunk, `place // c` (Llama 4's `attention_chunk_size`). Exactly one is
    set. Both count tokens: `places` `[S]` or `[B, S]` are each token's place
    counted over its document's real tokens (`dew.nn.inputs.counted_places`,
    None for the row index), `segment_ids` keeps packed documents apart (0 is
    padding), at most `max_segments` a row (`Coordinates.max_segments`), and
    `valid` `[B, S]` drops the keys it marks False, its tokens counted
    without them; `key_valid` `[B, S]` hides the keys it marks False from every
    query, its tokens counted and attending all the same
    (`AttentionMetadata.key_valid`); `right_padded` says each row's valid slots
    come first (`AttentionMetadata.right_padded`).

    No `[S, S]` array is built above two spans. A call the attention template
    takes runs whole as its spans, which it walks tile by tile: the window, or
    each query's run of its chunk's keys (`chunk_runs`), with the documents,
    the valid keys, the sinks (a head's `[H]`, or a query's own `[B, S, H]`, which
    its blocks fold with the queries) and the softcap. A window flash, cudnn (no
    sinks) or splash takes as a flag, without packing, runs there, skipping
    blocks outside it. Elsewhere chunks that start at row multiples fold into
    the batch, and everything else runs banded: query blocks of the span against their own block and the one
    before under a `[W, 2W]` mask, so the logits are `[S, 2W]` per head. Banding
    pads to whole spans, so at most two spans take the dense call. A row with
    padding among its tokens runs on its real tokens alone (`compacted`), so
    a window's or a chunk's keys sit within the band, as the cache holds them.
    """
    if (window is None) == (chunk is None):
        raise ValueError("local attention takes exactly one of window and chunk")
    span = window if window is not None else chunk
    assert span is not None
    if span < 1:
        raise ValueError(f"a local span is a positive number of keys, got {span}")
    length = query.shape[1]
    if key.shape[1] != length:
        raise ValueError(
            f"local attention is self-attention: {length} queries against "
            f"{key.shape[1]} keys")
    attend = functools.partial(
        _local_attention, window=window, chunk=chunk, max_segments=max_segments, dtype=dtype,
        precision=precision, force_fp32_for_softmax=force_fp32_for_softmax, implementation=implementation,
        softcap=softcap)
    # A window counts tokens by their distance alone, so only a chunk reads the places, at 32 bits at
    # least: a chunk past a narrower dtype's largest is no number of it.
    if chunk is None or places is None:
        places = None
    else:
        places = jnp.asarray(places)
        places = places.astype(jnp.promote_types(places.dtype, jnp.int32))
    if valid is not None and not right_padded:
        return compacted(attend, query, key, value, places, segment_ids, valid, key_valid=key_valid,
                         sinks=sinks)
    return attend(query, key, value, places=places, segment_ids=segment_ids, valid=valid, key_valid=key_valid,
                  sinks=sinks)


def _local_attention(query, key, value, *, window, chunk, places, segment_ids, max_segments, valid,
                     dtype, precision, force_fp32_for_softmax, implementation, softcap, key_valid=None,
                     sinks=None):
    """`local_attention` over rows whose real tokens come first, each token's chunk place given
    (`places`, None for the row index): its keys the real ones (`valid`, which number the documents too)
    the call does not hide (`key_valid`)."""
    keys = valid if key_valid is None else (
        jnp.asarray(key_valid, bool) if valid is None else jnp.asarray(valid, bool) & key_valid)
    length = query.shape[1]
    span = window if window is not None else chunk
    assert span is not None
    whole = functools.partial(
        scaled_dot_product_attention, query, key, value, dtype=dtype, precision=precision,
        force_fp32_for_softmax=force_fp32_for_softmax, sinks=sinks, softcap=softcap)
    resolved = resolve_implementation(
        implementation, query, key, value=value, dtype=dtype, precision=precision,
        force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap, sinks=sinks,
        causal=True, sliding_window=window, segment_ids=segment_ids, max_segments=max_segments).kernel
    if resolved in RIME_ATTENDED:
        # Rime's launch, or its meaning blockwise, walks only the key tiles its spans reach, in memory
        # linear in the sequence, so it takes the whole call: the window, or each query's run of its chunk's
        # keys (`chunk_runs`), with the documents, the valid keys, the sinks and the softcap as they are, no
        # band and no mask.
        runs = (None if chunk is None
                else chunk_runs(places, segment_ids, valid, query.shape[0], length, chunk))
        return whole(implementation=implementation, causal=True, sliding_window=window,
                     segment_ids=segment_ids, max_segments=max_segments, key_valid=keys, key_runs=runs)
    if window is not None and keys is None:
        # An explicit 'tpu' at a length splash cannot tile would reach the
        # flash kernel, whose default 128-row blocks must divide the length
        # (flash_attention.py:113-128, 1707-1715), so it would raise there.
        on_splash = resolved == 'tpu' and length % SPLASH_LANES == 0
        # A split kernel's arms both take the window: its inference's (FlashAttention's, cuDNN's) and its
        # training's, Rime's.
        windowed = (resolved in ('flash', 'flash_inference')
                    or (resolved in ('cudnn', 'cudnn_inference', 'tpu') and sinks is None))
        # Flash takes packed documents as its varlen sequences where their cap is declared.
        packs = segment_ids is None or (resolved == 'flash' and max_segments is not None)
        if on_splash or (packs and (windowed or length <= 2 * span)):
            return whole(implementation=implementation, causal=True, sliding_window=window,
                         segment_ids=segment_ids, max_segments=max_segments)
    # Past the whole call, a mask built here is at most `[S, 2W]` per head, which cuDNN takes as its
    # additive bias (`mask_kernel`'s `as_bias`): flash takes no mask, and the whole call's packed documents
    # keep cuDNN off it, so the band goes to cuDNN where it takes the call, a kernel a run's context forces
    # as forced.
    masked = mask_kernel(implementation, query, key, value=value, as_bias=True, dtype=dtype,
                         precision=precision, force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap,
                         sinks=sinks is not None)
    shards = sequence_shards()
    # Under a sequence axis each shard's first block reads the `span` rows
    # before it, from as many earlier shards as hold them
    # (`_local_over_sequence`); a sequence the axis splits unevenly takes the
    # dense call, whose mask the sequence exchange carries.
    halo = length % shards == 0
    if (length <= 2 * span or not halo) and chunk is None:
        # A window over documents and real keys is the template's spans, which the whole call reads as
        # they are where its kernel takes them, else as the mask they mean (`visibility_mask`).
        return whole(implementation=implementation if implementation == 'auto' else masked, causal=True,
                     sliding_window=window, segment_ids=segment_ids, max_segments=max_segments,
                     key_valid=keys)
    if length <= 2 * span or not halo:
        # A mask pairs every query with every key, which an Explicit axis splitting both sides of it
        # would place twice, so the `[B, S]` fields it is built from are each device's whole.
        segment_ids, keys, places = (None if x is None else rows_like(jnp.asarray(x), jnp.asarray(x))
                                     for x in (segment_ids, keys, places))
        chunked = jnp.arange(length) if places is None else places
        mask = (None if chunk is None or (places is None and length <= chunk)
                else chunk_mask(chunked, chunked, chunk))
        if segment_ids is not None:
            mask = with_documents(mask, segment_ids)
        if keys is not None:
            live = jnp.asarray(keys, bool)[:, None, None, :]
            mask = live if mask is None else mask & live
        if mask is None:
            return whole(implementation=implementation, causal=True, sliding_window=window)
        return whole(implementation=masked, mask=combined_attention_mask(
            length, length, causal=True, sliding_window=window, mask=mask))
    kernel = functools.partial(
        attention_kernel, dtype=dtype, precision=precision,
        force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap)
    if shards > 1:
        out = _local_over_sequence(
            kernel, query, key, value, shards, window=window, chunk=chunk, places=places,
            segment_ids=segment_ids, valid=keys, sinks=sinks, implementation=implementation,
            masked=masked)
    else:
        out = _local_blocks(kernel, query, key, value, window=window, chunk=chunk, places=places,
                            segment_ids=segment_ids, valid=keys, sinks=sinks,
                            implementation=implementation, masked=masked)
    return checkpoint_name(out, Residual.ATTENTION_OUTPUT)


def chunk_runs(places, segment_ids, valid, rows: int, length: int, chunk: int) -> jax.Array:
    """Each query's run of keys `[lo, hi)` `[B, S, 1, 2]` (`attention_masks.spans`' `runs`): its own chunk's
    keys of `chunk` places at or before it within its document, chunked attention's, as the spans take a
    chunk (`attention_masks.spans`' `chunk`, the one algorithm), one interval a query, which every walk
    reads. `places` `[S]` or `[B, S]`, None for the row index. The keys `valid` `[B, S]` does not
    mark are no document's (id 0, padding): a compacted row's padding sits after its tokens at places
    that restart (`compacted`), which the search along a document's places would read as its own."""
    from .attention_masks import spans as spanned

    positions = None
    if places is not None:
        place = jnp.broadcast_to(jnp.atleast_2d(jnp.asarray(places)), (rows, length))
        positions = place, place
    if valid is not None:
        segment_ids = jnp.where(valid, 1 if segment_ids is None else segment_ids, 0)
    spans = spanned(length, length, rows, causal=True, chunk=chunk, positions=positions,
                    segment_ids=segment_ids)
    return jnp.stack([spans.start, spans.end], axis=-1)[:, :, None, :]


def compacted(attend, query, key, value, places, segment_ids, valid, key_valid=None, sinks=None):
    """`attend` over each row's real tokens moved to its front in order, their
    places and documents with them, and its outputs moved back to their slots:
    the one move every attention over rows with padding among their tokens
    shares, this module's local attention and a tier-3 model's attention
    (`dew.interop.torchax_fallback`) alike.

    A window spans `window` tokens and a chunk `chunk` places, and padding
    among a row's tokens spreads them over more slots than the band before a
    query holds: real slots 0, 3, 6 and 9 at places 0 to 3 are one chunk of 4
    the band of slot 9 reads only from slot 4 on, and a window of 2 at slot 9
    reads slot 6 though no slot between holds a token. Compacted, a window's
    or a chunk's real tokens sit within that many consecutive slots. Given
    places move with their tokens; without them each token's place is its
    compacted slot, its rank among the row's tokens. The padding's outputs
    come back unspecified. The moves sort along the sequence, which JAX
    refuses over an Explicit axis that splits it, so each operand is moved
    with its sequence whole and placed back as it came (`gather_positions`):
    a sequence axis still runs the band on its own slices, its halo of
    compacted tokens. The keys' validity a call states (`key_valid`) moves with its tokens where given, and
    a query's own sinks (`[B, S, H]`) with their queries; a head's (`[H]`) pass as they are."""
    batch, length = valid.shape
    real = jnp.asarray(valid, bool)
    order, count = valid_order(real)
    # Each slot's column in that order: a real token's rank among the real, a padding slot's after them.
    column = jnp.where(real, prefix_sum(real, dtype=jnp.int32) - 1,
                       count[:, None] + prefix_sum(~real, dtype=jnp.int32) - 1)

    def moved(x, to):
        return gather_positions(jnp.asarray(x), to, mode="promise_in_bounds")

    hidden = {} if key_valid is None else {"key_valid": moved(jnp.asarray(key_valid, bool), order)}
    if sinks is not None:
        hidden["sinks"] = moved(sinks, order) if jnp.ndim(sinks) == 3 else sinks
    out = attend(*(moved(x, order) for x in (query, key, value)),
                 places=None if places is None else moved(jnp.broadcast_to(places, (batch, length)), order),
                 segment_ids=None if segment_ids is None else moved(segment_ids, order),
                 valid=moved(jnp.asarray(valid, bool), order), **hidden)
    return moved(out, column)


def _local_over_sequence(kernel, query, key, value, shards: int, *, window, chunk, places,
                         segment_ids, valid, sinks, implementation, masked):
    """`_local_blocks` over a sequence the mesh's sequence axis splits, in a
    `shard_map`: each shard computes its own rows, and its first block reads
    the `span` keys, values, places, segment ids and validity before it, one
    `ppermute` from each earlier shard that holds some of them (the previous
    one alone where a shard's slice is at least `span` long; zeros before the
    sequence's first). That halo is all that crosses the interconnect; chunks
    starting at the shard boundaries need none.
    Heads split over the tensor axis as the exchanges split them."""
    batch, length = query.shape[:2]
    span = window if window is not None else chunk
    assert span is not None
    queries = logical_spec(HEADS, query.shape)
    key, value = split_with_queries(key, value, tensor_shards(query))
    keys = logical_spec(KV_HEADS, key.shape)
    fields = {}
    if places is not None:
        fields['places'] = jnp.broadcast_to(jnp.asarray(places), (batch, length))
    if segment_ids is not None:
        fields['segment_ids'] = segment_ids
    if valid is not None:
        fields['valid'] = jnp.asarray(valid, bool)
    # Each `[B, S]` field split as the queries' rows and sequence are, where an Explicit axis splits them.
    placed = explicit_spec(query)
    if placed is not None:
        split = jax.sharding.NamedSharding(
            placed.mesh, jax.sharding.PartitionSpec(*spec_partitions(placed.spec, 2)[:2]))
        fields = {name: jax.sharding.reshard(field, split) for name, field in fields.items()}
    specs = [query_split(("activation_batch", "activation_length"), field, queries, query.shape)
             for field in fields.values()]
    if sinks is not None:
        fields['sinks'] = sinks
        named = (("activation_heads",) if jnp.ndim(sinks) == 1
                 else ("activation_batch", "activation_length", "activation_heads"))
        specs.append(query_split(named, sinks, queries, query.shape))
    names = tuple(fields)
    local_length = length // shards
    # Chunks that start at every shard's first row stay inside their shard.
    aligned = chunk is not None and places is None and local_length % chunk == 0
    # The shards a first block's `span` rows before it lie on.
    reach = -(-span // local_length)

    def local(query, key, value, *arrays):
        given = dict(zip(names, arrays, strict=True))

        def last_rows(x):
            if x is None:
                return None
            tail = x[:, max(local_length - span, 0):]
            # The earlier shards holding the rows, the furthest first, each its tail.
            held = [jax.lax.ppermute(tail, SEQUENCE_AXIS,
                                     [(shard, shard + apart) for shard in range(shards - apart)])
                    for apart in range(reach, 0, -1)]
            return jnp.concatenate(held, axis=1)[:, -span:]

        before = None if aligned else tuple(
            last_rows(x) for x in (key, value, given.get('places'),
                                   given.get('segment_ids'), given.get('valid')))
        return _local_blocks(
            kernel, query, key, value, window=window, chunk=chunk, places=given.get('places'),
            segment_ids=given.get('segment_ids'), valid=given.get('valid'), sinks=given.get('sinks'),
            implementation=implementation, masked=masked,
            offset=jax.lax.axis_index(SEQUENCE_AXIS) * local_length, before=before)

    attended = manual_map(local, (queries, keys, keys, *specs), queries)
    return attended(query, key, value, *fields.values())


def _local_blocks(kernel, query, key, value, *, window, chunk, places, segment_ids, valid, sinks,
                  implementation, masked, offset=0, before=None):
    """`local_attention`'s blocked computation over the `[B, S, ...]` rows it
    is handed, which start at row `offset` of the sequence, a query's own sinks
    (`[B, S, H]`) folded into blocks with it, a head's (`[H]`) every block's.
    Its blocks are `span` rows, or the rows it is handed where fewer (a
    sequence shard's slice, one block), each against the `span` rows before it
    and its own.

    `before` holds what the first rows read before them: the previous `span`
    rows' keys, values, places, segment ids and validity, each None where
    the call has none. None is the start of the sequence, where nothing comes
    before, and chunks start at row multiples from there."""
    batch, length = query.shape[0], query.shape[1]
    span = window if window is not None else chunk
    assert span is not None
    width = min(span, length)
    blocks = -(-length // width)
    flags_only = segment_ids is None and valid is None

    def folded(x, columns: int):
        return x.reshape(batch * blocks, columns, *x.shape[3:])

    def row_blocks(x):
        return sequence_blocks(jnp.broadcast_to(jnp.asarray(x), (batch, length)), width, blocks)

    def preceding(index):
        # The halo field at `index`, as the one block before the first.
        return None if before is None else before[index][:, None]

    if sinks is not None and jnp.ndim(sinks) == 3:
        sinks = folded(sequence_blocks(sinks, width, blocks), width)
    kernel = functools.partial(kernel, sinks=sinks)

    if chunk is not None and places is None and before is None:
        mask = None
        if not flags_only:
            keep = jnp.ones((batch, blocks, width, width), bool)
            if segment_ids is not None:
                segments = row_blocks(segment_ids)
                keep = keep & ((segments[..., :, None] == segments[..., None, :])
                               & (segments[..., :, None] != 0))
            if valid is not None:
                keep = keep & row_blocks(jnp.asarray(valid, bool))[..., None, :]
            mask = keep.reshape(batch * blocks, 1, width, width)
            implementation = masked
        out = kernel(*(folded(sequence_blocks(x, width, blocks), width) for x in (query, key, value)),
                     implementation=implementation, causal=True, mask=mask)
    else:
        band = span + width
        rows = offset + jnp.arange(blocks * width).reshape(1, blocks, width)
        # Each block's keys: the `span` rows before its first, then its own.
        key_rows = jnp.concatenate([rows[..., :1] - span + jnp.arange(span), rows], axis=-1)
        keep = ((key_rows[..., None, :] >= 0)
                & visible(rows[..., :, None], key_rows[..., None, :], causal=True, window=window))
        keep = jnp.broadcast_to(keep, (batch, blocks, width, band))
        if chunk is not None and places is None:
            keep = keep & same_chunk(rows[..., :, None], key_rows[..., None, :], chunk)
        elif chunk is not None:
            blocked = row_blocks(places)
            keep = keep & same_chunk(blocked[..., :, None], _banded(blocked, preceding(2))[..., None, :],
                                     chunk)
        if segment_ids is not None:
            segments = row_blocks(segment_ids)
            keep = keep & ((segments[..., :, None] == _banded(segments, preceding(3))[..., None, :])
                           & (segments[..., :, None] != 0))
        if valid is not None:
            keep = keep & _banded(row_blocks(jnp.asarray(valid, bool)),
                                  preceding(4))[..., None, :]
        out = kernel(folded(sequence_blocks(query, width, blocks), width),
                     folded(_banded(sequence_blocks(key, width, blocks), preceding(0)), band),
                     folded(_banded(sequence_blocks(value, width, blocks), preceding(1)), band),
                     implementation=masked,
                     mask=keep.reshape(batch * blocks, 1, width, band))
    unfolded = (batch, blocks * width, *out.shape[2:])
    return jax.lax.reshape(out, unfolded, out_sharding=rows_spec(out, len(unfolded)))[:, :length]

