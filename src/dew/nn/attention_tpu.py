"""Attention's TPU routes: the pallas splash kernel (`splash_attention`) and its mask descriptor, and the
older pallas flash kernel behind it for the masks splash cannot carry (`tpu_attention`).
"""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config

from .attention_kernels import SPLASH_LANES
from .attention_masks import (
    KeyBits,
    repeat_kv_heads,
    structural_mask,
    valid_ids,
    visibility_mask,
    visibility_rows,
)
from .attention_parallel import four_dimensional, on_attention_shards, visibility_axes
from .derivative_kinds import KernelGlue
from .derivatives import Realization, Reverse, Statement, bind
from .documents import CrossDocuments, document_ids
from .precision import at_precision
from .precision_values import asks_default_precision
from .sharding import SCORES, varying_like
from .visibility import window_sides, windowed


def tpu_attention(query, key, value, bias, mask, causal, sliding_window, *,
                  softcap, sinks, segment_ids, interpret: bool, descriptor, documents=None):
    """Attend on pallas: splash where its descriptor covers the call, flash
    everywhere else.

    Splash is block-sparse: its mask is a descriptor built with the executable,
    passed as `descriptor` by the caller together with its derivative rule,
    so a causal or windowed sequence costs its live blocks, and packed segment
    ids are a kernel argument. A device mask is sharded with the call and supplied
    to Splash's dynamic block processor. Flash takes bias, per-query sinks,
    and lengths that do not tile Splash's grid.
    `interpret` runs Splash's and Flash's arithmetic off a TPU for an explicit 'tpu'.
    Document 0 of the call's own `documents` (padding) reads nothing and lends
    nothing on either kernel, whatever ids the kernel reads (`segment_ids`, None
    where the call's mask holds them, Splash's head-valid key ids).
    """
    if descriptor is None and softcap is not None:
        raise ValueError(
            "attention implementation 'tpu' takes a softcap only on the splash kernel, and this call has a "
            "bias, a query's own sinks, a mask splash cannot describe or a length that is not a multiple of "
            f"{SPLASH_LANES}. Use dew.kernels.use(attention='xla').")

    def local(query, key, value, bias=None, mask=None, sinks=None, padded=None, padding=None, **ids):
        segment_ids = (CrossDocuments(ids["segment_ids"], ids["key_ids"])
                       if "key_ids" in ids else ids.get("segment_ids"))

        def kernel(query, key, value):
            if descriptor is None:
                return pallas_flash_attention(query, key, value, bias, mask, causal,
                                              sliding_window, segment_ids, sinks, interpret=interpret)
            return splash_attention(query, key, value, descriptor if mask is None else mask, softcap=softcap,
                                    sinks=sinks, segment_ids=segment_ids, interpret=interpret)

        sides = None if padded is None or padding is None else (padded, padding)
        return apart_from_padding(kernel, query, key, value, sides)

    # The call's mask and documents are operands of the precision's reverse law, as a fused call's are in
    # `attention._attention_kernel`: a rule staged past the trace that made them (a gradient taken outside a
    # jit) closes over none of them.
    def attend(query, key, value, bias, sinks, mask, segment_ids, documents):
        held = descriptor if isinstance(descriptor, jax.Array) else None
        # Document 0 of the call's own documents, apart from the ids its kernel reads.
        padded, padding = document_padding(documents) or (None, None)
        if descriptor is None and mask is not None:
            held = four_dimensional(mask)
        separate = isinstance(segment_ids, CrossDocuments)
        ids = segment_ids.key if separate else None
        return on_attention_shards(local, query, key, value,
                          bias=(None if bias is None else four_dimensional(bias), SCORES),
                          mask=(held, SCORES),
                          sinks=(sinks, ("activation_heads",) if sinks is None or sinks.ndim == 1
                                 else ("activation_batch", "activation_length", "activation_heads")),
                          segment_ids=(segment_ids.query if separate else segment_ids,
                                       ("activation_batch", None)),
                          key_ids=(ids, None if ids is None else visibility_axes("key_ids", ids)),
                          padded=(padded, ("activation_batch", None)),
                          padding=(padding, ("activation_batch", None)))

    operands = (query, key, value, bias, sinks, mask, segment_ids, documents)
    if descriptor is None:
        # Mosaic multiplies 16-bit operands at the default precision only; Splash holds its precision inside
        # its own `linear_tangent` rules (row 2654), while the reverse-only Flash fallback wraps here.
        if jnp.finfo(query.dtype).bits == 16 and not interpret:
            return at_precision('default', parameters=(3, 4))(attend)(*operands)
        configured = jax.config.jax_default_matmul_precision
        if configured is not None and not asks_default_precision(configured):
            return at_precision(configured, parameters=(3, 4))(attend)(*operands)
    return attend(*operands)


def document_padding(documents) -> tuple[jax.Array, jax.Array] | None:
    """Document 0's queries `[B, Q]` and keys `[B, K]` of a call's own `documents` (padding), None without
    any (`apart_from_padding`)."""
    if documents is None:
        return None
    queries, keys = document_ids(documents)
    return queries == 0, keys == 0


def apart_from_padding(attend: Callable[..., jax.Array], query, key, value,
                       padding: tuple[jax.Array, jax.Array] | None) -> jax.Array:
    """`attend(query, key, value)` (`[B, S, H, D]`) with document 0 reading nothing and lending nothing
    (rows 21531, 21580; `padding`, its queries and keys, `document_padding`): its payloads are zeros to
    `attend`, so whatever they hold (a NaN among them) reaches no other token through a weight of zero
    (Splash's masked weights times its values, a padding row's backward, a tangent's), and its queries read
    zeros, as `document_mask`'s do. Each TPU kernel's dispatch (`tpu_attention`) and their portable meaning
    (`attention._attention_kernel`'s reference) take it alike."""
    if padding is None:
        return attend(query, key, value)
    queries, keys = (side[..., None, None] for side in padding)
    key, value = (jnp.where(keys, jnp.zeros((), x.dtype), x) for x in (key, value))
    out = attend(jnp.where(queries, jnp.zeros((), query.dtype), query), key, value)
    return jnp.where(queries, jnp.zeros((), out.dtype), out)


def splash_attention(query, key, value, descriptor, *, softcap, sinks, segment_ids,
                     interpret: bool):
    """Run the splash kernel over [B, S, H, D] arrays under `descriptor`.

    The kernel takes one [H, S, D] example at a time, so the batch rides a
    vmap. It applies no scale, so 1/sqrt(d) goes onto the query in the query's
    dtype, where flax's reference puts it, which makes the two agree exactly in
    fp32. Grouped key heads stay grouped (splash reads q_heads % kv_heads).
    `softcap` is applied to the scaled logits before the mask and `sinks` `[H]`
    seed each head's running maximum and denominator, with their gradient, as
    in `reference_attention`. The kernel
    lets equal segment ids attend, so padding (id 0) reads other padding; its
    caller (`tpu_attention`) zeroes padding's payloads and its queries' reads,
    so padding reads nothing and lends nothing, as `document_mask`'s.
    The kernel is JAX's, vendored with its backward's delta formed from the
    weights (`dew.nn.kernels.splash`).
    """
    from dew.nn.kernels import splash

    rows, keys = query.shape[-3], key.shape[-3]
    blocks = splash.block_sizes(rows, keys, width=query.shape[-1], itemsize=query.dtype.itemsize,
                               softcap=softcap is not None)
    # A completely empty mask has no tile to schedule in either direction. Stop at the first live block:
    # each query reads nothing, its output the values' width of zeros, as an empty call's (`attention`).
    dynamic = isinstance(descriptor, jax.Array)
    if not dynamic and not any(
        head[i:i + blocks.block_q, j:j + blocks.block_kv].any()
        for head in dict.fromkeys(descriptor.masks)
        for i in range(0, rows, blocks.block_q) for j in range(0, keys, blocks.block_kv)
    ):
        return varying_like(jnp.zeros_like(query, shape=(*query.shape[:-1], value.shape[-1])), query, key,
                            value)
    make = functools.partial(splash.make_splash_mha, block_sizes=blocks, attn_logits_soft_cap=softcap,
                             interpret=interpret)
    scale = jnp.asarray(1.0 / math.sqrt(query.shape[-1]), query.dtype)
    segments = None if segment_ids is None else splash.SegmentIds(*document_ids(segment_ids))
    per_row = dynamic and descriptor.shape[0] != 1
    kernel = (jax.vmap(make)(descriptor) if per_row else make(descriptor[0] if dynamic else descriptor))

    def example(run, q, k, v, ids):
        return run(q, k, v, segment_ids=ids, sinks=sinks)

    attend = jax.vmap(example, in_axes=(0 if per_row else None, 0, 0, 0, 0))
    attended = attend(kernel, jnp.moveaxis(query, -2, -3) * scale,
                      jnp.moveaxis(key, -2, -3), jnp.moveaxis(value, -2, -3), segments)
    return jnp.moveaxis(attended, -3, -2)


def compact_mask(mask):
    """Keep shared NumPy axes singleton before transferring or snapshotting a broadcast mask."""
    if not isinstance(mask, np.ndarray) or not mask.ndim or 0 not in mask.strides:
        return mask
    return mask[tuple(slice(1) if stride == 0 else slice(None) for stride in mask.strides)]


def tpu_visibility(mask, key_valid, key_runs, *, filled, abstract=False):
    """Factor a broadcast mask into span operands or an output gate before choosing the kernel."""
    if mask is None:
        return None, key_valid, key_runs, None
    batch, heads, queries, keys = (1, 1, 1, 1, *np.shape(mask))[-4:]
    if keys == 1 and not filled:
        gate = None if abstract else jnp.swapaxes(four_dimensional(jnp.asarray(mask, bool)), 1, 2)
        return None, key_valid, key_runs, gate
    if queries != 1:
        return mask, key_valid, key_runs, None
    if isinstance(key_runs, KeyBits) and key_runs.bounded:
        # These columns were not part of the original clipping.
        key_runs = dataclasses.replace(key_runs, bounded=False)
    # The mask's columns and the key validity, each `[B, H, K]` (`_headed`), meet; a head axis they share
    # whole collapses to the `[B, K]` every head reads.
    also = () if key_valid is None else _headed(np.shape(key_valid))
    shape = np.broadcast_shapes((batch, heads, keys), also)
    if abstract:
        valid = jax.ShapeDtypeStruct(shape if shape[1] != 1 else (shape[0], shape[2]), bool)
    else:
        valid = four_dimensional(jnp.asarray(mask, bool))[:, :, 0]
        if key_valid is not None:
            valid = jnp.logical_and(valid, jnp.reshape(key_valid, also))
        valid = valid[:, 0] if valid.shape[1] == 1 else valid
    return None, valid, key_runs, None


def _headed(shape: tuple[int, ...]) -> tuple[int, ...]:
    """A key validity's shape as `[B, H, K]`: a shared `[K]` every row's and head's, a row's `[B, K]` every
    head's, each query head's own `[B, H, K]` as it is."""
    if len(shape) == 1:
        return (1, 1, *shape)
    return (shape[0], 1, shape[1]) if len(shape) == 2 else shape


def _query_gate(mask) -> bool:
    return mask is not None and np.shape(mask)[-1:] == (1,)


def splash_grid(heads: int, causal: bool, sliding_window: int | None, mask, segment_ids, *,
                key_valid=None, key_value_seq_lengths=None, key_value_seq_starts=None, **visibility):
    """Batch and head extents of a materialized device mask, or None for a structural descriptor.

    Key validity and bounds are independent of each query. Only the remaining coordinates can
    require a dense grid. Cross-document alignment depends on ranks *before* narrowing the keys.
    """
    mask = None if _query_gate(mask) else compact_mask(mask)
    *batch, count, _, _ = (1, 1, 1, *(() if mask is None else np.shape(mask)))
    aligned = isinstance(segment_ids, CrossDocuments) and (causal or sliding_window is not None)
    dynamic = any(isinstance(x, jax.Array | jax.ShapeDtypeStruct)
                  for x in jax.tree.leaves((mask, visibility)))
    if (not aligned and not dynamic and all(n == 1 for n in batch) and count in (1, heads)
            and visibility_rows(**visibility) == 1
            and visibility.get("block_groups") is None and visibility.get("image_groups") is None):
        return None
    rows = visibility_rows(segment_ids=segment_ids, key_valid=key_valid,
                           key_value_seq_lengths=key_value_seq_lengths,
                           key_value_seq_starts=key_value_seq_starts, **visibility)
    # The mask's rows and heads broadcast against the visibility's as the mask the call runs is
    # (`visibility_mask`, `[B or 1, H or 1, Q, K]`): a per-head key validity's heads among them.
    heads_of = (jnp.shape(key_valid)[1],) if key_valid is not None and jnp.ndim(key_valid) == 3 else ()
    (count,) = np.broadcast_shapes((count,), heads_of)
    (rows,) = np.broadcast_shapes((rows,), (math.prod(batch),))
    return rows, count


def splash_inputs(batch, q_len, kv_len, heads, causal, sliding_window, mask, segment_ids, *,
                  key_valid, key_value_seq_lengths, key_value_seq_starts, **visibility):
    """Lower a structural mask and paired row IDs, or supply a per-query mask containing both."""
    # Gates on whole queries are already applied by visible_rows and its transpose.
    if _query_gate(mask):
        mask = None
    bounds = {"key_valid": key_valid, "key_value_seq_lengths": key_value_seq_lengths,
              "key_value_seq_starts": key_value_seq_starts}
    if splash_grid(heads, causal, sliding_window, mask, segment_ids, **bounds, **visibility) is not None:
        return visibility_mask(q_len, kv_len, causal, sliding_window, mask, segment_ids,
                               **bounds, **visibility), None
    if any(x is not None for x in bounds.values()):
        # The same bounds as the spans reader, evaluated once per key instead of once per pair.
        columns = visibility_mask(1, kv_len, causal=False, sliding_window=None, **bounds)[:, :, 0]
        if columns.shape[1] == 1:
            columns = columns[:, 0]
        ids = (None, None) if segment_ids is None else document_ids(segment_ids)
        columns = jnp.broadcast_to(columns, (batch, *columns.shape[1:]))
        queries, keys = valid_ids(*ids, columns, batch, q_len)
        segment_ids = CrossDocuments(jnp.broadcast_to(queries, (batch, q_len)), keys)
    descriptor = splash_mask_descriptor(q_len, kv_len, heads, causal, sliding_window, mask, **visibility)
    return descriptor, segment_ids


def splash_mask_descriptor(q_len: int, kv_len: int, heads: int, causal: bool,
                           sliding_window: int | None, mask, **visibility):
    """A shared host descriptor whose tile geometry is independent of the row IDs."""
    from jax.experimental.pallas.ops.tpu import splash_attention as splash

    visibility = {name: bounds for name, bounds in visibility.items() if bounds is not None}
    mask = compact_mask(mask)
    shape = (q_len, kv_len)
    if visibility:
        shared = _host_mask()(shape, causal, sliding_window, **visibility)
    elif sliding_window is not None:
        shared = splash.LocalMask(shape, window_sides(causal, sliding_window), 0)
    elif causal:
        shared = splash.CausalMask(shape)
    else:
        shared = splash.FullMask(shape)
    if mask is None:
        return splash.MultiHeadMask([shared] * heads)
    *_, count, rows, cols = (1, 1, 1, *np.shape(mask))
    explicit = np.asarray(mask).reshape(count, rows, cols)
    layers = [shared & _host_mask()(shape, mask=layer) for layer in explicit]
    return splash.MultiHeadMask(layers * (heads // count))


@functools.cache
def _host_mask():
    """An immutable Splash cache key that reads only the requested query and key tile."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    class _HostMask(splash_attention_mask.Mask):
        def __init__(self, shape, causal=False, window=None, *, mask=None, key_runs=None, places=None,
                     query_slots=None):
            self._shape, self.causal, self.window = shape, causal, window
            params = []

            def snapshot(value, dtype=None):
                if value is None:
                    params.append(None)
                    return None
                operand = np.asarray(value)
                unique = np.asarray(compact_mask(operand), dtype)
                raw = unique.tobytes()
                params.append((operand.shape, unique.dtype, unique.shape, raw))
                return np.broadcast_to(np.frombuffer(raw, unique.dtype).reshape(unique.shape), operand.shape)

            self.mask = snapshot(mask, bool)
            self.slots = snapshot(query_slots, np.int32)
            q, k = places if isinstance(places, tuple) else (places, places)
            self.queries, self.keys = snapshot(q), snapshot(k)
            bits = isinstance(key_runs, KeyBits)
            self.words = snapshot(key_runs.words if bits else None)
            self.runs = snapshot(None if bits else key_runs, np.int32)
            self._key = (shape, causal, window, tuple(params))

        @property
        def shape(self) -> tuple[int, int]:
            return self._shape

        def __getitem__(self, slices) -> np.ndarray:
            rows, cols = self.shape
            i, j = slices
            if self.mask is not None:
                return np.broadcast_to(self.mask, self.shape)[slices]
            q = np.arange(*i.indices(rows))[:, None]
            k = np.arange(*j.indices(cols))[None, :]
            slot = q if self.slots is None else np.broadcast_to(self.slots, (1, rows))[0, q]
            keep = (slot >= 0) & (k <= slot if self.causal else k < cols)
            if self.window is not None:
                query, key = slot, k
                if self.queries is not None and self.keys is not None:
                    query = np.broadcast_to(self.queries, (1, rows))[0, q]
                    key = np.broadcast_to(self.keys, (1, cols))[0, k]
                    if self.causal:
                        keep &= key <= query
                keep &= windowed(query, key, self.window, causal=self.causal)
            if self.words is not None:
                keep &= (self.words[0, k // 32, q] >> (k % 32) & 1) != 0
            if self.runs is not None:
                runs = np.broadcast_to(self.runs, (1, rows, *self.runs.shape[-2:]))[0, i]
                keep &= np.any((k[..., None] >= runs[:, None, :, 0])
                               & (k[..., None] < runs[:, None, :, 1]), axis=-1)
            return keep

        def __eq__(self, other) -> bool:
            return isinstance(other, _HostMask) and self._key == other._key

        def __hash__(self):
            return hash(self._key)

    return _HostMask


def pallas_flash_attention(query, key, value, bias, mask, causal, sliding_window, segment_ids, sinks=None, *,
                           interpret: bool):
    """Run the pallas TPU flash kernel, with every mask but the documents as
    an additive bias.

    A window and an explicit mask become one [B, H, Q, K] array of zeros and a
    hidden logit; causality is a flag and packed documents its `segment_ids`,
    with splash's padding rule (`tpu_attention` gives padding nothing). That
    rectangle is what splash avoids, so only the
    calls `tpu_attention` names come here. 1/sqrt(d) goes onto the query and
    `sm_scale` stays 1, because the kernel adds `ab` before it multiplies by
    `sm_scale` (flash_attention.py:402-409), which would scale T5's bias too.

    The kernel walks whole blocks of queries and keys (`_flash_blocks`), so the call's
    are padded to them, a padded key hidden too. A hidden logit is half the room the
    kernel's own mask value (`DEFAULT_MASK_VALUE`, which it adds to each logit it masks
    by causality or the documents) leaves below float32's least. A key the mask hides, or
    its bias does (-inf, an additive mask), takes the dtype's least in place of its bias,
    and a logit the kernel masks holds its term no lower than the hidden logit, a key it
    sees keeping its bias: a logit hidden by both stays finite, where the least plus the
    mask value overflowed to -inf, and a row whose first key block was hidden whole (a
    padded query of a packed call, a document whose first keys are invalid, keys padded
    on the left by an additive mask) took exp(-inf + inf) as its weights, NaN through
    every key's gradient. `sinks`, a logit of no
    value a head (`[H]`) or a query and head (`[B, Q, H]`), are one more key of zero
    values past the call's, its logit the sink (the kernel differentiates `ab`, so
    its gradient is the column's); that key sits past every query, so causality and
    the documents join the mask there. A query that sees no key reads zeros, as
    every other path's does.
    """
    from jax.experimental.pallas.ops.tpu.flash_attention import (
        DEFAULT_MASK_VALUE,
        SegmentIds,
        flash_attention,
    )

    heads = query.shape[-2]
    key = repeat_kv_heads(key, heads)
    value = repeat_kv_heads(value, heads)
    # pallas wants [B, H, S, D]
    q = jnp.moveaxis(query, -2, -3) * jnp.asarray(1.0 / math.sqrt(query.shape[-1]), query.dtype)
    k = jnp.moveaxis(key, -2, -3)
    v = jnp.moveaxis(value, -2, -3)
    batch, _, queries, _ = q.shape
    keys = k.shape[2]
    rectangle = (batch, heads, queries, keys)
    combined = None if bias is None else jnp.broadcast_to(bias.astype(q.dtype), rectangle)
    # The kernel takes causality as its flag, so only a window becomes a band; past the call's keys, a sink's
    # key takes causality and the documents into the mask too.
    folded = sinks is not None
    band = (None if sliding_window is None and not (folded and causal) else structural_mask(
        jnp.arange(queries), keys, causal, sliding_window))
    if band is not None:
        mask = band if mask is None else jnp.logical_and(mask, band)
    if folded and segment_ids is not None:
        query_ids, key_ids = document_ids(segment_ids)
        own = (query_ids[:, None, :, None] == key_ids[:, None, None, :]) & (query_ids[:, None, :, None] != 0)
        mask = own if mask is None else jnp.logical_and(mask, own)
    hidden = jnp.asarray((float(jnp.finfo(jnp.float32).min) - DEFAULT_MASK_VALUE) / 2, q.dtype)
    least = jnp.finfo(q.dtype).min
    if combined is not None:
        # A key the call's own bias hides (-inf, an additive mask) is one the mask hides.
        shown = combined != -jnp.inf
        mask = shown if mask is None else jnp.logical_and(mask, shown)
    if mask is not None:
        # A key the mask hides takes the dtype's least in place of the bias, never added to it.
        combined = jnp.where(jnp.broadcast_to(mask, rectangle),
                             jnp.zeros((), q.dtype) if combined is None else combined, least)
    masked = None if folded else _kernel_masked(segment_ids, causal, queries, keys)
    if combined is not None and masked is not None:
        # Where the kernel masks a logit itself, adding its mask value, the logit's own term held no lower
        # than the hidden logit stays finite; a key it sees keeps its bias as it is.
        combined = jnp.where(masked, jnp.maximum(combined, hidden), combined)
    if folded:
        sink = (jnp.broadcast_to(sinks.astype(q.dtype)[None, :, None], (batch, heads, queries))
                if sinks.ndim == 1 else jnp.moveaxis(sinks.astype(q.dtype), 2, 1))
        combined = jnp.concatenate([jnp.zeros(rectangle, q.dtype) if combined is None else combined,
                                    sink[..., None]], axis=-1)
    by_queries, by_keys = _flash_blocks()
    padded_q = -(-queries // by_queries) * by_queries
    padded_k = -(-(keys + folded) // by_keys) * by_keys
    if padded_k > keys + folded or padded_q > queries:
        combined = jnp.pad(jnp.zeros(rectangle, q.dtype) if combined is None else combined,
                           ((0, 0), (0, 0), (0, padded_q - queries), (0, padded_k - keys - folded)),
                           constant_values=hidden)
    q = jnp.pad(q, ((0, 0), (0, 0), (0, padded_q - queries), (0, 0)))
    k, v = (jnp.pad(each, ((0, 0), (0, 0), (0, padded_k - keys), (0, 0))) for each in (k, v))
    segments = None
    if segment_ids is not None and not folded:
        query_ids, key_ids = document_ids(segment_ids)
        # A padded key is no query's document (-1); a padded query's row is cut.
        segments = SegmentIds(jnp.pad(query_ids, ((0, 0), (0, padded_q - queries))),
                              jnp.pad(key_ids, ((0, 0), (0, padded_k - keys)), constant_values=-1))
    run = functools.partial(flash_attention, causal=causal and not folded)
    flashed = (_interpreted_flash(run, q, k, v, combined, segments) if interpret
               else run(q, k, v, combined, segments))
    out = jnp.moveaxis(flashed[:, :, :queries], -3, -2)
    if mask is None:
        return out
    # A query sees a key both the mask and the kernel's own leave it: [B, H, Q].
    seen = jnp.any(jnp.broadcast_to(mask if masked is None else mask & ~masked, rectangle), axis=-1)
    return jnp.where(jnp.moveaxis(seen, 1, 2)[..., None], out, jnp.zeros((), out.dtype))


def _interpreted() -> jax_config.UserContext:
    """Pallas's interpreter for the TPU kernels traced inside: upstream's `flash_attention` takes no
    `interpret` of its own, so it is the TPU interpret mode its `pallas_call`s read."""
    return jax_config.UserContext(jax_config.pallas_tpu_interpret_mode_context_manager, new_value=True)


def _interpreted_flash(run: Callable, q, k, v, ab, segments):
    """`run(q, k, v, ab, segments)`, upstream's flash kernel (its causality bound), interpreted off a TPU
    forward and backward (`_interpreted`): its backward's `pallas_call`s are formed where its pullback is
    traced, past any scope around its forward, so a reverse law of its own (its forward's pullback over the
    differentiable operands the residual) runs each part within one. Every array is an operand, the
    documents' ids too (no cotangent of theirs), so a forward staged past the trace that made them (a
    gradient taken outside a jit) closes over none of that trace's values."""
    from jax.experimental.pallas.ops.tpu.flash_attention import SegmentIds

    biased = ab is not None
    ids = () if segments is None else (segments.q, segments.kv)
    # The ids' structural zero cotangents, static: no rule holds a value of the trace that made the ids.
    unmoved = (None,) * len(ids)

    def call(q, k, v, *rest):
        return run(q, k, v, rest[0] if biased else None,
                   SegmentIds(*rest[biased:]) if rest[biased:] else None)

    def primal(*operands):
        with _interpreted():
            return call(*operands)

    def forward(*operands):
        differentiable, held = operands[:3 + biased], operands[3 + biased:]
        with _interpreted():
            return jax.vjp(lambda *moving: call(*moving, *held), *differentiable)

    def backward(pull, cotangent):
        with _interpreted():
            return (*pull(cotangent), *unmoved)

    flashed = bind(Statement("test_the_tpu_flash_fallback_holds_its_reverse_orders",
                             law=Reverse(forward, backward)), Realization(primal, kind=KernelGlue()))
    return flashed(q, k, v, *((ab,) if biased else ()), *ids)


def _kernel_masked(segment_ids, causal: bool, queries: int, keys: int) -> jax.Array | None:
    """Where the flash kernel masks a call's logit itself, `[B or 1, 1, Q, K]`: a key past its query where
    `causal`, and one of another document (`segment_ids`); None where it masks none."""
    masked = None
    if causal:
        masked = (jnp.arange(keys)[None, :] > jnp.arange(queries)[:, None])[None, None]
    if segment_ids is not None:
        query_ids, key_ids = document_ids(segment_ids)
        apart = query_ids[:, None, :, None] != key_ids[:, None, None, :]
        masked = apart if masked is None else masked | apart
    return masked


def _flash_blocks() -> tuple[int, int]:
    """The multiples of queries and of keys the flash kernel's default blocks (`BlockSizes.get_default`, which
    `pallas_flash_attention` runs) walk whole, forward and backward."""
    from jax.experimental.pallas.ops.tpu.flash_attention import BlockSizes

    sizes = BlockSizes.get_default(0, 0, 0, 0, 0)
    queries = (sizes.block_q, sizes.block_q_major_dkv, sizes.block_q_dkv, sizes.block_q_dq)
    keys = (sizes.block_k_major, sizes.block_k, sizes.block_k_major_dkv, sizes.block_k_dkv,
            sizes.block_k_major_dq, sizes.block_k_dq)
    # A block the defaults leave unset (none of them do: `BlockSizes.has_backward_blocks`) walks nothing.
    by_queries, by_keys = (math.lcm(*(each for each in blocks if each is not None))
                           for blocks in (queries, keys))
    return by_queries, by_keys
