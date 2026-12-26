"""Attention's TPU routes: the pallas splash kernel (`splash_attention`) and its mask descriptor, and the
older pallas flash kernel behind it for the masks splash cannot carry (`tpu_attention`).
"""

import functools
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.core import Tracer

from .attention_kernels import SPLASH_LANES
from .attention_masks import KeyBits, key_spans, repeat_kv_heads, structural_mask, visibility_rows
from .attention_parallel import four_dimensional, on_attention_shards
from .documents import document_ids
from .precision import at_precision
from .precision_values import asks_default_precision
from .sharding import SCORES
from .visibility import window_sides

if TYPE_CHECKING:
    from .attention_masks import KeySpans


def tpu_attention(query, key, value, bias, mask, causal, sliding_window, *,
                  softcap, sinks, segment_ids, interpret: bool, descriptor):
    """Attend on pallas: splash where its descriptor covers the call, flash
    everywhere else.

    Splash is block-sparse: its mask is a descriptor built with the executable,
    passed as `descriptor` by the caller together with its derivative rule,
    so a causal or windowed sequence costs its live blocks, and packed segment
    ids are a kernel argument. It has no bias argument and needs an explicit
    mask readable on the host. Flash takes both as one additive [B, H, Q, K]
    array over the whole rectangle, so it serves exactly:

    - an additive `bias` (T5's relative position table, a separable bias written
      out);
    - a traced `mask` (a cache decode mask, sequence parallelism's striped
      mask, a call's own visibility: its groups, key validity and places) or one that varies by batch row;
    - a query's own sinks, one more key of no value (`pallas_flash_attention`);
    - a length that is not a multiple of `SPLASH_LANES`.

    Flash has no softcap, so such a call raises. `interpret` runs
    splash under pallas's interpreter, which is how the parity tests run its
    arithmetic off a TPU; it is far slower than XLA, so only an explicit 'tpu'
    uses it. The flash kernel has no interpreter and runs only on a TPU.

    A Mosaic kernel cannot be partitioned automatically, so on a mesh both run
    per shard (`on_attention_shards`), on its rows and heads. Splash's descriptor then
    covers one shard's heads, so a mask that differs by head where the mesh
    splits the heads is flash's.
    """
    if descriptor is None and softcap is not None:
        raise ValueError(
            "attention implementation 'tpu' takes a softcap only on the splash kernel, and this call has a "
            "bias, a query's own sinks, a mask splash cannot describe or a length that is not a multiple of "
            f"{SPLASH_LANES}. Use dew.kernels.use(attention='xla').")

    def local(query, key, value, bias=None, mask=None, sinks=None, segment_ids=None):
        if descriptor is None:
            return pallas_flash_attention(query, key, value, bias, mask, causal,
                                          sliding_window, segment_ids, sinks)
        return splash_attention(query, key, value, descriptor, softcap=softcap, sinks=sinks,
                                segment_ids=segment_ids, interpret=interpret)

    def attend(query, key, value, bias, sinks):
        # Splash holds the mask in its descriptor; flash takes it as an array.
        held = None if descriptor is not None or mask is None else four_dimensional(mask)
        return on_attention_shards(local, query, key, value,
                          bias=(None if bias is None else four_dimensional(bias), SCORES),
                          mask=(held, SCORES),
                          sinks=(sinks, ("activation_heads",) if sinks is None or sinks.ndim == 1
                                 else ("activation_batch", "activation_length", "activation_heads")),
                          segment_ids=(segment_ids, ("activation_batch", None)))

    if descriptor is None:
        # Mosaic multiplies 16-bit operands at the default precision only; Splash holds its precision inside
        # its own `linear_tangent` rules (row 2654), while the reverse-only Flash fallback wraps here.
        if jnp.finfo(query.dtype).bits == 16 and not interpret:
            return at_precision('default', parameters=(3, 4))(attend)(query, key, value, bias, sinks)
        configured = jax.config.jax_default_matmul_precision
        if configured is not None and not asks_default_precision(configured):
            return at_precision(configured, parameters=(3, 4))(attend)(query, key, value, bias, sinks)
    return attend(query, key, value, bias, sinks)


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
    lets equal segment ids attend, so padding (id 0) reads other padding where
    `document_mask` reads nothing; no document's query reads padding either way.
    The kernel is JAX's, vendored with its backward's delta formed from the
    weights (`dew.nn.kernels.splash`).
    """
    from dew.nn.kernels import splash

    rows, keys = query.shape[-3], key.shape[-3]
    blocks = splash.block_sizes(rows, keys, width=query.shape[-1], itemsize=query.dtype.itemsize,
                               softcap=softcap is not None)
    # A completely empty mask has no tile to schedule in either direction. Stop at the first live block.
    if not any(head[i:i + blocks.block_q, j:j + blocks.block_kv].any()
               for head in dict.fromkeys(descriptor.masks)
               for i in range(0, rows, blocks.block_q) for j in range(0, keys, blocks.block_kv)):
        return jnp.zeros_like(query)
    kernel = splash.make_splash_mha(descriptor, block_sizes=blocks, attn_logits_soft_cap=softcap,
                                     interpret=interpret)
    scale = jnp.asarray(1.0 / math.sqrt(query.shape[-1]), query.dtype)
    segments = None if segment_ids is None else splash.SegmentIds(*document_ids(segment_ids))

    def example(q, k, v, ids):
        return kernel(q, k, v, segment_ids=ids, sinks=sinks)

    attended = jax.vmap(example)(jnp.moveaxis(query, -2, -3) * scale,
                                 jnp.moveaxis(key, -2, -3), jnp.moveaxis(value, -2, -3),
                                 segments)
    return jnp.moveaxis(attended, -3, -2)


def splash_mask_descriptor(q_len: int, kv_len: int, heads: int, causal: bool,
                           sliding_window: int | None, mask, *, documents=False, **visibility):
    """Build splash's mask for one call, or None when splash cannot describe it.

    CausalMask and LocalMask are comparisons the kernel evaluates per block, so
    emptied blocks leave the grid and nothing Q*K-sized is stored. Dew's window
    holds the causal flag's side already (`window_sides`), so it replaces the
    flag. When static single-row visibility gives compact spans (`KeySpans`),
    their per-block `_HostMask` replaces `NumpyMask`. An explicit boolean mask
    is combined blockwise with the descriptor when its values are known at compile time.
    """
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    layout = splash_mask_shape(mask, q_len, kv_len, heads, documents=documents, **visibility)
    if layout is None:
        return None
    shape = (q_len, kv_len)
    valid = visibility.pop("key_valid", None)
    if any(x is not None for x in visibility.values()):
        with jax.ensure_compile_time_eval():
            spans = key_spans(q_len, kv_len, causal, sliding_window, **visibility)
        structural = _span_structural(spans)
    elif sliding_window is not None:
        structural = splash_attention_mask.LocalMask(shape, window_sides(causal, sliding_window), 0)
    elif causal:
        structural = splash_attention_mask.CausalMask(shape)
    else:
        structural = splash_attention_mask.FullMask(shape)
    import numpy as np

    if valid is not None:
        keys = _host_mask()(shape, np.asarray(valid, bool).reshape(1, -1))
        structural = splash_attention_mask.LogicalAnd(structural, keys)
    if mask is None:
        return splash_attention_mask.MultiHeadMask([structural] * heads)
    dense = [_host_mask()(shape, rows) for rows in np.asarray(mask, bool).reshape(layout)]
    if len(dense) == 1:
        dense *= heads
    if isinstance(structural, splash_attention_mask.FullMask):
        return splash_attention_mask.MultiHeadMask(dense)
    return splash_attention_mask.MultiHeadMask(
        [splash_attention_mask.LogicalAnd(structural, head) for head in dense])


@functools.cache
def _host_mask():
    """Read only one block of the caller's static mask, stored as spans or broadcast booleans."""
    import numpy as np
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    class _HostMask(splash_attention_mask.Mask):
        def __init__(self, shape, values, ends=None):
            self._shape = shape
            # Immutable buffers double as cache keys. Neither a singleton axis nor a shared head expands.
            raw = values.tobytes()
            upper = None if ends is None else ends.tobytes()
            self._key = (shape, values.shape, raw, upper)
            self._values = np.frombuffer(raw, values.dtype).reshape(values.shape)
            self._ends = None if upper is None else np.frombuffer(upper, np.int32).reshape(values.shape)

        @property
        def shape(self) -> tuple[int, int]:
            return self._shape

        def __getitem__(self, slices) -> np.ndarray:
            if self._ends is None:
                return np.broadcast_to(self._values, self._shape)[slices]
            q_slice, k_slice = slices
            q_idx = (np.arange(*q_slice.indices(self._shape[0]))
                     if isinstance(q_slice, slice) else np.asarray(q_slice))
            k_idx = (np.arange(*k_slice.indices(self._shape[1]))
                     if isinstance(k_slice, slice) else np.asarray(k_slice))
            lo, hi = self._values[q_idx], self._ends[q_idx]
            q_ndim, k_ndim = q_idx.ndim, k_idx.ndim
            k_axes = tuple(range(q_ndim, q_ndim + k_ndim))
            lo_b = np.expand_dims(lo, axis=k_axes)
            hi_b = np.expand_dims(hi, axis=k_axes)
            if self._values.ndim == 2:
                k = np.expand_dims(k_idx, axis=(*range(q_ndim), -1))
                return np.any((k >= lo_b) & (k < hi_b), axis=-1)
            k = np.expand_dims(k_idx, axis=tuple(range(q_ndim)))
            return (k >= lo_b) & (k < hi_b)

        def __eq__(self, other) -> bool:
            return isinstance(other, _HostMask) and self._key == other._key

        def __hash__(self):
            return hash(self._key)

    return _HostMask


def _span_structural(spans: "KeySpans"):
    """Form a block mask from the single row of static intervals validated by `splash_mask_shape`."""
    import numpy as np
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    start = np.asarray(spans.start, np.int32)
    end = np.asarray(spans.end, np.int32)
    if spans.per_span > 1:
        start = np.repeat(start, spans.per_span, axis=1)
        end = np.repeat(end, spans.per_span, axis=1)
    q_len, kv_len = int(start.shape[1]), int(spans.keys)
    shape = (q_len, kv_len)
    if spans.form == "full":
        return splash_attention_mask.FullMask(shape)
    if spans.form == "causal" and q_len == kv_len:
        return splash_attention_mask.CausalMask(shape)
    return _host_mask()(shape, start[0], end[0])


def splash_mask_shape(mask, q_len: int, kv_len: int, heads: int, *, documents=False, **visibility):
    """A static mask's unexpanded layout, or None if Splash cannot describe this call's visibility."""
    grouped = visibility.get("block_groups") is not None or visibility.get("image_groups") is not None
    if (q_len % SPLASH_LANES or kv_len % SPLASH_LANES
            or isinstance(visibility.get("key_runs"), KeyBits) or (documents and grouped)
            or any(isinstance(x, Tracer | jax.ShapeDtypeStruct) for x in jax.tree.leaves((mask, visibility)))
            or visibility_rows(**visibility) != 1):
        return None
    shape = () if mask is None else jnp.shape(mask)
    *batch, count, rows, cols = (1, 1, 1, *shape)
    if any(size != 1 for size in batch) or count not in (1, heads) or rows not in (1, q_len):
        return None
    return (count, rows, cols) if cols in (1, kv_len) else None


def pallas_flash_attention(query, key, value, bias, mask, causal, sliding_window, segment_ids, sinks=None):
    """Run the pallas TPU flash kernel, with every mask but the documents as
    an additive bias.

    A window and an explicit mask become one [B, H, Q, K] array of zeros and the
    dtype's minimum; causality is a flag and packed documents its `segment_ids`,
    with splash's padding rule. That rectangle is what splash avoids, so only the
    calls `tpu_attention` names come here. 1/sqrt(d) goes onto the query and
    `sm_scale` stays 1, because the kernel adds `ab` before it multiplies by
    `sm_scale` (flash_attention.py:402-409), which would scale T5's bias too.

    The kernel walks whole blocks of queries and keys (`_flash_blocks`), so the call's
    are padded to them, a padded key hidden by the minimum. `sinks`, a logit of no
    value a head (`[H]`) or a query and head (`[B, Q, H]`), are one more key of zero
    values past the call's, its logit the sink (the kernel differentiates `ab`, so
    its gradient is the column's); that key sits past every query, so causality and
    the documents join the mask there. A query that sees no key reads zeros, as
    every other path's does.
    """
    from jax.experimental.pallas.ops.tpu.flash_attention import SegmentIds, flash_attention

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
    hidden = jnp.finfo(q.dtype).min
    if mask is not None:
        seated = jnp.broadcast_to(jnp.where(mask, 0, hidden).astype(q.dtype), rectangle)
        combined = seated if combined is None else combined + seated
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
    out = jnp.moveaxis(flash_attention(q, k, v, ab=combined, segment_ids=segments,
                                       causal=causal and not folded)[:, :, :queries], -3, -2)
    if mask is None:
        return out
    seen = jnp.any(jnp.broadcast_to(mask, rectangle), axis=-1)  # [B, H, Q]
    return jnp.where(jnp.moveaxis(seen, 1, 2)[..., None], out, jnp.zeros((), out.dtype))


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
