"""StableHLO `rime.*` composite emitters with exact portable JAX decompositions.

Each function emits a `stablehlo.composite` op (`version=1`) via `jax.lax.composite`
whose name, operand order, result order, and attribute types match `librime_xla.a`
(`rime-xla/src/stage4_{rows,families,gemm,attention,recurrence}.rs`) and
`RimeCompositeRewriter` (`rime_composite_rewriter.cc`).

On GPU builds carrying `@rime_xla`, XLA rewrites each admitted `rime.*` composite into
a native `CustomKernelThunk` (with TMA, PDL, and cluster launches). On CPU, TPU, or
declined shapes, XLA inlines the exact portable decomposition body.
"""

from __future__ import annotations

from .attention import (
    GATES,
    Bias,
    Carried,
    DecodeCache,
    Dropping,
    Gate,
    Prologue,
    Rotary,
    Spans,
    attention_decode_direct,
    attention_decode_merge,
    attention_decode_split_kv,
    attention_surface,
    attention_surface_backward,
    attention_surface_delta,
    initial_gradients,
)
from .chunked import (
    recurrence_chunk_bwd_dq_dh,
    recurrence_chunk_bwd_wy_key,
    recurrence_chunk_h,
    recurrence_chunk_o,
    recurrence_chunk_wu,
    recurrence_chunk_wu_bwd,
)
from .common import (
    COMPOSITE_VERSION,
    DEFAULT_NORM_BWD_GROUPS,
    DEFAULT_SCAN_THREADS,
    SCAN_TILE_ELEMS,
    CompositeOut,
    declined,
    declined_here,
    planned,
    rime_composites_supported,
)
from .gemm import (
    gemm,
    grouped_gmm,
    grouped_tgmm,
    linear_ce,
    linear_ce_merge,
    packing,
    splitk_gemv,
    syrk,
    tgmm_parts,
)
from .recurrence import (
    depthwise_conv1d_bwd,
    depthwise_conv1d_fwd,
    recurrence,
    recurrence_step,
    recurrence_step_staged,
)
from .rows import (
    block_quantize,
    chunked_prefix_scan,
    gather_row,
    mhc_collapsed_norm,
    mhc_stream_mix,
    mixed_sources,
    reduction,
    router,
    row_chain,
    row_norm_bwd,
    row_norm_fwd,
    sinkhorn,
    swiglu,
    top_k_mask,
)
from .walks import diagonal_scan, diagonal_scan_bwd

__all__ = [
    "COMPOSITE_VERSION",
    "DEFAULT_NORM_BWD_GROUPS",
    "DEFAULT_SCAN_THREADS",
    "GATES",
    "SCAN_TILE_ELEMS",
    "Bias",
    "Carried",
    "CompositeOut",
    "DecodeCache",
    "Dropping",
    "Gate",
    "Prologue",
    "Rotary",
    "Spans",
    "attention_decode_direct",
    "attention_decode_merge",
    "attention_decode_split_kv",
    "attention_surface",
    "attention_surface_backward",
    "attention_surface_delta",
    "block_quantize",
    "chunked_prefix_scan",
    "declined",
    "declined_here",
    "depthwise_conv1d_bwd",
    "depthwise_conv1d_fwd",
    "diagonal_scan",
    "diagonal_scan_bwd",
    "gather_row",
    "gemm",
    "grouped_gmm",
    "grouped_tgmm",
    "initial_gradients",
    "linear_ce",
    "linear_ce_merge",
    "mhc_collapsed_norm",
    "mhc_stream_mix",
    "mixed_sources",
    "packing",
    "planned",
    "recurrence",
    "recurrence_chunk_bwd_dq_dh",
    "recurrence_chunk_bwd_wy_key",
    "recurrence_chunk_h",
    "recurrence_chunk_o",
    "recurrence_chunk_wu",
    "recurrence_chunk_wu_bwd",
    "recurrence_step",
    "recurrence_step_staged",
    "reduction",
    "rime_composites_supported",
    "router",
    "row_chain",
    "row_norm_bwd",
    "row_norm_fwd",
    "sinkhorn",
    "splitk_gemv",
    "swiglu",
    "syrk",
    "tgmm_parts",
    "top_k_mask",
]
