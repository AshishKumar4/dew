"""The attention selectors' data (`dew.nn.attention.resolve_implementation`): what a call is to them
(`AttentionCase`), each attention kernel's requirements (its `SUPPORTS`), the target's preference,
and the two selectors, attention's (`ATTENTION`) and a decode step's (`DECODE`), which
`dew.nn.kernels.selection.select` evaluates while a program traces."""

import dataclasses
import functools
import importlib
import importlib.util
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cache, _facts
from dew._devices import deterministic_ops_requested
from dew._rime.rows_dispatch import target_sm

from .kernels import generation
from .kernels.generation import INHERENT, Choice, device_generation, gpu_placed
from .kernels.selection import Kernel, Op, Refusal, Requirement, analysed
from .kernels.targets import capability
from .precision import wide_cpu_arithmetic

if TYPE_CHECKING:
    from dew._rime.composites.attention import GateForm

SIXTEEN_BIT = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


@functools.cache
def _cudnn_takes(dtype: np.dtype) -> bool:
    """Whether jax.nn's cuDNN attention accepts `dtype` (excluding 8-bit FP8)."""
    from jax._src.cudnn import fused_attention_stablehlo as cudnn

    if dtype.itemsize == 1:
        return False
    operand = jax.ShapeDtypeStruct((1, 1, 1, 8), dtype)
    try:
        cudnn.check_layout(operand, operand, operand, None, None, None, None, None, None, None,
                           cudnn.AttentionLayout.BTNH)
    except NotImplementedError:
        return False
    return True


def cudnn_takes(dtype) -> bool:
    return _cudnn_takes(jnp.dtype(dtype))


def cudnn_max_head_dim() -> int:
    """Max bf16/fp16 head width for cuDNN fused attention (256 on sm90+, 128 earlier)."""
    named = capability(device_generation())
    return 256 if named is not None and named >= (9, 0) else 128


CUDNN_ATTENTION_LEAST = (8, 0)
"""The least CUDA compute capability whose GPUs take cuDNN's fused attention, in bf16 and fp16
(`CUDNN_SUPPORTS`; the runtime's cuDNN probe, `dew.runtime_calls._probe`)."""

FLASH_MAX_HEAD_DIM = 256
# FlashAttention backward >192 requires sm80 or sm90+.
FLASH_MAX_BACKWARD_HEAD_DIM = 192
FLASH_PACKED_SEGMENTS = 64
# tokamax Triton miscomputes 16-bit heads <= 8 wide.
TRITON_NARROWEST = 9


@_facts.traced_fact
def flash_architectures() -> tuple[str, ...] | None:
    """CUDA architectures compiled into the installed `dew_flash_attn` wheel, or None."""
    if importlib.util.find_spec('dew_flash_attn') is None:
        return None
    return importlib.import_module('dew_flash_attn').ARCHITECTURES


def flash_target() -> tuple[str, int] | None:
    """Target `(generation, multiprocessors)` a FlashAttention lowering is told: the GPU its call lowers for
    (`generation.lowering_capability`: an assumed one's, or the compile-only device a step compiled ahead is
    placed on, which the wheel cannot ask a device of this process about), None off a GPU or where its
    resources are unknown."""
    if (found := generation.lowering_generation()) is None or generation.lowering_capability() is None:
        return None
    target = generation.gpu_target(found)
    return None if target.multiprocessors is None else (target.generation, target.multiprocessors)


def flash_built_for(device: str, architectures: tuple[str, ...]) -> bool:
    """Whether a CUDA wheel built for `architectures` is binary-compatible with `device`."""
    own = capability(device)
    built = [capability(architecture) for architecture in architectures]
    return own is not None and any(named is not None and named[0] == own[0] and named[1] <= own[1]
                                   for named in built)


SPLASH_BLOCK = 1024
# Splash requires compute blocks and sequence lengths divisible by NUM_LANES (128).
SPLASH_LANES = 128
SPLASH_DTYPES = (jnp.bfloat16, jnp.float32)
SPLASH_MIN_LENGTH = 512
"""Measured crossover for automatic selection on v6e. An explicit Splash call needs only lane alignment."""


def splash_takes(queries: int, keys: int, *, bias: bool, query_sinks: bool) -> bool:
    """Splash takes masks and per-head sinks on lane-aligned tiles."""
    return not (bias or query_sinks or queries % SPLASH_LANES or keys % SPLASH_LANES)


@dataclasses.dataclass(frozen=True)
class AttentionCase:
    """Selector facts for an attention call (`select_attention`, `ATTENTION`, `DECODE`)."""

    queries: int
    keys: int
    heads: int
    kv_heads: int
    head_dim: int
    value_dim: int
    dtype: np.dtype
    key_dtype: np.dtype
    value_dtype: np.dtype
    causal: bool
    window: int | None
    documents: str | None
    aligned: bool
    max_segments: int | None
    lengths: bool
    starts: bool
    blocks: bool
    spans_only: bool
    runs: bool
    """Whether the call reads its keys by runs (`key_runs`: a looped block's later pass's two sources)."""
    mask: bool
    bias: bool
    bias_hook: bool
    dense_bias: bool
    sinks: bool
    softcap: float | None
    arithmetic: bool
    narrows: bool
    dropout: bool
    shards: int
    form: str = "fast"
    rows: int = 1
    launch: tuple[int, int, int] | None = None
    splash_bytes: int = 0
    """Per-device boolean mask storage, zero where Splash consumes structure and key IDs directly."""
    filled: bool = False
    """Whether the call weighs each key it hides at a logit of its own (`mask_fill`), which no decode kernel
    weighs: such a call is no decode step (`decodes`)."""
    in_key: bool = False
    """Whether the call's values are its keys' leading columns (`dew.nn.attention.KeyColumns`)."""
    declined: Callable[[str], str | None] | None = dataclasses.field(default=None, compare=False, repr=False)
    """Why Rime's planner on a target (an `sm_XY` tag) declines the call's own launches, forward and reverse,
    at its operands (`attention.attention_case`'s, `composites.declined`), None where it takes them, traced
    only when a selector asks it; None itself where no launch of the call can be asked of it (a kernel named
    without Rime's, no Rime target)."""

    @property
    def launched(self) -> tuple[int, int, int]:
        return (self.rows, self.heads, self.kv_heads) if self.launch is None else self.launch

    @property
    def packed(self) -> bool:
        return self.documents is not None and cudnn_packs(
            self.documents == 'own', self.max_segments is not None,
            self.mask or self.bias or self.lengths or self.starts)

    quantized: str | None = None
    separable_bias: bool = False
    query_sinks: bool = False
    products: str = "default"
    """The launch's product precision (`attention.products_precision`), resolved from the call and run
    at the same point as the arithmetic requirement. Its planner takes that precision too."""
    gate: "GateForm | None" = None
    """The output gate Rime's launch takes in its epilogue (`attention._rime_gate`), in its values' own dtype,
    which a decode step's plan is asked of (`_decode_refusal`, row 21572)."""

    @property
    def splash_mask(self) -> bool:
        return splash_takes(self.queries, self.keys, bias=self.bias, query_sinks=self.query_sinks)

    @property
    def splash_fits(self) -> bool:
        """A device mask is a lower bound on storage for either dense implementation."""
        return not self.splash_bytes or generation.device_holds(self.splash_bytes)

    @property
    def fp32_products(self) -> bool:
        """Whether the call multiplies fp32 operands at IEEE precision."""
        return self.products == "highest"


_Need = Requirement[AttentionCase]


def _flash_widest() -> int:
    named = capability(device_generation())
    return (FLASH_MAX_BACKWARD_HEAD_DIM if named is not None and named[0] == 8 and named[1] > 0
            else FLASH_MAX_HEAD_DIM)


_ARITHMETIC = _Need('arithmetic', lambda case: not case.arithmetic,
                          "the call asks for arithmetic only the reference path computes "
                          "(`reference_only`)", row=INHERENT)
_WHOLE_PRODUCTS = _Need('quantized', lambda case: case.quantized is None,
                        "a quantized model's rule owns the call's products, which this kernel forms whole "
                        "inside its launch, past the rule (`AttentionCase.quantized`)", row=INHERENT)
_ON_GPU = _Need('backend', lambda case: generation.backend() == 'gpu', "it runs on a GPU", row=INHERENT)
_FAST = _Need('form', lambda case: case.form == "fast", "no accurate form", row=INHERENT)
_FAST_HANDOFF = _Need('form', lambda case: case.form == "fast", "no accurate form", row=INHERENT,
                      kind='handoff')

def _one_dtype(kind: str = 'capability') -> _Need:
    """A kernel takes one dtype on its queries, keys and values, and would round values of another to the
    query's (jax.nn's `_check_shape_and_dtype` refuses them, FlashAttention's wheel raises, Splash and
    tokamax store the query's): a call of wider values takes a route keeping them (`BLOCKWISE`, the
    reference, or Rime's launch where its planner takes them)."""
    return _Need('one_dtype', lambda case: case.key_dtype == case.dtype == case.value_dtype,
                 lambda case: f"the query is {case.dtype}, the keys {case.key_dtype} and the values "
                              f"{case.value_dtype}, where the kernel takes one dtype on all three",
                 row=INHERENT, kind=kind)


ONE_DTYPE = _one_dtype()
"""`_one_dtype` of a kernel a call names or the selector takes alike."""


def _value_width(kind: str = 'capability') -> _Need:
    """A fused kernel's need of values no wider than the query (`attention._fused_attention`, which pads a
    narrower value out to the query's one head width, `one_head_width`): a wider value would have its
    logits scaled by the padded width. A call of wider values takes a route keeping them (Rime's launch
    where its planner takes them, `BLOCKWISE`, the reference)."""
    return _Need('value_width', lambda case: case.value_dim <= case.head_dim,
                 lambda case: f"the values are {case.value_dim} wide, past the query's {case.head_dim}, the "
                              "one head width the kernel scales its logits by",
                 row=INHERENT, kind=kind)


VALUE_WIDTH = _value_width()
"""`_value_width` of a kernel a call names or the selector takes alike."""


def _flash_built() -> bool:
    """Whether the installed FlashAttention wheel holds code for the GPU a call lowers for
    (`generation.lowering_generation`, as `flash_target` tells the wheel; `flash_built_for` its
    `ARCHITECTURES`): a run host's question as a compile-ahead's, so the two decide alike."""
    architectures, found = flash_architectures(), generation.lowering_generation()
    return architectures is not None and found is not None and flash_built_for(found, architectures)


FLASH_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    _ON_GPU,
    _Need('built', lambda case: _flash_built(),
          lambda case: f"FlashAttention's wheel holds no code for {generation.lowering_generation()} (built "
                       f"for {', '.join(flash_architectures() or ('none here',))})", row=INHERENT),
    _Need('document_bound', lambda case: case.documents is None or case.max_segments is not None,
                "the call packs documents with no bound on a row's (`Coordinates.max_segments`), which its "
                "packed sequences need", row=INHERENT),
    _Need('packed_documents', lambda case: case.documents is None or case.max_segments is None
                or case.max_segments <= FLASH_PACKED_SEGMENTS,
                lambda case: f"the call packs up to {case.max_segments} documents a row, past the "
                             f"{FLASH_PACKED_SEGMENTS} its empty sequences cost less than the document mask",
                row='measured: flash packed-document cap (docs/performance.md)', kind='measured'),
    _Need('dtype', lambda case: case.dtype in SIXTEEN_BIT, lambda case: f"the query is {case.dtype}",
                row=INHERENT),
    ONE_DTYPE,
    VALUE_WIDTH,
    _Need('head_dim', lambda case: case.head_dim % 8 == 0 and case.head_dim <= _flash_widest(),
                lambda case: f"the heads are {case.head_dim} wide, past the {_flash_widest()} its "
                             "backward takes here", row=INHERENT),
    _Need('square', lambda case: not (case.causal or case.window is not None)
                or case.queries == case.keys or case.documents == 'cross',
                "a causal or windowed call has another number of keys than of queries, which FlashAttention "
                "aligns to the last key", row=INHERENT),
    _Need('mask', lambda case: not case.mask, "the call has an arbitrary mask", row=INHERENT),
    _Need('spans_only', lambda case: not case.spans_only,
                "the call has block groups, key validity or counted places, which neither its causal flag "
                "nor its packed sequences express", row=INHERENT),
    _Need('key_lengths', lambda case: not case.lengths, "the call ends its rows' keys by lengths",
                row='roadmap: flash attention over key lengths'),
    _Need('key_starts', lambda case: not case.starts, "the call starts its rows' keys by starts",
                row='roadmap: flash attention over key lengths'),
    _Need('bias', lambda case: not case.bias, "the call has a bias (ALiBi's slopes among them)",
                row='roadmap: flash attention ALiBi'),
    _Need('softcap', lambda case: case.softcap is None, "the call has a logit softcap",
                row='roadmap: flash attention softcap'),
    _Need('dropout', lambda case: not case.dropout,
          "the call drops attention weights, which FlashAttention's path here does not take",
          row='roadmap: attention dropout in FlashAttention'),
    # Its backward's D is rowsum(dO·O) of the rounded output, so a row whose sink holds most of its
    # softmax absorbs O's rounding error into dP - D; Rime's D (its delta's) cancels.
    _Need('sinks', lambda case: not case.sinks,
          "the call has attention sinks, whose rows FlashAttention's backward misreads where a sink holds "
          "most of the softmax", row=INHERENT),
    _ARITHMETIC,
    # A step traced for an assumed GPU takes the wheel its target installs (`unlowered` refuses at lowering).
    _Need('not_installed',
          lambda case: flash_architectures() is not None or generation.assumption() is not None,
          "dew_flash_attn is not installed", row=INHERENT),
    _Need('binary_arch',
          lambda case: (flash_architectures() is None or generation.assumption() is not None
                        or _flash_built()),
          lambda case: f"the installed dew_flash_attn holds no code for {generation.lowering_generation()}",
          row='roadmap: flash wheel architectures'),
)
def _cudnn_width(case: AttentionCase) -> int:
    """The one head width cuDNN runs a call at: the wider of its query's and its value's, both padded out to
    it at the query's scale (`dew.nn.attention.one_head_width`)."""
    return max(case.head_dim, case.value_dim)


def cudnn_packs(own: bool, bounded: bool, hidden: bool) -> bool:
    """Whether cuDNN runs packed documents natively (own bounded documents, no mask/bias, sm90+)."""
    named = capability(device_generation())
    return own and bounded and not hidden and named is not None and named >= (9, 0)


CUDNN_SUPPORTS = (
    _WHOLE_PRODUCTS,
    _ON_GPU,
    _Need('capability', lambda case: generation.cuda_at_least(*CUDNN_ATTENTION_LEAST),
                "cuDNN takes bf16 and fp16 from sm80", row=INHERENT),
    _Need('dtype', lambda case: cudnn_takes(case.dtype), lambda case: f"the query is {case.dtype}",
                row=INHERENT),
    ONE_DTYPE,
    # One head width, the wider of the query's and the value's, at the query's scale (`one_head_width`).
    _Need('head_dim', lambda case: _cudnn_width(case) % 8 == 0 and _cudnn_width(case) <= cudnn_max_head_dim(),
                lambda case: f"the heads are {_cudnn_width(case)} wide, past the {cudnn_max_head_dim()} it "
                             "tiles here", row=INHERENT),
    _Need('softcap', lambda case: case.softcap is None, "the call has a logit softcap",
                row=INHERENT),
    _Need('sinks', lambda case: not case.sinks, "the call has attention sinks", row=INHERENT),
    _Need('bidirectional_window', lambda case: case.window is None or case.causal or case.aligned,
                "cuDNN keeps a window behind the query only", row=INHERENT),
    _Need('documents', lambda case: case.documents is None or case.packed,
                "cuDNN takes packed documents as its packed sequences only where they are a call's own, "
                "bounded, beside nothing else hiding keys, on sm90 or later (`cudnn_packs`); "
                "otherwise, another sequence's aligned to their last keys among them "
                "(`cross_document_mask`), only as their mask, a dense bias that costs more than the xla "
                "kernel's mask (`_attention_kernel` builds it where cuDNN is named)",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('mask', lambda case: not case.mask,
                "cuDNN takes an arbitrary mask as a dense bias, which costs more than the xla kernel's "
                "mask; a window's band and a forward-only cache call over several queries, which it is "
                "measured faster at, reach it as that bias (`attention.mask_kernel`'s `as_bias`)",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('spans_only', lambda case: not case.spans_only,
                "cuDNN takes block groups, key validity or counted places only as the mask the call's spans "
                "mean, a dense bias, as it takes an arbitrary mask",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('key_runs', lambda case: not case.runs,
                "cuDNN takes runs of keys (a looped block's later pass's two sources) only as the mask they "
                "mean, a dense bias (`_attention_kernel` builds it where cuDNN is named), as it takes an "
                "arbitrary mask",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('key_starts', lambda case: not case.starts,
                "cuDNN takes key starts only as their mask, a dense bias, where Rime's decode reads "
                "each row's span of the cache alone (`attention_rime.decode`)",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('dropout', lambda case: not case.dropout,
          "the call drops attention weights, which cuDNN's fused path here does not take",
          row='roadmap: attention dropout in cuDNN'),
    _ARITHMETIC,
)
TRITON_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    _ON_GPU,
    _Need('capability', lambda case: generation.cuda_at_least(8, 0), "tokamax's Triton kernel needs sm80",
                row=INHERENT),
    ONE_DTYPE,
    VALUE_WIDTH,
    _Need('dtype', lambda case: case.dtype in SIXTEEN_BIT,
                lambda case: f"the query is {case.dtype}, where it was measured on bf16 and fp16 alone",
                row='measured: tokamax Triton attention (docs/performance.md)', kind='measured'),
    _Need('fp16', lambda case: case.dtype != np.dtype(np.float16),
                "the query is float16, whose dQ tokamax's backward narrows before the scale the route "
                "applies outside it (`triton_attention`), so a finite gradient's store can overflow: Rime's "
                "attention takes the call", row=INHERENT),
    _Need('narrow', lambda case: case.head_dim <= 64,
                lambda case: f"the heads are {case.head_dim} wide, where it measured no faster than "
                             "cuDNN",
                row='measured: tokamax Triton attention (docs/performance.md)', kind='measured'),
    _Need('head_dim', lambda case: case.head_dim >= TRITON_NARROWEST,
                lambda case: f"the heads are {case.head_dim} wide, narrower than the {TRITON_NARROWEST} it "
                             "computes right",
                row=INHERENT),
    *(_Need(code, test, detail, row=INHERENT) for code, test, detail in (
        ('window', lambda case: case.window is None, "the call has a sliding window"),
        ('mask', lambda case: not case.mask, "the call has an arbitrary mask"),
        ('spans_only', lambda case: not case.spans_only,
         "the call has block groups, key validity or counted places"),
        ('bias', lambda case: not case.bias, "the call has a bias"),
        ('sinks', lambda case: not case.sinks, "the call has attention sinks"),
        ('softcap', lambda case: case.softcap is None, "the call has a logit softcap"),
        ('documents', lambda case: case.documents is None, "the call packs documents"),
        ('key_lengths', lambda case: not case.lengths, "the call ends its keys by lengths"),
        ('key_starts', lambda case: not case.starts, "the call starts its keys by starts"),
    )),
    _Need('dropout', lambda case: not case.dropout, "tokamax's Triton kernel takes no probability dropout",
          row=INHERENT),
    _ARITHMETIC,
)
NATIVE_FLOAT16 = _Need('float16', lambda case: (case.dtype != np.dtype(np.float16)
                                                 or generation.gpu_target().float16),
                       "the TPU computes in no float16, so its Mosaic lowers no float16 load the kernel "
                       "issues (`targets.Architecture.float16`)", row=INHERENT)

TPU_BACKEND = _Need('backend', lambda case: generation.backend() == 'tpu', "it runs on a TPU", row=INHERENT,
                    kind='measured')

def _flash_case(case: AttentionCase) -> bool:
    """Cases where the selector prefers TPU Flash for a bias, per-query sinks or dynamic visibility."""
    return case.separable_bias or case.query_sinks or (case.spans_only and not case.splash_mask)


TPU_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    # Elsewhere it runs interpreted, where 'tpu' is named.
    TPU_BACKEND,
    NATIVE_FLOAT16,
    ONE_DTYPE,
    VALUE_WIDTH,
    _Need('bias', lambda case: not case.bias or case.separable_bias,
          "splash takes no bias; flash adds a dense one beside the scores, which XLA's attention adds alike",
          row=INHERENT, kind='measured'),
    _Need('softcap', lambda case: case.softcap is None or case.splash_mask,
          "flash, which takes the call where splash's descriptor cannot, has no softcap", row=INHERENT),
    _Need('splash_fits', lambda case: case.splash_fits,
          lambda case: f"Splash's device mask needs {case.splash_bytes} bytes per device, past "
                       f"{generation.device_memory()} available", row='20438', kind='measured'),
    _Need('flash_fits', lambda case: not _flash_case(case) or _dense_fits(case),
          lambda case: f"flash adds the call's bias and mask as one [B, H, Q, K] array beside its gradient, "
                       f"no larger than XLA's dense step's {_dense_peak(case)} bytes, past the "
                       f"{generation.device_memory()} a device holds", row='5283', kind='measured'),
    *(_Need(code, test, detail, row=INHERENT, kind='measured') for code, test, detail in (
        ('dtype', lambda case: case.dtype in SPLASH_DTYPES, "splash and flash take bf16 and fp32"),
        ('shards', lambda case: case.shards == 1,
         "an automatic sequence axis gathers the keys, and a pallas call would gather the queries back"),
        ('tiles', lambda case: _flash_case(case) or (
            min(case.queries, case.keys) >= SPLASH_MIN_LENGTH and case.splash_mask),
         "splash's blocking does not tile the lengths, or its descriptor cannot describe the mask"),
    )),
    _Need('dropout', lambda case: not case.dropout, "splash and flash take no probability dropout",
          row=INHERENT),
    _ARITHMETIC,
)
VALUE_BLOCK = 64

_FITS = _Need('fits', lambda case: _dense_fits(case),
              lambda case: f"jax.nn's xla attention holds the call's scores whole, {_dense_peak(case)} bytes "
                           f"at once in a training step with its operands, past the "
                           f"{generation.device_memory()} a device holds", row='5283', kind='measured')

XLA_SUPPORTS = (
    _Need('sinks', lambda case: not case.sinks, "jax.nn's attention has no sinks", row=INHERENT,
                kind='handoff'),
    _Need('softcap', lambda case: case.softcap is None, "jax.nn's attention has no softcap",
                row=INHERENT, kind='handoff'),
    _Need('narrows', lambda case: not case.narrows,
                "jax.nn's xla kernel would compute the call below its query's precision",
                row=INHERENT, kind='handoff'),
    _Need('arithmetic', lambda case: not case.arithmetic,
                "the call asks for arithmetic only the reference path computes (`reference_only`)",
                row=INHERENT, kind='handoff'),
    _Need('dropout', lambda case: not case.dropout, "jax.nn's attention takes no probability dropout",
          row=INHERENT, kind='handoff'),
    _one_dtype('handoff'),
    _value_width('handoff'),
    _Need('wide_cpu', lambda case: not (wide_cpu_arithmetic() and generation.backend() == 'cpu'),
          "a CPU under Dew's wide arithmetic (`WIDE_CPU_ARITHMETIC`) sums fp32 products in float64 "
          "(`precision.accumulated`), where jax.nn's attention sums them in fp32: its reference path keeps "
          "them, so a run under it records the products it computed (a process without the setting runs "
          "jax.nn's kernel on a CPU as on any platform, but over a long fp32 sum: 'cpu_long_sums')",
          row=INHERENT, kind='handoff'),
    _Need('cpu_long_sums', lambda case: not (generation.backend() == 'cpu' and case.dtype == np.float32
                                             and case.keys > VALUE_BLOCK),
          lambda case: f"a CPU's fp32 call over {case.keys} keys, more than {VALUE_BLOCK} (`VALUE_BLOCK`): "
                       "jax.nn's attention takes its probability-value product in one fp32 dot, whereas "
                       "the reference path sums keys in blocks (`attention.weighted_values`)",
          row=INHERENT, kind='handoff'),
    _Need('float64', lambda case: case.dtype != np.float64,
          "jax.nn's attention takes its softmax in float32 whatever its operands' dtype "
          "(`_dot_product_attention_core`'s `astype(np.float32)`), which a float64 call does not keep",
          row=INHERENT, kind='handoff'),
    _Need('cpu_float16', lambda case: not (case.dtype == np.float16 and generation.backend() == 'cpu'),
          "XLA's CPU compiler has no float16 dot into float32 (F16_F16_F32), the algorithm jax.nn's "
          "attention names for a float16 query (`_dot_product_attention_core`), past its trace-time fallback",
          row=INHERENT, kind='handoff'),
    _FITS,
)
def _dense_fits(case: AttentionCase) -> bool:
    """Whether XLA dense attention's training step peak fits the device (`generation.device_holds`)."""
    if not case.splash_fits:
        return False
    if generation.device_holds(_dense_bound_of(case.rows, case.queries, case.heads, case.keys, case.kv_heads,
                                               case.head_dim, jnp.dtype(case.dtype).name, case.causal)):
        return True
    peak = _dense_peak(case)
    return peak is None or generation.device_holds(peak)


@functools.cache
def _dense_bound_of(rows: int, queries: int, heads: int, keys: int, kv_heads: int, width: int, dtype: str,
                    causal: bool) -> int:
    """Trace-only byte upper bound on XLA attention's training step via `jax.make_jaxpr`."""
    from jax.core import ShapedArray

    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype)
    program = jax.make_jaxpr(_dense_step(causal))(query, key, key, query).jaxpr
    made = (var for equation in program.eqns for var in equation.outvars)
    values = [var.aval for var in (*program.invars, *made)]
    return sum(math.prod(aval.shape) * aval.dtype.itemsize for aval in values
               if isinstance(aval, ShapedArray))


def _dense_step(causal: bool):
    def step(query, key, value, cotangent):
        def attended(*operands):
            with jax.softmax_custom_jvp(new_val=True):
                return jax.nn.dot_product_attention(*operands, is_causal=causal, implementation='xla')

        return jax.vjp(attended, query, key, value)[1](cotangent)

    return step


def _dense_peak(case: AttentionCase) -> int | None:
    """Peak bytes XLA allocates for a dense attention training step, or None if unsupported."""
    found = generation.assumption()
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.empty:
        placed = None
    elif found is None or found.interpreted:
        placed = jax.sharding.make_single_device_sharding(generation.placed_devices()[0])
    elif generation.backend() == "tpu":
        topology = generation.tpu_topology(found.generation, 1)
        placed = jax.sharding.make_single_device_sharding(generation.compile_only_tpus(topology)[0])
    else:
        multiprocessors = generation.gpu_target().multiprocessors
        placed = jax.sharding.make_single_device_sharding(
            generation.compile_only_gpus(found.generation, 1, multiprocessors=multiprocessors)[0])
    return _dense_peak_of(case.rows, case.queries, case.heads, case.keys, case.kv_heads, case.head_dim,
                          jnp.dtype(case.dtype).name, case.causal, placed, mesh, found)


@functools.cache
def _dense_peak_of(rows: int, queries: int, heads: int, keys: int, kv_heads: int, width: int, dtype: str,
                   causal: bool, placed, mesh, assumed) -> int | None:
    del mesh, assumed
    from dew.nn.kernels import compiling, options
    from dew.telemetry.instrumentation import compiled_memory

    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype, sharding=placed)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype, sharding=placed)
    # XLA's own dense step, as written (Rime's rewriter off, `without_pass`): it would take its attention.
    with compiling.read_offline():
        compiled = compiling.xla_compiled(
            options.jit(_dense_step(causal)).lower(query, key, key, query),
            options.without_pass(None, options.RIME_REWRITER_PASS))
    memory = compiled_memory(compiled)
    return None if memory is None else memory.summed


def _plan_refusal(case: AttentionCase) -> str | None:
    """Why Rime's planner declines `case`'s own launches on the GPU it targets (`AttentionCase.declined`:
    every launch its forward and reverse make, at the operands, hooks, bias, fill, dropout and precision the
    call hands them, each device's at its shard's shapes and target's facts), so that no launch the planner
    declines leaves its decomposition to XLA's inliner; None where it takes them, or where a host targets
    none and runs the launches' meaning (`composites.attention_surface`'s decomposition), which takes any."""
    if (sm := target_sm()) is None:
        return None
    if case.declined is None:
        return "no launch of the call was asked of Rime's planner"
    return case.declined(sm)


RIME_DTYPES = (jnp.float32, jnp.bfloat16, jnp.float16)
"""The dtypes Rime's attention takes its operands in, one a call."""

_RIME_OPERANDS = (
    _Need('quantized', lambda case: case.quantized in (None, 'rime'),
          "a quantized model's rule owns the call's products in a form Rime's quantized attention does not "
          "compute (`AttentionCase.quantized`)", row=INHERENT),
    _Need('dtype', lambda case: case.dtype in RIME_DTYPES and case.key_dtype == case.dtype,
          lambda case: f"the query is {case.dtype} and the keys are {case.key_dtype}, where Rime's attention "
                       "takes one dtype of fp32, bf16 and fp16 on its queries and keys (its values' its "
                       "planner states, `AttentionCase.declined`)", row=INHERENT),
    NATIVE_FLOAT16,
    _Need('mask', lambda case: not case.mask,
          "the call has an arbitrary mask, which Rime's attention reads as spans and never as a mask",
          row=INHERENT),
    _Need('bias', lambda case: not case.bias or case.bias_hook,
          "the call's bias is not 4-D one term a key or a query's every key, its rows and heads the call's "
          "or one for them all, or is wider than fp32, which Rime's bias forms read it in", row=INHERENT),
    _Need('shards', lambda case: case.shards == 1,
          "an automatic sequence axis gathers the keys, and a launch would gather the queries back",
          row=INHERENT),
)
"""What Rime's launches need of a call's operands: one dtype of them, visibility as spans, a bias in one of
its forms and an unsplit sequence."""


def _planned(refusal: Callable[[AttentionCase], str | None], what: str) -> Requirement[AttentionCase]:
    """The requirement Rime's planner takes a call's launches (`refusal`, why it declines them, None where it
    takes them): a limit its planner lifts, so a GPU's claim on its route stays while it holds
    (`tests/model_flows.claimed`), under the row tracking its `what`'s plan."""
    def refused(case: AttentionCase) -> Refusal | None:
        reason = refusal(case)
        return None if reason is None else Refusal('plan', (
            f"Rime's plan declines the {what} of {case.heads} heads over {case.kv_heads}, "
            f"{case.head_dim} wide"
            f"{'' if case.value_dim == case.head_dim else f', its values {case.value_dim}'}, in {case.dtype} "
            f"on this GPU: {reason}"))

    return analysed('plan', refused, f"roadmap: Rime's {what} plan")


RIME_SUPPORTS = (*_RIME_OPERANDS, _planned(_plan_refusal, "attention"), _ARITHMETIC)
"""What Rime's attention needs of a call (`attention_rime.attend`): its operands' (`_RIME_OPERANDS`) and its
plan's admission."""


def _decode_refusal(case: AttentionCase) -> str | None:
    """Why Rime's plan declines a device's part of `case`'s step on the GPU it targets: its decode launches'
    (`attention_rime.decode_declined`, the call's keys a dense cache), a quantized model's its quantized
    launch's (`_plan_refusal`); None where it takes them, or where a host targets none and runs the
    launches' meaning, which takes any."""
    if case.quantized is not None:
        return _plan_refusal(case)
    if (sm := target_sm()) is None:
        return None
    from . import attention_rime

    rows, heads, kv_heads = case.launched
    return attention_rime.decode_declined(
        sm, rows, case.queries, case.keys, heads, kv_heads, case.head_dim, case.value_dim,
        jnp.dtype(case.dtype).name, 0, value_dtype=jnp.dtype(case.value_dtype).name,
        softcap=case.softcap is not None, sinks=case.sinks,
        query_sinks=case.query_sinks, spans=case.starts, in_key=case.in_key, precision=case.products,
        gate=case.gate)



RIME_DECODE_SUPPORTS = (*_RIME_OPERANDS, _planned(_decode_refusal, "decode"), _ARITHMETIC)
"""What Rime's decode needs of a decode step (`attention_rime.decode`, `DECODE`): its operands'
(`_RIME_OPERANDS`) and its plan's admission, a head's sinks or each query's own alike."""

FLASH_BACKWARD = (
    _Need('deterministic', lambda case: not deterministic_ops_requested(),
          "--xla_gpu_deterministic_ops is set, which its backward's atomic sum of the query gradient does "
          "not keep", row=INHERENT),
)

FLASH = Kernel[AttentionCase]('flash', (*FLASH_SUPPORTS, *FLASH_BACKWARD), reverse_only=True)
CUDNN_NEEDS = (_FAST, *CUDNN_SUPPORTS)
CUDNN = Kernel[AttentionCase]('cudnn', CUDNN_NEEDS, reverse_only=True)
XLA = Kernel[AttentionCase]('xla', (_FAST_HANDOFF, *XLA_SUPPORTS), generic=True, portable=True)
RIME = Kernel[AttentionCase]('rime', RIME_SUPPORTS, rime=True)
BLOCKWISE = Kernel[AttentionCase]('blockwise', (
    *_RIME_OPERANDS, _ARITHMETIC,
    _Need('scores', lambda case: not _dense_fits(case),
          lambda case: f"the call's scores fit a device whole (XLA's dense step within the "
                       f"{generation.device_memory()} bytes it holds), which XLA's dense attention or the "
                       "reference takes", row=INHERENT)), generic=True)
"""Rime's launch's meaning where its planner declines the launch (`RIME`'s `plan`) and the call's scores
held whole would not fit a device: the call runs as Rime's route runs it (`attention_rime.attend`), XLA
walking each declined launch's composite a block of keys at a time, a flash attention's memory, never the
reference's whole scores past the device's memory."""
RIME_ATTENDED = frozenset({RIME.name, BLOCKWISE.name})
"""The routes a call runs through Rime's attention (`attention_rime.attend`): its launch, or its meaning
blockwise (`BLOCKWISE`)."""
FLASH_INFERENCE = Kernel[AttentionCase]('flash_inference', (*FLASH_SUPPORTS, *RIME_SUPPORTS))
CUDNN_INFERENCE = Kernel[AttentionCase]('cudnn_inference', (*CUDNN_NEEDS, *RIME_SUPPORTS))


RIME_NAMES = frozenset({'auto', RIME.name, FLASH_INFERENCE.name, CUDNN_INFERENCE.name})
"""The names under which a call may take Rime's launch: 'auto', and every kernel Rime's requirements hold
(`RIME_SUPPORTS`), whose planner a call's case is asked of (`AttentionCase.declined`)."""


def primal_alone(kernel: str) -> tuple[str, str] | None:
    """`(inference_kernel, training_kernel)` of a split route (a call no derivative is taken of on one kernel,
    a differentiated one on Rime's), else None."""
    if kernel == FLASH_INFERENCE.name:
        return 'flash', RIME.name
    if kernel == CUDNN_INFERENCE.name:
        return 'cudnn', RIME.name
    return None


REFERENCES: dict[int, Kernel[AttentionCase]] = {8: FLASH, 9: FLASH, 10: CUDNN, 12: FLASH}
"""The best reference of attention on each CUDA generation (its compute capability's major), measured on one
card of it and stated for the whole generation (`reference_for`): FlashAttention-2 on sm8x (an A100 and an
A10: bf16 forward and backward at five training shapes on an A100, Rime's launches 4.4 to 7.5 times its device
time; on an A10, 1.29 to 1.78 times its forward and 2.16 to 2.47 its training), FlashAttention-3 on sm9x (an
H100: causal bf16, 32 heads over 8 at 1 x 4096 and 2 x 8192, widths 64 to 256, Rime's 1.33 to 2.26 times its
forward and 1.41 to 2.35 its training), cuDNN on sm10x (the same calls on a B300, Rime's 1.37 to 2.90 times
its forward and 2.31 to 3.86 its training; the B200 its generation's), FlashAttention-2 on sm12x (an RTX PRO
6000's prefill grid, beside cuDNN's slice, `REFERENCE_SLICES`). Each generation's default where it takes
the call (`_attention_preferred`), on every shape and card of the generation, until Rime's launch beats it
there (`RIME_KEPT`); the one reference a benchmark times Rime's against (`tools/benchmark_attention.py`)
and a release's timings (dew-ops `queue/rime_times.py`)."""

REFERENCE_SLICES: dict[tuple[int, str | None, int | None], Kernel[AttentionCase]] = {
    (12, "forward", 128): CUDNN}
"""The slices of a generation another reference leads, by `(major, phase, width)`: cuDNN on sm12x's forward of
128-wide heads (an RTX PRO 6000's prefill grid, FlashAttention-2 ahead at 64 and 256)."""

RIME_KEPT: frozenset[tuple[int, str | None, str | None, int | None]] = frozenset({(12, None, None, None)})
"""The slices of a generation `(major, phase, dtype, width)` Rime's launch stays the default on, each None for
every phase, dtype or width: where it beats the generation's reference, dropped back to it slice by slice
(sm12x, whose default no measurement moved off Rime's)."""


def reference_for(capability: tuple[int, int], case: AttentionCase | None = None, *,
                  phase: str | None = None) -> Kernel[AttentionCase] | None:
    """The reference of attention on a GPU of compute `capability` (`REFERENCES`, `REFERENCE_SLICES`), for a
    call of `case`'s width in `phase` ('forward' or 'training', None either): None on a generation measured
    against none."""
    major = capability[0]
    width = None if case is None else case.head_dim
    return REFERENCE_SLICES.get((major, phase, width), REFERENCES.get(major))


def rime_kept(capability: tuple[int, int], case: AttentionCase, *, phase: str | None = None) -> bool:
    """Whether a call of `case` in `phase` on a GPU of compute `capability` stays on Rime's launch by default
    (`RIME_KEPT`): a slice holding its generation, phase, dtype and width, each of the slice's None any."""
    stated = (capability[0], phase, np.dtype(case.dtype).name, case.head_dim)
    return any(all(want is None or want == have for want, have in zip(kept, stated, strict=True))
               for kept in RIME_KEPT)


def _attention_preferred(case: AttentionCase) -> str:
    """The attention kernel a call prefers: a quantized model's rule's; a TPU's Pallas kernel; on a GPU the
    generation's reference (`reference_for`) where Rime's launch stays no default there (`rime_kept`) and the
    reference takes the call as Rime's reads it, the program may hold it and a forward derivative runs no walk
    beside it (`_reference_takes`), else Rime's; on another host Rime's meaning where XLA's dense step would
    not fit, else XLA's."""
    backend = generation.backend()
    if case.quantized is not None:
        return case.quantized
    if backend == 'tpu' and _flash_case(case):
        return 'tpu'
    if backend == 'gpu':
        found = generation.lowering_capability()
        reference = None if found is None or rime_kept(found, case) else reference_for(found, case)
        return reference.name if reference is not None and _reference_takes(reference, case) else RIME.name
    if backend != 'tpu' and not _dense_fits(case):
        return RIME.name
    return 'xla' if backend != 'tpu' else 'tpu'


def _reference_takes(reference: Kernel[AttentionCase], case: AttentionCase) -> bool:
    """Whether the call takes its GPU's measured `reference` by default: where the reference takes it (its
    own refusals), a program of its generation may hold it (`_held_to_one_gpu`), it reads the call's bias as
    Rime's launch does, and the call is no forward derivative's. A compact bias (a band, a separable or a
    relative one: `case.separable_bias`) Rime's launch reads as stated, a reference written out
    `[B, H, Q, K]` (`attention._kernel_bias`: 256 GiB of fp32 at two rows of 32 heads over 32768 keys). A
    reverse-only reference's forward mode is Rime's meaning walked a block of keys at a time
    (`attention._ran`), which gives the value too: within a forward derivative's block
    (`attention.forward_mode_attention`, a consistency model's JVP, sCM's) its own forward would run for
    nothing beside it. The references' measurements are of calls and their reverse, none of a forward
    derivative."""
    return (reference.refused(case) is None and _held_to_one_gpu(reference.name) is None
            and not case.separable_bias
            and not (_cache.FORWARD_MODE_ATTENTION.value and reference.reverse_only))


def _held_to_one_gpu(kernel: str) -> str | None:
    """Why a program compiled for any GPU of its generation (`generation.assumed`'s `portable`) holds no
    launch of `kernel`, None where it may: a target's fact, never a host's. A cuDNN plan compiled with no
    device holds to its GPU's model alone."""
    found = generation.assumption()
    if kernel != 'cudnn' or found is None or not found.portable:
        return None
    return (f"a cuDNN plan compiled with no device holds to its GPU's model alone, and this program is "
            f"compiled for any {found.generation}: compile it for the run host's own GPUs "
            "(`dew.training.ahead.host_gpus`)")


def unlowered(kernel: str) -> str | None:
    """Reason this host cannot compile-only lower `kernel` for the GPU a call lowers for (an assumed one, or
    a compile-only device it is placed on: `generation.lowering_capability`), or None: a cuDNN plan in a
    program for any GPU of the generation (`_held_to_one_gpu`), or one this host's cuDNN cannot plan with no
    device (`dew._cache.deviceless_cudnn`)."""
    if gpu_placed() or kernel != 'cudnn' or generation.lowering_capability() is None:
        return None
    return _held_to_one_gpu(kernel) or _cache.deviceless_cudnn()


ATTENTION = Op[AttentionCase](Choice.ATTENTION, (
    FLASH,
    Kernel[AttentionCase]('triton', TRITON_SUPPORTS, reverse_only=True),
    CUDNN,
    Kernel[AttentionCase]('tpu', TPU_SUPPORTS),
    XLA,
    BLOCKWISE,
    Kernel[AttentionCase]('reference', (), generic=True, portable=True),
    RIME,
    FLASH_INFERENCE,
    CUDNN_INFERENCE,
), _attention_preferred, unlowered)


def _decode_preferred(case: AttentionCase) -> str:
    if case.quantized is not None:
        return case.quantized
    return RIME.name if generation.backend() == 'gpu' else 'xla'


DECODE_QUERIES = 16
"""The most query positions a call holds as a decode step (`decodes`): a step's token and its drafts; more
read as a prefill's."""

DECODE = Op[AttentionCase](Choice.DECODE, (
    Kernel[AttentionCase]('rime', RIME_DECODE_SUPPORTS, rime=True),
    CUDNN,
    XLA,
    BLOCKWISE,
    Kernel[AttentionCase]('reference', (), generic=True, portable=True),
), _decode_preferred, unlowered)
"""A decode step's routes: Rime's decode launches, cuDNN's and jax.nn's, and where none takes it and its
scores would not fit a device whole, Rime's attention's meaning blockwise as a prefill's runs it
(`BLOCKWISE`, never the decode launches' meaning), else the reference."""


def reverse_only(kernel: str) -> bool:
    return any(each.reverse_only for op in (ATTENTION, DECODE) for each in op.kernels if each.name == kernel)


def decodes(case: AttentionCase) -> bool:
    """Whether `case` routes through the `DECODE` selector: a GPU's few query positions over key lengths,
    its query heads grouped over its key heads (`heads % kv_heads`), as a decode step lays them."""
    if case.dropout or case.filled or not (case.lengths and case.queries <= DECODE_QUERIES
            and not (case.mask or case.spans_only or case.bias or case.causal) and case.window is None
            and case.documents is None):
        return False
    return generation.backend() == 'gpu' and case.heads % case.kv_heads == 0
