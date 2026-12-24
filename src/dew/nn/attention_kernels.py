"""The attention selectors' data (`dew.nn.attention.resolve_implementation`): what a call is to them
(`AttentionCase`), each attention kernel's requirements (its `SUPPORTS`), the target's preference,
and the two selectors, attention's (`ATTENTION`) and a decode step's (`DECODE`), which
`dew.nn.kernels.selection.select` evaluates while a program traces."""

import dataclasses
import functools
import importlib
import importlib.util
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime

from dew import _cache, _facts
from dew._devices import deterministic_ops_requested
from dew._rime.rows_dispatch import accepts, rime_ready, target_sm

from .kernels import generation
from .kernels.generation import INHERENT, Choice, device_generation, gpu_placed
from .kernels.selection import Kernel, Op, Requirement
from .kernels.targets import capability
from .precision import FP32_PRODUCTS, wide_cpu_arithmetic
from .precision_values import precision_names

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
    causal: bool
    window: int | None
    documents: str | None
    aligned: bool
    max_segments: int | None
    lengths: bool
    starts: bool
    blocks: bool
    spans_only: bool
    mask: bool
    bias: bool
    bias_hook: bool
    dense_bias: bool
    sinks: bool
    softcap: float | None
    arithmetic: bool
    narrows: bool
    dropout: bool
    splash_mask: bool
    shards: int
    form: str = "fast"
    rows: int = 1
    launch: tuple[int, int, int] | None = None
    filled: bool = False
    """Whether the call weighs each key it hides at a logit of its own (`mask_fill`), which no decode kernel
    weighs: such a call is no decode step (`decodes`)."""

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
    fp32_products: bool = False
    """Whether the call's fp32 operands' products are declared in IEEE fp32 (`precision.FP32_PRODUCTS`: its
    stated precision, else the run's), which a kernel multiplying fp32 operands in TF32 does not compute."""

    @property
    def cell(self) -> tuple[str | None, "CallKind"]:
        """Declared receipt cell `(generation, CallKind)`; `measured=False` outside timed shapes."""
        if decodes(self):
            return device_generation(), CallKind.of(self.dtype, decode=True)
        where, kind = device_generation(), CallKind.of(self.dtype)
        parts = MEASURED.get((where, kind))
        if parts is None:
            return where, kind
        held = next((part for part, timed in parts if timed.holds(self)), None)
        return (where, held) if held is not None else (where, kind._replace(measured=False))


class CallKind(NamedTuple):
    """Receipt grouping key: normalized dtype, decode flag, measured flag, width slice, cache."""

    dtype: np.dtype
    decode: bool = False
    measured: bool = True
    widths: tuple[int, ...] | None = None
    cache: bool = False

    @classmethod
    def of(cls, dtype, *, decode: bool = False) -> "CallKind":
        dtype = jnp.dtype(dtype)
        return cls(SIXTEEN_BIT[0] if dtype in SIXTEEN_BIT else dtype, decode)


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
          lambda case: ((archs := flash_architectures()) is None or generation.assumption() is not None
                        or _flash_built()),
          lambda case: f"the installed dew_flash_attn holds no code for {generation.lowering_generation()}",
          row='roadmap: flash wheel architectures'),
)
def cudnn_packs(own: bool, bounded: bool, hidden: bool) -> bool:
    """Whether cuDNN runs packed documents natively (own bounded documents, no mask/bias, sm90+)."""
    named = capability(device_generation())
    return own and bounded and not hidden and named is not None and named >= (9, 0)


CUDNN_SUPPORTS = (
    _WHOLE_PRODUCTS,
    _ON_GPU,
    _Need('capability', lambda case: generation.cuda_at_least(8, 0), "cuDNN takes bf16 and fp16 from sm80",
                row=INHERENT),
    _Need('dtype', lambda case: cudnn_takes(case.dtype), lambda case: f"the query is {case.dtype}",
                row=INHERENT),
    _Need('head_dim', lambda case: case.head_dim % 8 == 0 and case.head_dim <= cudnn_max_head_dim(),
                lambda case: f"the heads are {case.head_dim} wide, past the {cudnn_max_head_dim()} it "
                             "tiles here", row=INHERENT),
    _Need('softcap', lambda case: case.softcap is None, "the call has a logit softcap",
                row=INHERENT),
    _Need('sinks', lambda case: not case.sinks, "the call has attention sinks", row=INHERENT),
    _Need('bidirectional_window', lambda case: case.window is None or case.causal or case.aligned,
                "cuDNN keeps a window behind the query only", row=INHERENT),
    _Need('documents', lambda case: case.documents is None or case.aligned or case.packed,
                "cuDNN takes packed documents as its packed sequences only where they are a call's own, "
                "bounded, beside nothing else hiding keys, on sm90 or later (`cudnn_packs`); "
                "otherwise only as their mask, a dense bias that costs more than the xla kernel's mask "
                "(`_attention_kernel` builds it where cuDNN is named)",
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
    """Whether the TPU kernel takes the call on its pallas flash kernel whatever its lengths
    (`attention_tpu.pallas_flash_attention`): a separable bias written out, a mask of the call's own data
    (block groups, key validity, counted places) or a query's own sinks, one more key of no value, none of
    which splash's descriptor describes."""
    return case.separable_bias or case.spans_only or case.query_sinks


TPU_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    # Elsewhere it runs interpreted, where 'tpu' is named.
    TPU_BACKEND,
    NATIVE_FLOAT16,
    _Need('bias', lambda case: not case.bias or case.separable_bias,
          "splash takes no bias; flash adds a dense one beside the scores, which XLA's attention adds alike",
          row=INHERENT, kind='measured'),
    _Need('key_lengths', lambda case: not (case.lengths or case.starts) or _flash_case(case),
          "splash takes key lengths and starts only as a mask it cannot describe", row=INHERENT,
          kind='measured'),
    # Named, the tpu path takes the documents' mask on its pallas flash kernel (`_attention_kernel`).
    _Need('aligned', lambda case: not case.aligned or _flash_case(case),
          "splash aligns causality to the first key, not a cache call's last",
          row='roadmap: splash over cache documents', kind='measured'),
    _Need('softcap', lambda case: case.softcap is None or not _flash_case(case),
          "flash, which takes the call where splash's descriptor cannot, has no softcap", row=INHERENT),
    _Need('flash_fits', lambda case: not _flash_case(case) or _dense_fits(case),
          lambda case: f"flash adds the call's bias and mask as one [B, H, Q, K] array beside its gradient, "
                       f"no larger than XLA's dense step's {_dense_peak(case)} bytes, past the "
                       f"{generation.device_memory()} a device holds", row='5283', kind='measured'),
    *(_Need(code, test, detail, row=INHERENT, kind='measured') for code, test, detail in (
        ('dtype', lambda case: case.dtype in SPLASH_DTYPES, "splash and flash take bf16 and fp32"),
        ('shards', lambda case: case.shards == 1,
         "an automatic sequence axis gathers the keys, and a pallas call would gather the queries back"),
        ('tiles', lambda case: _flash_case(case) or (
            case.queries % SPLASH_LANES == 0 and case.keys % SPLASH_LANES == 0
            and min(case.queries, case.keys) >= SPLASH_MIN_LENGTH and case.splash_mask),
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
    _Need('dtypes', lambda case: case.key_dtype == case.dtype,
          lambda case: f"jax.nn's attention takes a query of its keys' dtype, not {case.dtype} over "
                       f"{case.key_dtype} (`dot_product_attention`'s `_check_shape_and_dtype`)",
          row=INHERENT, kind='handoff'),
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
    """Whether XLA dense attention's training step peak fits `generation.device_memory()`."""
    memory = generation.device_memory()
    if memory is None or _dense_bound_of(case.rows, case.queries, case.heads, case.keys, case.kv_heads,
                                         case.head_dim, jnp.dtype(case.dtype).name, case.causal) <= memory:
        return True
    peak = _dense_peak(case)
    return peak is None or peak <= memory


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
    from dew import algebra
    from dew.nn.kernels import options
    from dew.nn.kernels.templates import compiling
    from dew.telemetry.instrumentation import compiled_memory

    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype, sharding=placed)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype, sharding=placed)
    with compiling.read_offline(), algebra.passes(on=False):
        compiled = compiling.xla_compiled(
            options.jit(_dense_step(causal)).lower(query, key, key, query), None)
    memory = compiled_memory(compiled)
    return None if memory is None else memory.summed


def _rime_planned(case: AttentionCase) -> bool:
    """Whether Rime's plan admits `case`'s forward and backward on the GPU it targets
    (`codegen_plan_attention_launch`'s `prefill_fwd` and `prefill_bwd`): its heads, its keys' width and its
    values' (a latent call's narrower values), dtype and hooks; a host targeting none runs the launch's
    meaning (`composites.attention_surface`'s decomposition), which takes any."""
    if (sm := target_sm()) is None:
        return True
    return all(accepts(_rime.codegen_plan_attention_launch, sm, case.rows, case.queries, case.keys,
                       case.heads, case.kv_heads, case.head_dim, value_dim=case.value_dim, kind=kind,
                       dtype=jnp.dtype(case.dtype).name,
                       mask="causal" if case.causal else "full", softcap=case.softcap is not None,
                       has_sinks=case.sinks, has_doc_ids=case.documents is not None,
                       accurate=case.form == "accurate")
               for kind in ("prefill_fwd", "prefill_bwd"))


RIME_DTYPES = (jnp.float32, jnp.bfloat16, jnp.float16)
"""The dtypes Rime's attention takes its operands in, one a call."""

_RIME_OPERANDS = (
    _Need('quantized', lambda case: case.quantized in (None, 'rime'),
          "a quantized model's rule owns the call's products in a form Rime's quantized attention does not "
          "compute (`AttentionCase.quantized`)", row=INHERENT),
    _Need('dtype', lambda case: case.dtype in RIME_DTYPES and case.key_dtype == case.dtype,
          lambda case: f"the query is {case.dtype} and the keys are {case.key_dtype}, where Rime's attention "
                       "takes one dtype of fp32, bf16 and fp16 on its operands", row=INHERENT),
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


def _unplanned(case: AttentionCase) -> str:
    return (f"Rime's plan admits no attention of {case.heads} heads over {case.kv_heads}, "
            f"{case.head_dim} wide"
            f"{'' if case.value_dim == case.head_dim else f', its values {case.value_dim}'}, in {case.dtype} "
            "on this GPU")


RIME_SUPPORTS = (*_RIME_OPERANDS, _Need('plan', _rime_planned, _unplanned, row=INHERENT), _ARITHMETIC)
"""What Rime's attention needs of a call (`attention_rime.attend`): its operands' (`_RIME_OPERANDS`) and its
plan's admission."""


def _rime_decode_planned(case: AttentionCase) -> bool:
    """Whether Rime's plan admits `case`'s step on the GPU it targets: its decode launches'
    (`attention_rime.decode_planned`, the call's keys a dense cache), a quantized model's its quantized
    launch's (`_rime_planned`); a host targeting none runs the launches' meaning, which takes any."""
    if case.quantized is not None:
        return _rime_planned(case)
    if (sm := target_sm()) is None:
        return True
    from . import attention_rime

    return attention_rime.decode_planned(
        sm, case.rows, case.queries, case.keys, case.heads, case.kv_heads, case.head_dim, case.value_dim,
        jnp.dtype(case.dtype).name, 0, softcap=case.softcap is not None, sinks=case.sinks, ids=False,
        accurate=case.form == "accurate")


RIME_DECODE_SUPPORTS = (
    *_RIME_OPERANDS,
    _Need('query_sinks', lambda case: not case.query_sinks,
          "Rime's decode folds a head's sinks, not each query's own",
          row="roadmap: Rime's decode over a query's own sinks"),
    _Need('plan', _rime_decode_planned, _unplanned, row=INHERENT),
    _ARITHMETIC,
)
"""What Rime's decode needs of a decode step (`attention_rime.decode`, `DECODE`): its operands'
(`_RIME_OPERANDS`), a head's sinks and its plan's admission."""

def _rime_launches() -> bool:
    """Whether Rime's attention launches its kernels here: for a CUDA GPU of sm80 or later (`target_sm`). Off
    one it runs its launch's meaning (`composites.attention_surface`'s decomposition), whose products state
    no precision and take the run's, so they compute whatever it declares."""
    return target_sm() is not None


TF32_PRODUCTS = _Need('products', lambda case: not case.fp32_products or not _rime_launches(),
                      "the call's fp32 operands multiply in IEEE fp32 (`highest`, stated or the run's), and "
                      "Rime's attention multiplies them in TF32", row=INHERENT)
"""Rime's attention's fp32 products, TF32's where it launches (`_rime_launches`): a call declaring them in
IEEE fp32 takes XLA's, which computes them (its decode's own products `RIME_DECODE_PRODUCTS` states)."""


@dataclasses.dataclass(frozen=True)
class Timed:
    """Shape matcher for a declared receipt (`RECEIPTS`)."""

    shortest: int | None = None
    longest: int | None = None
    widths: tuple[int, ...] | None = None
    groups: tuple[int, ...] | None = None
    causal: bool | None = None
    windows: bool = True
    documents: "bool | Timed" = True
    rows: tuple[int, ...] | None = None
    heads: tuple[tuple[int, int], ...] | None = None
    dtypes: tuple[str, ...] | None = None
    pairs: tuple[tuple[int, int], ...] | None = None
    cells: tuple[tuple[int, int, int, int, int, int], ...] | None = None
    lengths: bool | None = None
    packed: bool | None = None

    def holds(self, case: AttentionCase) -> bool:
        # No receipt timed a separable bias or visibility of spans alone (block groups, key validity,
        # counted places), which jax.nn's attention takes as a dense mask of every query's keys.
        if case.separable_bias or case.spans_only:
            return False
        if case.documents is not None and not isinstance(self.documents, bool):
            return self.documents.holds(case)
        rows, heads, kv_heads = case.launched
        return ((self.shortest is None or self.shortest <= min(case.queries, case.keys))
                and (self.longest is None or max(case.queries, case.keys) <= self.longest)
                and (self.widths is None or case.head_dim in self.widths)
                and (self.groups is None or heads // kv_heads in self.groups)
                and (self.causal is None or case.causal == self.causal)
                and (self.windows or case.window is None)
                and (case.documents is None or self.documents is True)
                and (self.rows is None or rows in self.rows)
                and (self.heads is None or (heads, kv_heads) in self.heads)
                and (self.dtypes is None or case.dtype.name in self.dtypes)
                and (self.pairs is None
                     or (case.queries == case.keys and (rows, case.queries) in self.pairs))
                and (self.cells is None
                     or (rows, case.queries, case.keys, heads, kv_heads, case.head_dim) in self.cells)
                and (self.lengths is None or case.lengths == self.lengths)
                and (self.packed is None or case.packed == self.packed))


FLASH_BACKWARD = (
    _Need('deterministic', lambda case: not deterministic_ops_requested(),
          "--xla_gpu_deterministic_ops is set, which its backward's atomic sum of the query gradient does "
          "not keep", row=INHERENT),
)

FLASH = Kernel[AttentionCase]('flash', (*FLASH_SUPPORTS, *FLASH_BACKWARD), reverse_only=True)
CUDNN_NEEDS = (_FAST, *CUDNN_SUPPORTS)
CUDNN = Kernel[AttentionCase]('cudnn', CUDNN_NEEDS, reverse_only=True)
XLA = Kernel[AttentionCase]('xla', (_FAST_HANDOFF, *XLA_SUPPORTS), generic=True, portable=True)
_RIME_RUNTIME = _Need('rime_runtime', lambda case: rime_ready(),
                      "the active JAX build carries no `rime.*` composite across its transformations (vmap, "
                      "checkify), as every Rime launch requires (`rows_dispatch.rime_ready`)", row=INHERENT)
RIME = Kernel[AttentionCase]('rime', (*RIME_SUPPORTS, TF32_PRODUCTS, _RIME_RUNTIME), rime=True)
FLASH_INFERENCE = Kernel[AttentionCase]('flash_inference', (*FLASH_SUPPORTS, *RIME_SUPPORTS))
CUDNN_INFERENCE = Kernel[AttentionCase]('cudnn_inference', (*CUDNN_NEEDS, *RIME_SUPPORTS))


def primal_alone(kernel: str) -> tuple[str, str] | None:
    """`(inference_kernel, training_kernel)` of a split route (a call no derivative is taken of on one kernel,
    a differentiated one on Rime's), else None."""
    if kernel == FLASH_INFERENCE.name:
        return 'flash', RIME.name
    if kernel == CUDNN_INFERENCE.name:
        return 'cudnn', RIME.name
    return None


class Receipt(NamedTuple):
    timed: Timed
    kernel: Kernel[AttentionCase]
    evidence: str


_SWEEP = Timed(1024, 32768, (64, 128), (4,), windows=False, documents=False, heads=((32, 8),),
               dtypes=("bfloat16",),
               pairs=((4, 1024), (2, 2048), (2, 4096), (1, 8192), (1, 16384), (1, 32768)))
_FP32_STEPS = Timed(0, 1024)
_B200_GRID = tuple((rows, tokens, tokens, heads, kv_heads, width)
                   for rows, tokens in ((64, 256), (32, 512), (16, 1024), (8, 2048), (1, 32768))
                   for heads, kv_heads in ((8, 2), (16, 4), (32, 8)) for width in (64, 128, 256))
_B200_MODELS = ((1, 12288, 12288, 16, 4, 256), (2, 4096, 4096, 16, 4, 256), (2, 4096, 4096, 32, 8, 128),
                (1, 16384, 16384, 32, 8, 128))
_B200 = Timed(causal=True, windows=False,
              documents=Timed(causal=True, windows=False, dtypes=("bfloat16",), packed=True,
                              cells=((1, 12288, 12288, 16, 4, 256), (4, 12288, 12288, 16, 4, 256))),
              dtypes=("bfloat16",), cells=_B200_GRID + _B200_MODELS)
_CACHE_CELLS = ((1, 4096, 64), (1, 4096, 128), (1, 32768, 64), (1, 32768, 128), (8, 4096, 64), (8, 4096, 128))


def _cache_steps(*cells: tuple[int, int, int]) -> Timed:
    return Timed(causal=False, windows=False, documents=False, dtypes=("bfloat16",), lengths=True,
                 cells=tuple((rows, 4, keys, 8, 8, width) for rows, keys, width in cells))


_CACHE_KIND = CallKind.of(jnp.bfloat16)._replace(cache=True)
_G4_FLASH = Timed(4096, 8192, (64, 256), (4,), windows=False, documents=False, heads=((32, 8),),
                  dtypes=("bfloat16",), pairs=((1, 4096), (2, 8192)))
_G4_CUDNN = dataclasses.replace(_G4_FLASH, widths=(128,))
_G4_PARTS = {timed: CallKind.of(jnp.bfloat16)._replace(widths=timed.widths)
             for timed in (_G4_FLASH, _G4_CUDNN)}

RECEIPTS: dict[tuple[str | None, CallKind], Receipt] = {
    ('sm90', CallKind.of(jnp.bfloat16)): Receipt(_SWEEP, FLASH, (
        "FlashAttention-3's forward and training step hold check 1 and measured faster than the Mosaic "
        "template on an H100 at every timed call, causal and full")),
    ('sm90', CallKind.of(jnp.float32)): Receipt(_FP32_STEPS, XLA, (
        "jax.nn's xla attention measured faster than the template's fp32 route on an H100 for a training "
        "step's attention at Qwen3-8B's widths")),
    ('sm100', CallKind.of(jnp.bfloat16)): Receipt(_B200, CUDNN, (
        "cuDNN's fused attention measured faster than the template on a B200, paired, at every call of its "
        "grid and its model calls, causal bf16 forwards and training steps, but three: the training at 1 x "
        "32768 at 32/8 d128, 16/4 d256 and 32/8 d256, where the template's did not complete and cuDNN is the "
        "one measured route, no paired win, its native re-time pending. A call of packed documents runs "
        "cuDNN's packed sequences (`attention._cudnn_packed`), faster than the template at every cell timed, "
        "though its backward's workspace grows with the square of a row's tokens")),
    ('sm80', CallKind.of(jnp.bfloat16)): Receipt(_SWEEP, FLASH_INFERENCE, (
        "FlashAttention-2 measured faster than the template on an A100 at every timed call; its forward "
        "holds check 1, its backward does not (dK's error past 1.5 times the reference's), so a "
        "differentiated call trains on Rime's attention")),
    ('sm80', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS), CUDNN_INFERENCE, (
        "cuDNN's whole call measured more than 15% faster than the default route (the attention template's "
        "split walk and merge) on an A100 at every step over a full bf16 key cache timed but two, 32 query "
        "heads over 8, check 1 holding for every arm; at eight rows over 32768 keys the template within 15%, "
        "left to it")),
    ('sm90', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS, (8, 32768, 64)), CUDNN_INFERENCE, (
        "cuDNN's whole call measured more than 15% faster than the default route on an H100 at every step "
        "over a full bf16 key cache timed but one, 32 query heads over 8; at eight rows over 32768 keys at "
        "width 128 the template within 15%, left to it")),
    ('sm120', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS), CUDNN_INFERENCE, (
        "cuDNN's whole call measured more than 15% faster than the default route on an RTX PRO 6000 at "
        "every step over a full bf16 key cache timed but two, 32 query heads over 8, check 1 holding for "
        "every arm; at eight rows over 32768 keys the template within 15%, left to it")),
    ('sm80', CallKind.of(jnp.float32)): Receipt(_FP32_STEPS, XLA, (
        "jax.nn's xla attention measured faster than the template's fp32 route on an A100 at Qwen3-8B's "
        "widths (32/8 heads x 128), its training step and its forward alike")),
    ('sm120', _G4_PARTS[_G4_FLASH]): Receipt(_G4_FLASH, FLASH_INFERENCE, (
        "FlashAttention-2's forward, holding check 1, measured fastest of the qualified forwards on an RTX "
        "PRO 6000 at widths 64 and 256, against the template's and cuDNN's where it ran. Its training step "
        "fails check 1 at every cell run (dK's error past 1.5 times the reference's), as do cuDNN's at width "
        "64 and xla's where it plans within the device's memory; cuDNN's does not compile at width 256. The "
        "template's training held check 1 at every cell, so a differentiated call trains on Rime's "
        "attention, which replaced it")),
    ('sm120', _G4_PARTS[_G4_CUDNN]): Receipt(_G4_CUDNN, CUDNN_INFERENCE, (
        "cuDNN's forward, holding check 1, measured fastest of the qualified forwards on an RTX PRO 6000 at "
        "width 128, against FlashAttention-2's and the template's, by its median where their rounds "
        "overlap. Its training fails check 1 at every cell, as FlashAttention-2's does, so a differentiated "
        "call trains on Rime's attention")),
}
DECLARED = {cell: (receipt.kernel, receipt.evidence) for cell, receipt in RECEIPTS.items()}

MEASURED: dict[tuple[str | None, CallKind], tuple[tuple[CallKind, Timed], ...]] = {}
for (_where, _kind), _receipt in RECEIPTS.items():
    _base = (_where, _kind._replace(widths=None, cache=False))
    MEASURED[_base] = (*MEASURED.get(_base, ()), (_kind, _receipt.timed))


def _attention_preferred(case: AttentionCase) -> str:
    """Default preferred attention kernel outside declared receipt cells."""
    backend = generation.backend()
    if case.quantized is not None:
        return case.quantized
    if backend == 'tpu' and _flash_case(case):
        return 'tpu'
    if backend == 'gpu' or (backend != 'tpu' and not _dense_fits(case)):
        return RIME.name
    return 'xla' if backend != 'tpu' else 'tpu'


def unlowered(kernel: str) -> str | None:
    """Reason this host cannot compile-only lower `kernel` for the GPU a call lowers for (an assumed one, or
    a compile-only device it is placed on: `generation.lowering_capability`), or None."""
    if gpu_placed() or kernel != 'cudnn' or generation.lowering_capability() is None:
        return None
    found = generation.assumption()
    if found is not None and found.portable:
        return (f"a cuDNN plan compiled with no device holds to its GPU's model alone, and this program is "
                f"compiled for any {found.generation}: compile it for the run host's own GPUs "
                "(`dew.training.ahead.host_gpus`)")
    loaded = dict(_cache.cuda_libraries()).get("cudnn") is not None
    return None if loaded else "this host loads no cuDNN library"


ATTENTION = Op[AttentionCase](Choice.ATTENTION, (
    FLASH,
    Kernel[AttentionCase]('triton', TRITON_SUPPORTS, reverse_only=True),
    CUDNN,
    Kernel[AttentionCase]('tpu', TPU_SUPPORTS, reverse_only=True),
    XLA,
    Kernel[AttentionCase]('reference', (), generic=True, portable=True),
    RIME,
    FLASH_INFERENCE,
    CUDNN_INFERENCE,
), _attention_preferred, unlowered, DECLARED)


def _decode_preferred(case: AttentionCase) -> str:
    if case.quantized is not None:
        return case.quantized
    return RIME.name if generation.backend() == 'gpu' else 'xla'


_FP32_DECODE = ("jax.nn's xla attention measured faster than the decode kernel and the attention template's "
                "decode at every fp32 decode shape timed, its products IEEE fp32 as theirs (`highest`; wall "
                "a step over 50 steps in one loop, interleaved rounds, 1 to 128 rows over 4096 and 32768 "
                "keys, 32 or 16 query heads over 8, 128 or 64 wide): {}")

DECODE_DECLARED: dict[tuple[str | None, CallKind], tuple[Kernel[AttentionCase], str]] = {
    ('sm80', CallKind.of(jnp.float32, decode=True)): (XLA, _FP32_DECODE.format(
        "on an A100, faster than the decode kernel and the template at every shape")),
    ('sm90', CallKind.of(jnp.float32, decode=True)): (XLA, _FP32_DECODE.format(
        "on an H100, faster than the decode kernel and the template at every shape")),
}


def run_products(case: AttentionCase) -> bool:
    """Whether the decode kernels honor the run's declared default matmul precision for `case.dtype`."""
    names = precision_names(_facts.matmul_precision()) - {"DEFAULT"}
    if not names:
        return True
    if jnp.dtype(case.dtype) == jnp.dtype(jnp.float32):
        return names <= FP32_PRODUCTS
    return not any(name.endswith(("_BF16", "_F16")) for name in names)


def _unhonored(case: AttentionCase) -> str:
    return (f"the run declares products ({_facts.matmul_precision()}) the decode kernels do not compute for "
            f"{case.dtype} operands: xla's attention honors them")


PRODUCTS = _Need('products', run_products, _unhonored, row=INHERENT)

RIME_DECODE_PRODUCTS = _Need('products', lambda case: run_products(case) or not _rime_launches(), _unhonored,
                             row=INHERENT)
"""The decode kernels' products (`PRODUCTS`) where Rime launches them (`_rime_launches`); its launch's
meaning, off a GPU, computes what the run declares."""

DECODE_QUERIES = 16
"""The most query positions a call holds as a decode step (`decodes`): a step's token and its drafts; more
read as a prefill's."""

DECODE = Op[AttentionCase](Choice.DECODE, (
    Kernel[AttentionCase]('rime', (*RIME_DECODE_SUPPORTS, RIME_DECODE_PRODUCTS, _RIME_RUNTIME), rime=True),
    Kernel[AttentionCase]('cudnn', (*CUDNN_NEEDS, PRODUCTS), reverse_only=True),
    XLA,
    Kernel[AttentionCase]('reference', (), generic=True, portable=True),
), _decode_preferred, unlowered, DECODE_DECLARED)


def keeps_reference_rows(kernel: str, *, masked: bool, filled: bool, sunk: bool, biased: bool) -> bool:
    """Whether `kernel` matches `reference_attention`'s massless-row semantics (NaN vs 0) in fwd/VJP."""
    if kernel == 'reference':
        return True
    if filled or sunk:
        return False
    if kernel == RIME.name or not (masked or biased):
        return True
    if kernel == 'xla':
        return not masked
    return kernel in ('flash', 'flash_inference', 'cudnn', 'cudnn_inference') and not biased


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
