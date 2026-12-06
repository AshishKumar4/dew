"""The attention selectors' data (`dew.nn.attention.resolve_implementation`): what a call is to them
(`AttentionCase`), each attention kernel's requirements (its `SUPPORTS`), the target's preference,
and the two selectors, attention's (`ATTENTION`) and a decode step's (`DECODE`), which
`dew.nn.kernels.selection.select` evaluates while a program traces."""

import dataclasses
import functools
import importlib
import importlib.util
import math
from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cache, _facts
from dew._devices import deterministic_ops_requested

from .kernels import decode_attention, generation
from .kernels.generation import INHERENT, Choice, device_generation, gpu_placed
from .kernels.selection import Kernel, Op, Requirement
from .kernels.targets import capability
from .precision import wide_cpu_arithmetic
from .precision_values import asks_default_precision

SIXTEEN_BIT = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The operands FlashAttention's kernels and tokamax's Triton attention are built for, which neither states
(`dew_flash_attn` holds its architectures alone; tokamax checks no query dtype), and a declared cell's 16-bit
kind (`CallKind`), whose receipts timed both alike."""


@functools.cache
def _cudnn_takes(dtype: np.dtype) -> bool:
    """Whether jax.nn's cuDNN attention takes operands of `dtype`: JAX's own check of a call's operands passes
    them (`fused_attention_stablehlo.check_layout`), on the path jax.nn's call takes, which names no FP8
    parameters (an 8-bit query is cuDNN's `use_fp8` path alone, its scales the caller's)."""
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
    """Whether cuDNN's fused attention takes a call of `dtype` (`_cudnn_takes`)."""
    return _cudnn_takes(jnp.dtype(dtype))


def cudnn_max_head_dim() -> int:
    """The widest heads cuDNN's fused bf16/fp16 kernel takes on this GPU: 256 on Hopper and later, 128
    before (jax's `check_is_flash_attention`, jax/_src/cudnn/fused_attention_stablehlo.py, which
    raises past it)."""
    named = capability(device_generation())
    return 256 if named is not None and named >= (9, 0) else 128


FLASH_MAX_HEAD_DIM = 256
# Its backward takes heads up to 192 wide on sm8x parts other than sm80: "FlashAttention backward for
# head dim > 192 requires A100/A800 or H100/H800", measured on an RTX 4080.
FLASH_MAX_BACKWARD_HEAD_DIM = 192
# Packed rows run as varlen sequences, each row's documents and its padding after them, so a row's
# share of the grid is its declared document cap whatever it holds. At Qwen3.5-0.8B's attention (8 x 3072, 8
# query heads over 2 of 256, causal) a cap of 64 ran forward and backward in 2.7 to 4.2 ms on an H100
# and 6.7 to 13.7 on an A100 against the document mask's 12.3 to 12.7 and 22.7 to 24.7; the row
# length's cap took 80 and 160 (docs/performance.md).
FLASH_PACKED_SEGMENTS = 64
# tokamax's Triton attention computes heads 8 wide or narrower wrong: bf16 and fp16 heads of 1 to 8,
# causal or not over 4 to 200 tokens, lay 0.37 to 5.8 of the output's size from float64 on an A100, where
# xla's lay 2e-3, and its own heads of 9 to 128 within twice xla's (ledger 1542).
TRITON_NARROWEST = 9


def flash_architectures() -> tuple[str, ...] | None:
    """The GPU generations the installed dew_flash_attn holds code for, as the wheel reports them
    (its build's CUDA architectures), or None where it is not installed."""
    if importlib.util.find_spec('dew_flash_attn') is None:
        return None
    return importlib.import_module('dew_flash_attn').ARCHITECTURES


@_facts.traced_fact
def flash_lowered() -> bool:
    """Whether FlashAttention's call lowers here for the call's target: the installed wheel holds code for
    it, on this process's own GPU (`gpu_placed`) or, within `assumed`, for the assumed GPU's compile-only
    devices, attached or not: the wheel's FFI targets lower and compile for them on any host, the target
    stated to it (`flash_target`: FlashAttention-3 or -2, and the forward's split of its keys, by the
    target's generation and multiprocessors, not the host's)."""
    architectures = flash_architectures()
    if architectures is None:
        return False
    found = generation.assumption()
    return gpu_placed() or (found is not None and generation.backend() == 'gpu'
                            and flash_built_for(found.generation, architectures))


def flash_target() -> tuple[str, int] | None:
    """The GPU a FlashAttention call lowers for, as the wheel takes it (`dew_flash_attn.targeting`): an
    assumed one's generation and multiprocessors, None for this process's own."""
    if generation.assumption() is None:
        return None
    target = generation.gpu_target()
    return None if target.multiprocessors is None else (target.generation, target.multiprocessors)


def flash_built_for(device: str, architectures: tuple[str, ...]) -> bool:
    """Whether a wheel built for `architectures` holds code the generation `device` runs: a CUDA
    binary for X.Y runs on X.Z from Z = Y up, so its own, or sm80's on any 8.x part."""
    own = capability(device)
    built = [capability(architecture) for architecture in architectures]
    return own is not None and any(named is not None and named[0] == own[0] and named[1] <= own[1]
                                   for named in built)


# Splash's tile size. At 1024 the forward kernel holds 4 MiB of fp32 logits
# plus its operands. On a TPU v6e, Qwen3-0.6B's attention (8 x 1024 tokens,
# 16 query heads over 8, 128 wide, causal) took 1.28 ms forward and backward
# at 1024 with the fused backward, against 1.81 at 512 with separate dq and
# dkv kernels and 1.42 at 512 fused, with the same errors against fp32
# (docs/performance.md). `splash.block_sizes` narrows this to a divisor of
# each sequence, as the mask blocking needs.
SPLASH_BLOCK = 1024
# The kernel tiles the key axis by lanes: the compute block must be a whole
# number of them (`{bkv_compute=} must be a multiple of {NUM_LANES=}`,
# splash_attention_kernel.py:970-971) and the mask blocking must divide both
# sequences (splash_attention_mask_info.py:565-571), so a length that is not
# a multiple of this has no legal block size and never reaches splash.
SPLASH_LANES = 128
# The two input dtypes a TPU matmul takes; fp16 has no MXU path. The kernel
# accumulates in fp32 whatever comes in: the logits carry
# preferred_element_type=float32, and the running max, sum and output stay
# fp32 to the last block, which is the reference softmax.
SPLASH_DTYPES = (jnp.bfloat16, jnp.float32)
# The shortest sequence 'auto' hands splash. tools/qualify_splash.py on one
# v6e (jax 0.11.1, bf16, 16 query heads over 8 key heads of width 128, 16384
# causal tokens a step), a training step: splash 3.24 ms against XLA's 2.62
# at 256 keys, 2.57 against 4.64 at 512, 28.9 against 144.2 at 16384; width
# 64 crosses at the same length. Softcap, sinks and packed ids cost splash
# at most 16% more from 512 to 16384.
SPLASH_MIN_LENGTH = 512


@dataclasses.dataclass(frozen=True)
class AttentionCase:
    """What attention's selector reads of a call (`select_attention`): its shapes `[B, T, N, D]`
    over `[B, S, K, D]` keys, dtypes and validity, which comes as coordinates, never a mask a cache
    built: causality and a window, packed documents (a call's own or another sequence's, `aligned`
    to their last keys under causality or a window, `CrossDocuments`), key lengths and key starts
    (a windowed decode step's first key, `key_value_seq_starts`), and `spans_only`, what only the
    template's spans read (`template.spans`): `blocks`, a causal call's block or image groups, whose queries
    also see their block's later keys, or its keys' validity or the places its window counts, which the
    generic paths take as their mask; `mask` is an arbitrary mask only the generic path takes.
    `arithmetic` is a call asking what only the
    reference path computes (`reference_only`), `narrows` one jax.nn's xla kernel would compute
    below its query's precision (`_xla_kernel_narrows`), `folds`
    one of few query positions `folded_attention` reads on a GPU, and `splash_mask` one whose mask
    splash's descriptor describes, formed only where splash may run, under a name that may choose it
    on a TPU (`TPU_BACKEND`), and False elsewhere."""

    queries: int
    keys: int
    heads: int
    kv_heads: int
    head_dim: int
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
    """Whether the call's bias is one the template reads as a score hook in fp32 (`attention.
    template_attention`): 4-D, one term a key `[B or 1, H or 1, 1, K]` (ALiBi's) or dense `[B or 1, H or 1,
    Q, K]`, its rows and heads the call's or one for them all (a key head's `[B, Hk, Q, K]` broadcasts to
    none of them, row 2578), of at most fp32's width."""
    dense_bias: bool
    """Whether the call's bias varies by query (`[B or 1, H or 1, Q, K]`), which the template reads a tile at
    a time (`template.Biased`)."""
    sinks: bool
    softcap: float | None
    arithmetic: bool
    narrows: bool
    folds: bool
    dropout: bool
    splash_mask: bool
    shards: int
    form: str = "fast"
    """The form the template computes in where it runs the call (`attention_route.FORMS`), as the
    run's numerics name it (`generation.numerics().forms`): the old routes compute their own arithmetic
    and take only 'fast', so an accurate call runs the template, or the reference path where the
    template does not take it."""
    rows: int = 1
    """The call's rows, every leading axis of the query's `[B, T, N, D]` (a batch, its chunks)."""
    launch: tuple[int, int, int] | None = None
    """The rows, query heads and key heads one device's launch takes on a mesh that splits them
    (`attention_parallel.launched`); None where it takes the call's own."""

    @property
    def launched(self) -> tuple[int, int, int]:
        """The rows, query heads and key heads one device's launch takes (`launch`, else the call's)."""
        return (self.rows, self.heads, self.kv_heads) if self.launch is None else self.launch

    @property
    def packed(self) -> bool:
        """Whether cuDNN runs the call's documents as its packed sequences (`cudnn_packs`): its own, bounded,
        nothing else hiding keys; a call of another sequence's documents or of unbounded ones it takes as
        their mask."""
        return self.documents is not None and cudnn_packs(
            self.documents == 'own', self.max_segments is not None,
            self.mask or self.bias or self.lengths or self.starts)

    quantized: str | None = None
    """Where a quantized model's rule owns the call's products and quantizes them
    (`attention_quantized.owner`; an adapter's or an input quantizer's interception owns its projections
    alone, never attention's products; a rule quantizing no activation leaves them whole,
    `attention_quantized.whole`), the kernel computing the rule's arithmetic: 'template', its quantized
    attention rounding the weights at each row's largest where it takes the rule and the call
    (`attention_quantized.takes`; row 4858: no sinks, no draw), else 'reference', which forms each product
    whole before Qwix quantizes it. A kernel forming its products inside a launch the rule never sees (a
    vendor's or a Pallas kernel: flash, triton, cuDNN, splash, the decode kernel) refuses such a call, a
    declared cell's and a call's own order's included (`_WHOLE_PRODUCTS`): their receipts timed kernels of
    whole products (the complexity audit's A1: a B200's cuDNN cell returned 0.5 where the rule gives about
    0.4961). jax.nn's xla attention forms its products through dot_general, which the rule quantizes as it
    does the reference path's, so it takes them where a call or a run names it. None where no rule owns
    them."""
    range_safe: bool = False
    """Whether the call asks its logits range-safe, each one its scale keeps finite never overflowing in its
    product first (`attention.range_safe`: MSA's attention, whose teacher reads the route it takes): the
    template, its query prescaled before its products, and the reference path take it; every kernel
    forming its raw products whole (flash, triton, cuDNN, splash, jax.nn's xla attention, the 'inference'
    routes) hands it on (`_RANGE_SAFE`: Q 2^127 against K -4 at width 16 has the logit -2^127, its raw
    product -2^129, train 1373's F2)."""
    separable_bias: bool = False
    """Whether the call's bias is a query's term plus a key's (`attention.SeparableBias`, FoX's) or a band of
    keys about each query (`attention.BandBias`, Inkling 2's relative one), which the template reads as its
    terms or its band, in O(S) or O(S E), and every other route writes out, `[B, H, S, S]`: not a dense bias
    (`dense_bias`), the selector keeping it on the template (`_attention_preferred`)."""
    query_sinks: bool = False
    """Whether the call's sinks are each query's own (`[B, S, H]`, projected from its input), not a head's
    (`[H]`): the template's initial state (`template.sinks`) and the portable softmax's column read them,
    and a kernel taking a head's sinks alone refuses the call (`_HEAD_SINKS`)."""

    @property
    def cell(self) -> tuple[str | None, "CallKind"]:
        """The call's cell among its selector's declared ones: the device's generation and the kind of call
        (`CallKind`), attention's (`DECLARED`) its forward and its training alike, as the kernel is chosen
        before the call is differentiated (`attention_route.attend`'s `custom_vjp`), a decode step's
        (`DECODE_DECLARED`, `decodes`) its own. A generation's, never its instruction family's: one family's
        generations part in speed against their references (kernel-templates.md §7; an A100's receipt
        declared FlashAttention-2 for every mma.sync GPU, a G4's among them, 2026-11-26 audit). A call
        outside the shapes its generation's receipts timed for its kind (`MEASURED`) is a cell of its own,
        which none declares: a receipt is evidence for the shapes it measured alone, and past them the call
        takes the template (rows 5283, 5285). Where a kind's receipts measured different routes at different
        head widths, its cell is the part of them its width lies in (`CallKind.widths`)."""
        if decodes(self):
            return device_generation(), CallKind.of(self.dtype, decode=True)
        where, kind = device_generation(), CallKind.of(self.dtype)
        parts = MEASURED.get((where, kind))
        # A kind no receipt declares on its generation (float64's) has no cell to leave.
        if parts is None:
            return where, kind
        held = next((part for part, timed in parts if timed.holds(self)), None)
        return (where, held) if held is not None else (where, kind._replace(measured=False))


class CallKind(NamedTuple):
    """A call as its declared receipts measure it (`AttentionCase.cell`): its operands' `dtype`, bf16 standing
    for both 16-bit dtypes, whose receipts timed them alike (`SIXTEEN_BIT`); whether it is a `decode` step;
    and whether it lies within the shapes its kind's receipts timed (`measured`, `MEASURED`), a call outside
    them a cell none declares; and the head widths its cell parts them to (`widths`), where they measured
    different routes at different widths (an RTX PRO 6000's 16-bit forward: cuDNN's fastest at 128 wide,
    FlashAttention-2's at 64 and 256), its receipts' own widths, else None; and whether its cell is a step
    over a key cache its receipts timed apart (`cache`: a query a row over key lengths the attention
    selector serves, its query heads too many for the folded decode, `decodes`), a part of its kind's."""

    dtype: np.dtype
    decode: bool = False
    measured: bool = True
    widths: tuple[int, ...] | None = None
    cache: bool = False

    @classmethod
    def of(cls, dtype, *, decode: bool = False) -> "CallKind":
        """The kind of a call of `dtype` within its receipts' shapes."""
        dtype = jnp.dtype(dtype)
        return cls(SIXTEEN_BIT[0] if dtype in SIXTEEN_BIT else dtype, decode)


_Need = Requirement[AttentionCase]
"""A requirement of a `AttentionCase`, the selectors' case here."""


def _flash_widest() -> int:
    """The widest heads FlashAttention's backward takes on the target: 192 on sm8x parts other than
    sm80 (FlashAttention's own `is_sm8x`), else `FLASH_MAX_HEAD_DIM`."""
    named = capability(device_generation())
    return (FLASH_MAX_BACKWARD_HEAD_DIM if named is not None and named[0] == 8 and named[1] > 0
            else FLASH_MAX_HEAD_DIM)


def _on_gpu(case: AttentionCase) -> bool:
    return generation.backend() == 'gpu'


def _flash_installed(case: AttentionCase) -> bool:
    # A step traced for an assumed GPU on a host without the wheel takes the wheel its target
    # installs: what the host lacks refuses the program it is traced into (`unlowered`), not the call.
    return flash_architectures() is not None or generation.assumption() is not None


def _flash_built(case: AttentionCase) -> bool:
    # A step traced for an assumed GPU takes the wheel its target installs, as `_flash_installed` holds.
    architectures = flash_architectures()
    return (architectures is None or generation.assumption() is not None
            or flash_built_for(device_generation(), architectures))


_ARITHMETIC = _Need('arithmetic', lambda case: not case.arithmetic,
                          "the call asks for arithmetic only the reference path computes "
                          "(`reference_only`)", row=INHERENT)
_WHOLE_PRODUCTS = _Need('quantized', lambda case: case.quantized is None,
                        "a quantized model's rule owns the call's products, which this kernel forms whole "
                        "inside its launch, past the rule (`AttentionCase.quantized`)", row=INHERENT)
_ON_GPU = _Need('backend', _on_gpu, "it runs on a GPU", row=INHERENT)
_HEAD_SINKS = _Need('query_sinks', lambda case: not case.query_sinks,
                    "it takes a head's sinks, not a query's own", row=INHERENT)
"""A kernel reading one sink a head (splash's, the decode kernel's), which refuses a call whose every query
weighs its own (`AttentionCase.query_sinks`), however named."""
_FAST = _Need('form', lambda case: case.form == "fast", "no accurate form", row=INHERENT)
_FAST_HANDOFF = _Need('form', lambda case: case.form == "fast", "no accurate form", row=INHERENT,
                      kind='handoff')

_RANGE_SAFE = _Need('range_safe', lambda case: not case.range_safe,
                    "its raw products formed whole can overflow a logit its scale keeps finite "
                    "(`AttentionCase.range_safe`)", row=INHERENT, kind='handoff')
"""A kernel forming its raw products whole hands a range-safe call on (`AttentionCase.range_safe`)."""

FLASH_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    _ON_GPU,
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
    # softmax, dP - D the sink's share of dP, takes O's rounding at 2^-8 over that share (512 times the
    # reference's error at packed rows with a window, gate-g02-judged-h100, row 2410); the template's D
    # cancels.
    _Need('sinks', lambda case: not case.sinks,
          "the call has attention sinks, whose rows FlashAttention's backward misreads where a sink holds "
          "most of the softmax", row=INHERENT),
    _ARITHMETIC,
    _Need('not_installed', _flash_installed, "dew_flash_attn is not installed", row=INHERENT),
    _Need('binary_arch', _flash_built,
                lambda case: f"the installed dew_flash_attn holds no code for {device_generation()}",
                row='roadmap: flash wheel architectures'),
)
"""FlashAttention's requirements (`flash_attention`): a GPU, bf16 or fp16 heads a multiple of 8 up to the
width its backward takes, a causal or windowed call square or over another sequence's documents (which it
aligns as FlashAttention aligns them), no arbitrary mask, block groups, key lengths, bias, softcap or sinks,
no deterministic ops, and a wheel holding code for the target."""

def cudnn_packs(own: bool, bounded: bool, hidden: bool) -> bool:
    """Whether cuDNN runs a call's packed documents as its packed sequences (`attention._cudnn_packed`): a
    call's `own` documents, `bounded` (`Coordinates.max_segments`), with nothing else hiding keys beside them
    (`hidden`: a mask, a bias, key lengths or key starts, which its sequences' padding would drop), on a GPU
    of sm90 or later (jax's `check_is_flash_attention`: "Packed layout requires a GPU with at least Hopper
    architecture"). The case's need (`CUDNN_SUPPORTS`' `documents`) and the dispatch (`_attention_kernel`)
    each ask it, so a named cuDNN, which passes the measured need, runs the mask the need would have
    priced."""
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
                "cuDNN takes key starts only as their mask, a dense bias, where the decode kernel reads "
                "each row's span of the cache alone (`decode_attention.attend`)",
                row='measured: cuDNN dense-mask bias (docs/performance.md)', kind='measured'),
    _Need('dropout', lambda case: not case.dropout,
          "the call drops attention weights, which cuDNN's fused path here does not take",
          row='roadmap: attention dropout in cuDNN'),
    _ARITHMETIC,
)
"""cuDNN's fused attention's requirements (`cudnn_attention`): a GPU of sm80 or later (cuDNN
refuses bf16 and fp16 below it: "SDPA FP16/BF16 requires SM80"), one of its two dtypes, heads it tiles, no
softcap or sinks, a window only behind the query, no documents but another sequence's aligned ones (which
it takes as their mask, `_attention_kernel`), and no block groups or key starts. They are its backward's
too, under deterministic ops as without: XLA runs cuDNN's deterministic algorithm there. Every fused kernel
runs at the query's head width, values included (`widen_value_heads`)."""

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
                "applies outside it (`triton_attention`), so a finite gradient's store can overflow; the "
                "Mosaic template takes the call once it replaces this route",
                row='ledger 1676'),
    _Need('narrow', lambda case: case.head_dim <= 64,
                lambda case: f"the heads are {case.head_dim} wide, where it measured no faster than "
                             "cuDNN",
                row='measured: tokamax Triton attention (docs/performance.md)', kind='measured'),
    _Need('head_dim', lambda case: case.head_dim >= TRITON_NARROWEST,
                lambda case: f"the heads are {case.head_dim} wide, narrower than the {TRITON_NARROWEST} it "
                             "computes right",
                row='ledger 1542'),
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
"""tokamax's Triton flash kernel's requirements (`triton_attention`): a GPU of sm80 or later, bf16 (its
fp16 dQ store a declared gap, ledger 1676), heads at least `TRITON_NARROWEST` wide and at most 64 wide
where it was measured faster (an RTX 4080's SimpleDiT-B attention 5.62 to 4.33 ms, its causal 3-layer
decoder's 1.82 to 1.24; Qwen3-0.6B's 128-wide 9.13 to 9.24), and no window, mask, block groups, bias,
sinks, softcap, documents or key lengths or starts."""

NATIVE_FLOAT16 = _Need('float16', lambda case: (case.dtype != np.dtype(np.float16)
                                                 or generation.gpu_target().float16),
                       "the TPU computes in no float16, so its Mosaic lowers no float16 load the kernel "
                       "issues (`targets.Architecture.float16`: a v5e, rows 6993, 7227)", row=INHERENT)
"""Splash's and the template's capability on a TPU: float16 only where the TPU computes in it. A capability,
so a call that names its kernel is refused too (`selection.KernelRefused`) rather than failing its compile."""

TPU_BACKEND = _Need('backend', lambda case: generation.backend() == 'tpu', "it runs on a TPU", row=INHERENT,
                    kind='measured')
"""Splash's first requirement, a TPU, which the case builder also reads before it builds splash's mask
descriptor (`AttentionCase.splash_mask`), the one fact that costs host-side work."""

TPU_SUPPORTS = (
    _FAST,
    _WHOLE_PRODUCTS,
    # Elsewhere it runs interpreted, where 'tpu' is named.
    TPU_BACKEND,
    NATIVE_FLOAT16,
    _Need('bias', lambda case: not case.bias, "splash takes no bias", row=INHERENT, kind='measured'),
    _HEAD_SINKS,
    _Need('spans_only', lambda case: not case.spans_only,
          "splash's descriptor describes no mask of the call's own data, which block groups, key validity "
          "and counted places are; a named tpu call takes them as their mask on its pallas flash kernel "
          "(`_attention_kernel`)", row='measured: the tpu path takes a call mask on its pallas flash kernel',
          kind='measured'),
    _Need('key_lengths', lambda case: not (case.lengths or case.starts),
                "splash takes key lengths and starts only as a mask it cannot describe", row=INHERENT,
                kind='measured'),
    # Named, the tpu path takes the documents' mask on its pallas flash kernel (`_attention_kernel`).
    _Need('aligned', lambda case: not case.aligned,
                "splash aligns causality to the first key, not a cache call's last",
                row='roadmap: splash over cache documents', kind='measured'),
    *(_Need(code, test, detail, row=INHERENT, kind='measured') for code, test, detail in (
        ('dtype', lambda case: case.dtype in SPLASH_DTYPES, "splash takes bf16 and fp32"),
        ('shards', lambda case: case.shards == 1,
         "an automatic sequence axis gathers the keys, and a pallas call would gather the queries back"),
        ('tiles', lambda case: (case.queries % SPLASH_LANES == 0 and case.keys % SPLASH_LANES == 0
                                and min(case.queries, case.keys) >= SPLASH_MIN_LENGTH
                                and case.splash_mask),
         "splash's blocking does not tile the lengths, or its descriptor cannot describe the mask"),
    )),
    _Need('dropout', lambda case: not case.dropout, "splash takes no probability dropout", row=INHERENT),
    _ARITHMETIC,
)
"""Splash's requirements (`tpu_attention`): a TPU, no bias, block groups or key lengths, one of its two
dtypes, lengths its blocking tiles and at least `SPLASH_MIN_LENGTH`, a mask its descriptor describes, no
documents aligned to their last keys (splash's causality aligns to the first), and no automatic
sequence axis. A call the measured ones turn down still runs when 'tpu' is named, on the pallas flash
kernel with the call's mask, interpreted off a TPU."""

VALUE_BLOCK = 64
"""The keys a CPU's fp32 probability-value product sums apart before it joins them
(`attention.weighted_values`), which jax.nn's xla attention takes in one dot: on a CPU it hands an fp32 call
over more keys to the reference path (`XLA_SUPPORTS`' 'cpu_long_sums')."""


_FITS = _Need('fits', lambda case: _dense_fits(case),
              lambda case: f"jax.nn's xla attention holds the call's scores whole, {_dense_peak(case)} bytes "
                           f"at once in a training step with its operands, past the "
                           f"{generation.device_memory()} a device holds", row='5283', kind='measured')
"""A differentiated call on jax.nn's xla attention ('xla', and 'inference''s training) fits a device's
memory (`_dense_fits`): one that does not takes the template, its temporaries growing with the tokens, not
their square (row 5283). A call naming the kernel runs it, as a step compiled ahead for a larger device
than this host's does."""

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
                       "jax.nn's attention takes its probability-value product in one fp32 dot, which "
                       "rounded a T5 encoder's 256 keys 1.56 to 1.60 times as far from float64 as torch's "
                       "CPU attention, which sums keys in blocks, as the reference path's product does "
                       "(`attention.weighted_values`, row 13655)",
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
"""jax.nn's xla attention's requirements: the generic kernel, which hands what it cannot honour to
the reference path, and refuses a call whose scores do not fit a device's memory (`_FITS`)."""


def _dense_fits(case: AttentionCase) -> bool:
    """Whether jax.nn's xla attention fits a device's memory for `case`: its training step's peak as XLA
    analyses it (`_dense_peak`) within the bytes a device holds (`generation.device_memory`); where the
    device states none (an assumed TPU), or its backend analyses no program's memory, it fits. A training
    step's, as a call's kernel is chosen before it is differentiated (`attention_route.attend`'s
    `custom_vjp`); the call's global shapes, a device's share where no sharding splits them (a split call
    fits the more)."""
    memory = generation.device_memory()
    if memory is None or _dense_bound(case) <= memory:
        return True
    peak = _dense_peak(case)
    return peak is None or peak <= memory


def _dense_bound(case: AttentionCase) -> int:
    """Bytes past any jax.nn's xla attention training step of `case` holds at once: every value its traced
    step makes, its operands and gradients among them, held together (`_dense_bound_of`). A call within its
    device's memory by it fits with no compile (a run's step compiles once: a planned run of a small dense
    model); one past it is judged by the step XLA compiles (`_dense_peak`)."""
    return _dense_bound_of(case.rows, case.queries, case.heads, case.keys, case.kv_heads, case.head_dim,
                           jnp.dtype(case.dtype).name, case.causal)


@functools.cache
def _dense_bound_of(rows: int, queries: int, heads: int, keys: int, kv_heads: int, width: int, dtype: str,
                    causal: bool) -> int:
    """`_dense_bound` of a call of these shapes, traced once a shape (`jax.make_jaxpr`, which compiles
    nothing)."""
    import jax
    from jax.core import ShapedArray

    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype)
    program = jax.make_jaxpr(_dense_step(causal))(query, key, key, query).jaxpr
    made = (var for equation in program.eqns for var in equation.outvars)
    values = [var.aval for var in (*program.invars, *made)]
    return sum(math.prod(aval.shape) * aval.dtype.itemsize for aval in values
               if isinstance(aval, ShapedArray))


def _dense_step(causal: bool):
    """jax.nn's xla attention's training step of a call: its gradients of the query, keys and values given
    the output's cotangent."""
    import jax

    def step(query, key, value, cotangent):
        def attended(*operands):
            with jax.softmax_custom_jvp(new_val=True):
                return jax.nn.dot_product_attention(*operands, is_causal=causal, implementation='xla')

        return jax.vjp(attended, query, key, value)[1](cotangent)

    return step


def _dense_peak(case: AttentionCase) -> int | None:
    """The most bytes jax.nn's xla attention holds at once in a training step of `case`, as XLA's memory
    analysis of that step, compiled as Dew compiles a program for the device the call is chosen for, states
    them (`_dense_peak_of`): its operands and the output's cotangent, the gradients it returns and the
    temporaries beside them (12 to 13 a score in fp32, its logits, weights and their cotangents); None where
    the backend analyses none."""
    import jax

    found = generation.assumption()
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.empty:
        # The context's mesh, over whose devices a program in it compiles, each holding the call whole.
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
    """`_dense_peak` of a call of these shapes, each operand `placed` whole (on the context's `mesh` where
    None), compiled once a shape, mesh and device `assumed` through Dew's compile point (`options.jit`) by
    Dew's one call of XLA's compile for its target (`compiling.xla_compiled`), offline whatever compiles
    around it (`compiling.read_offline`: a program read for its memory alone, which no device runs, so a
    prepare's compile ahead judges a call as its device run does): a device's arguments, its outputs past
    those they alias, and its temporaries (`compiled_memory`)."""
    del mesh, assumed
    import jax

    from dew.nn.kernels import options
    from dew.nn.kernels.templates import compiling
    from dew.telemetry.instrumentation import compiled_memory

    query = jax.ShapeDtypeStruct((rows, queries, heads, width), dtype, sharding=placed)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), dtype, sharding=placed)
    with compiling.read_offline():
        compiled = compiling.xla_compiled(
            options.jit(_dense_step(causal)).lower(query, key, key, query), None)
    memory = compiled_memory(compiled)
    return None if memory is None else memory.summed


def _template():
    """The attention template's module, imported where a selection reads its facts: a model importing
    attention loads none of the template's (its Mosaic and Triton machinery and the algebra it lowers)."""
    from .kernels.templates import attention

    return attention


TEMPLATE_SUPPORTS = (
    _Need('quantized', lambda case: case.quantized in (None, 'template'),
          "a quantized model's rule owns the call's products in a form the template's quantized attention "
          "does not compute (`AttentionCase.quantized`)", row=INHERENT),
    _Need('dtype', lambda case: case.dtype in _template().DTYPES and case.key_dtype == case.dtype,
          lambda case: f"the query is {case.dtype} and the keys are {case.key_dtype}, where the template "
                       "takes one dtype of fp32, bf16 and fp16 on its operands", row=INHERENT),
    NATIVE_FLOAT16,
    _Need('mask', lambda case: not case.mask,
          "the call has an arbitrary mask, which the template reads as spans and never as a mask",
          row=INHERENT),
    _Need('bias', lambda case: not case.bias or case.bias_hook,
          "the call's bias is not 4-D one term a key or a query's every key, its rows and heads the call's "
          "or one for them all, or is wider than fp32, which the template's score hook reads it in",
          row=INHERENT),
    _Need('shards', lambda case: case.shards == 1,
          "an automatic sequence axis gathers the keys, and a pallas call would gather the queries back",
          row=INHERENT),
    _Need('dropout',
          lambda case: not case.dropout or _template().drops(case.dtype), lambda case: _template().DROPS_NOT,
          row='1521'),
    _ARITHMETIC,
)
"""The attention template's requirements (`attention_route.attend`, the 'template' kernel): one dtype of fp32,
bf16 and fp16 on the queries and keys alike, no arbitrary mask and no bias, no sharded sequence axis, and the
call's default arithmetic. It takes every other call form: causality, windows, documents, key lengths and
starts, block groups, sinks, a softcap, and probability dropout off a GPU or over 16-bit operands on one
(`templates.attention.drops`). A call
on a GPU or a TPU runs it by default, where its cell's declared old route does not take the call
(`_attention_preferred`, `DECLARED`), and anywhere a call names it (`implementation='template'`, or
`generation.chosen(attention='template')`)."""


@dataclasses.dataclass(frozen=True)
class Timed:
    """The calls a kind of call's declared receipts timed (`DECLARED`): its queries and keys alike from
    `shortest` to `longest` tokens, at the head `widths` and the query heads a key head serves (`groups`),
    `causal` or full (any of each where None), windowed where `windows`, else no window; and its calls of
    packed documents `documents`: these same calls (True), none (False), or the calls those receipts timed
    (a `Timed` of their own); where a receipt timed one call alone, its `rows`, query and key `heads` and
    `dtypes` exactly (any where None). A receipt that names each call it timed states them as its `cells`
    alone, no range beside them."""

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
    """The (rows, tokens) pairs a sweep timed, queries and keys alike, exactly where given."""
    cells: tuple[tuple[int, int, int, int, int, int], ...] | None = None
    """The (rows, queries, keys, query heads, key heads, width) calls a receipt timed, exactly where given:
    a call at any other shape, each axis within the receipt's ranges, none timed. A step over a key cache's
    as the selector reads it, its query heads grouped as positions over its key heads
    (`decode_geometry.grouped_query`)."""
    lengths: bool | None = None
    """Whether its calls carried key lengths (a step over a key cache's, the grouped call keeping them alone),
    any where None: a call of the same shape without them runs another of the kernel's programs."""
    packed: bool | None = None
    """Whether its calls' documents ran as cuDNN's packed sequences (`AttentionCase.packed`), any where None:
    a call of documents cuDNN takes as their mask (another sequence's, aligned) runs a dense bias none
    timed."""

    def holds(self, case: AttentionCase) -> bool:
        """Whether `case` lies within these calls: none holds a separable bias
        (`AttentionCase.separable_bias`), which no receipt timed and every declared route would write out
        whole."""
        if case.separable_bias:
            return False
        if case.documents is not None and not isinstance(self.documents, bool):
            return self.documents.holds(case)
        # A receipt timed one device's launch: a call on a mesh at the rows and heads each device takes
        # (`AttentionCase.launched`), not the call's whole (train 1345's F5).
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
"""What FlashAttention's backward refuses beyond its forward (`FLASH_SUPPORTS`): a call whose derivative
another kernel takes (`FLASH_INFERENCE`'s, the template's) takes none of these."""

FLASH = Kernel[AttentionCase]('flash', (_RANGE_SAFE, *FLASH_SUPPORTS, *FLASH_BACKWARD), reverse_only=True)
CUDNN_NEEDS = (_RANGE_SAFE, _FAST, *CUDNN_SUPPORTS)
"""What cuDNN's attention takes, either selector's (`ATTENTION`'s, `DECODE`'s): its raw products formed
whole, the fast form's alone."""

CUDNN = Kernel[AttentionCase]('cudnn', CUDNN_NEEDS, reverse_only=True)
XLA = Kernel[AttentionCase]('xla', (_RANGE_SAFE, _FAST_HANDOFF, *XLA_SUPPORTS), generic=True)
INFERENCE = Kernel[AttentionCase]('inference', (_RANGE_SAFE, _FAST, *TEMPLATE_SUPPORTS, _Need(
    'spans_only', lambda case: not case.spans_only,
    "the call's visibility is spans alone, which a differentiated call's xla attention would build "
    "densely: the template takes it", row=INHERENT), _FITS))
"""The template for a call no derivative is taken of and xla's attention for one differentiated."""

FLASH_INFERENCE = Kernel[AttentionCase]('flash_inference', (_RANGE_SAFE, *FLASH_SUPPORTS,
                                                             *TEMPLATE_SUPPORTS))
"""FlashAttention for a call no derivative is taken of and the template for one differentiated, its forward
and derivatives the template's: where FlashAttention's forward holds check 1 and its backward does not (an
A100's, M-NA-44). Its backward's refusals (`FLASH_BACKWARD`: deterministic ops) are not its own, the
template taking every derivative (row 13535)."""


CUDNN_INFERENCE = Kernel[AttentionCase]('cudnn_inference', (*CUDNN_NEEDS, *TEMPLATE_SUPPORTS))
"""cuDNN for a call no derivative is taken of and the template for one differentiated, its forward and
derivatives the template's: where cuDNN's forward holds check 1 and measured fastest and its training does
not hold it (an RTX PRO 6000's at width 128, M-NA-39b-g4)."""


def primal_alone(kernel: str, dtype, width: int, causal: bool) -> tuple[str, str] | None:
    """The kernels a split kernel runs (`dew.nn.attention.forward_differentiable`'s `primal_alone`): one for
    a call no derivative is taken of and one for a differentiated call, its forward and derivatives that
    one's; None for every other kernel. 'inference' infers on the template where it measured faster
    (`template_infers`) and trains on xla's attention; 'flash_inference' and 'cudnn_inference' infer on
    FlashAttention and on cuDNN and train on the template."""
    if kernel == INFERENCE.name:
        return ('template' if template_infers(dtype, width, causal) else 'xla'), 'xla'
    if kernel == FLASH_INFERENCE.name:
        return 'flash', 'template'
    if kernel == CUDNN_INFERENCE.name:
        return 'cudnn', 'template'
    return None


class Receipt(NamedTuple):
    """A declared cell's receipts (`RECEIPTS`): the calls they timed (`timed`), the old route they measured
    faster than the template there (`kernel`), and their evidence."""

    timed: Timed
    kernel: Kernel[AttentionCase]
    evidence: str


_M_NA_44 = Timed(1024, 32768, (64, 128), (4,), windows=False, documents=False, heads=((32, 8),),
                 dtypes=("bfloat16",),
                 pairs=((4, 1024), (2, 2048), (2, 4096), (1, 8192), (1, 16384), (1, 32768)))
"""M-NA-44's sweep, its A100's and its GH200's exactly: its six (rows, tokens) pairs, widths 64 and 128,
32/8, causal and full."""
_FP32_STEPS = Timed(0, 1024)
_B200_GRID = tuple((rows, tokens, tokens, heads, kv_heads, width)
                   for rows, tokens in ((64, 256), (32, 512), (16, 1024), (8, 2048), (1, 32768))
                   for heads, kv_heads in ((8, 2), (16, 4), (32, 8)) for width in (64, 128, 256))
"""ET-GRID2-b200's calls from 256 tokens: 64 x 256 to 1 x 32768 at query heads 8/2, 16/4 and 32/8 and widths
64, 128 and 256, each pair of rows and tokens at every heads and width."""
_B200_MODELS = ((1, 12288, 12288, 16, 4, 256), (2, 4096, 4096, 16, 4, 256), (2, 4096, 4096, 32, 8, 128),
                (1, 16384, 16384, 32, 8, 128))
"""ET-CUDNNROWS-b200's calls timed forward and training alike, as a cell declares both: Qwen3.5-4B's full
attention at 1 x 12288 and 2 x 4096, Qwen3-8B's at 2 x 4096 and 1 x 16384 (its training et4839d's: 5.941
against the template's 11.202 ms). Qwen3.5-0.8B's 4 x 4096, its forward alone timed, is none."""
_B200 = Timed(causal=True, windows=False,
              documents=Timed(causal=True, windows=False, dtypes=("bfloat16",), packed=True,
                              cells=((1, 12288, 12288, 16, 4, 256), (4, 12288, 12288, 16, 4, 256))),
              dtypes=("bfloat16",), cells=_B200_GRID + _B200_MODELS)
"""A B200's timed calls, bf16, causal and unwindowed, each at its own shape (`Timed.cells`): ET-GRID2-b200's
(`_B200_GRID`) and ET-CUDNNROWS-b200's (`_B200_MODELS`), its packed documents ET-PACKED-b200's, Qwen3.5-4B's
16/4 at width 256 over 12288 tokens a row, one row and four. A call at any other shape, heads or dtype none
timed (row 15441)."""
_CACHE_CELLS = ((1, 4096, 64), (1, 4096, 128), (1, 32768, 64), (1, 32768, 128), (8, 4096, 64), (8, 4096, 128))
"""The cells of M-NA-119b's and M-NA-38's steps over a full bf16 key cache where cuDNN's whole call measured
more than 15% faster than the default route's on every GPU timed, the margin past which a reference holds a
cell on its own timing: one and eight rows over 4096 keys, one row over 32768, widths 64 and 128."""


def _cache_steps(*cells: tuple[int, int, int]) -> Timed:
    """A step over a full key cache at `cells` (rows, keys, width): one bf16 query a row over its key lengths,
    32 query heads over 8, no causality, window or documents, as M-NA-119b and M-NA-38 timed them, read as the
    selector reads it, its query heads four positions over its 8 key heads (`Timed.cells`). A call of that
    shape without key lengths (a cross-attention of four queries) is none of them (`Timed.lengths`)."""
    return Timed(causal=False, windows=False, documents=False, dtypes=("bfloat16",), lengths=True,
                 cells=tuple((rows, 4, keys, 8, 8, width) for rows, keys, width in cells))


_CACHE_KIND = CallKind.of(jnp.bfloat16)._replace(cache=True)
"""A bf16 step over a key cache, its cells its receipts' (`CallKind.cache`)."""
_G4_FLASH = Timed(4096, 8192, (64, 256), (4,), windows=False, documents=False, heads=((32, 8),),
                  dtypes=("bfloat16",), pairs=((1, 4096), (2, 8192)))
"""M-NA-39b-g4's grid at widths 64 and 256, an RTX PRO 6000's exactly: 1 x 4096 and 2 x 8192, 32 query
heads over 8, causal and full."""
_G4_CUDNN = dataclasses.replace(_G4_FLASH, widths=(128,))
"""M-NA-39b-g4's grid at width 128."""
_G4_PARTS = {timed: CallKind.of(jnp.bfloat16)._replace(widths=timed.widths)
             for timed in (_G4_FLASH, _G4_CUDNN)}
"""An RTX PRO 6000's 16-bit kinds, parted by width (`CallKind.widths`)."""

RECEIPTS: dict[tuple[str | None, CallKind], Receipt] = {
    ('sm90', CallKind.of(jnp.bfloat16)): Receipt(_M_NA_44, FLASH, (
        "FlashAttention-3 measured faster than the Mosaic template on an H100 (llama-d128 bf16, 2 x 4096, "
        "32 query heads over 8 key heads, CUPTI on an exclusive node): forward 0.588 against 0.761 ms "
        "causal and 1.094 against 1.296 full, training forward and backward 2.53 against 11.45 causal and "
        "4.49 against 16.48 full (receipts DERIVED-benchx-h100, BWDSTAGES-h100); a training step's "
        "attention at Qwen3-8B's widths, 2 x 4096 bf16, 2.44 against 11.38 ms causal and 4.26 against 15.61 "
        "full (CELLS-h100)")),
    ('sm90', CallKind.of(jnp.float32)): Receipt(_FP32_STEPS, INFERENCE, (
        "jax.nn's xla attention measured faster than the template's fp32 route on an H100 for a training "
        "step's attention at Qwen3-8B's widths, 1 x 1024 fp32, 2.08 against 26.36 ms causal and 2.19 "
        "against 46.21 full (CELLS-h100); the template's fp32 forward as bf16 parts faster than xla's for a "
        "call no derivative is taken of where `template_infers` (M-ET-16, W18-gh200-1)")),
    ('sm100', CallKind.of(jnp.bfloat16)): Receipt(_B200, CUDNN, (
        "cuDNN's fused attention measured faster than the template on a B200 at every shape timed: "
        "ET-GRID2-b200 (CUPTI, the template's round 0 against cuDNN's five), causal bf16 forwards and "
        "training steps at 128 to 32768 tokens, widths 64, 128 and 256, heads 8/2, 16/4 and 32/8: cuDNN "
        "faster at all 105 cells, by 1.85 times or more from 256 tokens (the template's training 9.15 times "
        "at 1 x 32768 8/2 d128). Three cells are no timed win: the training at 1 x 32768 32/8 d128, 16/4 "
        "d256 and 32/8 d256, template: did not complete there (row 5671's barrier race, since fixed): cuDNN "
        "the one measured route at them, a paired native re-time pending. Earlier, five rounds each "
        "(ET-CUDNNROWS-b200 against -rung, -att4b and -20261112-fix): Qwen 3.5-4B's full attention, 16 "
        "query heads over 4 of 256, causal bf16, at 1 x 12288 its forward 0.838 against 5.015 ms and a "
        "training step's attention 4.504 against 28.60 (the template's Triton backward, 30.33 its Mosaic "
        "one), at 2 x 4096 0.218 against 1.251 and 1.204 against 6.913; Qwen 3.5-0.8B's, 8 over 2, 4 x "
        "4096, its forward 0.238 against 1.163; Qwen3-8B's, 32 over 8 of 128, 2 x 4096, 0.284 against 0.911 "
        "and 1.136 against 7.626, and 1 x 16384 its forward 1.411 against 4.212. A call of packed documents "
        "runs cuDNN's packed sequences (`attention._cudnn_packed`), faster than the template at every cell "
        "timed: ET-PACKED-b200, Qwen3.5-4B's decision call, 16/4 d256 causal bf16, 12288 tokens a row "
        "(CUPTI, four rounds or five), one document a row its training 5.071 against 30.033 ms at one row "
        "and 19.222 against 116.469 at four, its forward 1.197 against 5.613 and 3.115 against 19.837; "
        "twelve documents a row its training 1.510 against 4.841 and 5.133 against 16.909, its forward "
        "0.249 against 1.035 and 0.724 against 3.338; its backward's workspace B·H·S²·4 bytes, 9.59 GiB a "
        "row's call (temp 38.35 GiB at four rows, plain cuDNN's 2.26), the whole 4B step's peak 95.3 GiB "
        "against the template's 61.4 at four rows (LF-STEP85-b200); rows 4839 and 5368 retire it")),
    ('sm80', CallKind.of(jnp.bfloat16)): Receipt(_M_NA_44, FLASH_INFERENCE, (
        "FlashAttention-2 measured faster than the template on an A100 (CELLS-a100: a training step's "
        "attention at Qwen3-8B's widths, 2 x 4096 bf16, 5.74 against 14.96 ms causal and 9.87 against 25.74 "
        "full, CUPTI, 11 interleaved rounds); at that shape its forward holds check 1 and faster (1.15 to "
        "1.64 times), its backward does not (dK's RMS 1.74 to 1.78 times the reference's error, causal dV's "
        "1.537, past 1.5; M-NA-44-a100-s4096), so a differentiated call trains on the template, 1.59 to "
        "2.39 times FlashAttention's time (row 13288)")),
    ('sm80', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS), CUDNN_INFERENCE, (
        "cuDNN's whole call measured faster than the default route (the attention template's split walk and "
        "merge) on an A100 at every step over a full bf16 key cache timed but two, 32 query heads over 8, "
        "check 1 over 8 draws for every arm, five CUPTI turns (M-NA-119b-a100 at d53cf0504): template "
        "against cuDNN, us, one row over 4096 keys 35.17 against 17.31 at width 64 and 44.38 against 25.06 "
        "at 128, over 32768 102.82 against 67.01 and 175.36 against 130.69, eight rows over 4096 97.60 "
        "against 68.58 and 181.79 against 107.78 (1.34 to 2.03 times); at eight rows over 32768 the template "
        "within 3.3% at width 128 (875.71 against 848.00) and 11.6% at 64, left to it (within 15%)")),
    ('sm90', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS, (8, 32768, 64)), CUDNN_INFERENCE, (
        "cuDNN's whole call measured faster than the default route on an H100 at every step over a full bf16 "
        "key cache timed but one, 32 query heads over 8 (M-NA-119b-gh200 at d53cf0504): template against "
        "cuDNN, us, one row over 4096 keys 20.22 against 9.66 at width 64 and 23.17 against 11.52 at 128, "
        "over 32768 52.74 against 26.21 and 84.93 against 44.74, eight rows over 4096 42.53 against 26.43 "
        "and 57.47 against 45.79, over 32768 at width 64 220.32 against 149.47 (1.26 to 2.09 times); at "
        "eight rows over 32768 at width 128 within 13.2% (329.25 against 290.95), left to the template")),
    ('sm120', _CACHE_KIND): Receipt(_cache_steps(*_CACHE_CELLS), CUDNN_INFERENCE, (
        "cuDNN's whole call measured faster than the default route on an RTX PRO 6000 at every step over a "
        "full bf16 key cache timed but two, 32 query heads over 8, check 1 over 8 draws for every arm "
        "(M-NA-38-g4 at 3a0aa0967c): template against cuDNN, us, one row over 4096 keys 19.7 against 7.3 at "
        "width 64 and 31.2 against 10.8 at 128, over 32768 50.5 against 16.5 and 76.3 against 35.8, eight "
        "rows over 4096 36.2 against 16.5 and 57.0 against 39.2 (1.45 to 3.06 times); at eight rows over "
        "32768 within 5.7% at width 64 and 2.5% at 128, left to the template")),
    ('sm80', CallKind.of(jnp.float32)): Receipt(_FP32_STEPS, XLA, (
        "jax.nn's xla attention measured faster than the template's fp32 route on an A100 at Qwen3-8B's "
        "widths (32/8 heads x 128, CUPTI medians, one warm process, W76-a100, M-ET-28): a training step's "
        "attention 5.94 against 226.4 ms at 1 x 1024 causal and 6.00 against 373.0 full, 102.3 against "
        "3002.7 at 1 x 4096 causal and 101.6 against 5832.6 full; its forward 3.13 against 8.26 ms at 1 x "
        "1024 causal and 48.9 against 110.3 at 1 x 4096")),
    ('sm120', _G4_PARTS[_G4_FLASH]): Receipt(_G4_FLASH, FLASH_INFERENCE, (
        "FlashAttention-2's forward, holding check 1, measured fastest of the qualified forwards on an RTX "
        "PRO 6000 (G4) at widths 64 and 256 (M-NA-39b-g4, main 3a0aa0967c; check 1, its 8-seed stage and 40 "
        "draws; CUPTI, each the median of a step's launches over five samples in each of five rounds), "
        "against the template's and cuDNN's where it ran: 1 x 4096 d64 full 422.1 against 544.5 us, d256 "
        "causal 899.0 against 1756.5 and 1846.0, full 1559.3 against 2978.7 and 3348.3; 2 x 8192 d64 causal "
        "1545.8 against 1792.3 and 1674.5, full 2783.0 against 3916.2 and 3074.2, d256 causal 6369.5 against "
        "12438.3 and 13670.6, full 12533.9 against 23683.4 and 26273.3; 1 x 4096 d64 causal 271.4 against "
        "311.0, retained from M-NA-35-prefillb-g4, whose float64 check was sampled, not check 1's. Its "
        "training step fails check 1 at the seven cells run (dK's RMS 1.74 to 1.78 times the reference's), "
        "as do cuDNN's at width 64 and xla's where it plans within 40 GiB; cuDNN's does not compile at width "
        "256. The template's training holds check 1 at all seven, its qualified timing at width 64 alone "
        "(2528.3, 19802.6 and 10068.0 us); at width 256 no arm's training holds a qualified timing "
        "(FlashAttention-2's and xla's were timed and failed check 1, the template's passed it untimed): a "
        "differentiated call trains on the template, the default, not a timed route there")),
    ('sm120', _G4_PARTS[_G4_CUDNN]): Receipt(_G4_CUDNN, CUDNN_INFERENCE, (
        "cuDNN's forward, holding check 1, measured fastest of the qualified forwards on an RTX PRO 6000 "
        "(G4) at width 128 (M-NA-39b-g4, as above), its median against FlashAttention-2's and the "
        "template's: 1 x 4096 causal 474.9 against 485.5 and 534.3 us, full 861.2 against 880.9 and 992.9; 2 "
        "x 8192 causal 3127.8 against 3199.4 and 3740.6, full 5835.3 against 5982.8 and 7252.3. Its five "
        "rounds' medians lie apart from FlashAttention-2's at 2 x 8192 (its slowest 3130.6 and 5837.2 "
        "against their fastest 3198.6 and 5973.8) and overlap them at 1 x 4096 (474.2 to 503.6 against 484.8 "
        "to 516.6, 810.3 to 866.0 against 829.6 to 884.3), the medians there deciding, as the A100's 0.7% "
        "did (its median time 0.9753 to 0.9781 of FlashAttention-2's, 2.2 to 2.5% less, at the four). Its "
        "training fails check 1 at all four (dK 1.74 to 1.78 times the reference's error), as "
        "FlashAttention-2's does, which takes nothing from its forward; the template's holds it, its step "
        "3191.1, 5845.1, 23957.3 and 45738.4 us, so a differentiated call trains on the template")),
}
"""Attention's receipts, by (device generation, kind of call) (`AttentionCase.cell`): the shapes each
generation's receipts timed for a kind of call, exactly, and the old route they measured faster than the
template there (`DECLARED`, `MEASURED`, both read off these). A call's kind is its dtype's, 16-bit or fp32:
its kernel is chosen before the call is differentiated (`attention_route.attend`'s `custom_vjp`), so its
forward and its training run one kernel, and the receipts cover both.
A call outside a cell's timed shapes is a cell none declares (`AttentionCase.cell`), which takes the
template. On a B200 a 16-bit call's: from 256
to 32768 tokens at widths 64, 128 and 256, four query heads a key head (8/2, 16/4 and 32/8 timed), causal and
unwindowed, cuDNN against the template's forward and training step (`DECLARED`); a full or windowed call
none timed; 128 tokens waits for the grid's other rounds, its margins 1.09 to 1.60 against five-round
receipts' spread of up to 1.33. Its calls of packed documents those of 12288 tokens, 16/4 at width 256,
causal (Qwen3.5-4B's decision row), the one shape their receipt timed.
On an A100 a bf16 call's: 1024 to 32768 tokens (4 x 1024, 2 x 2048, 2 x 4096, 1 x 8192, 1 x 16384,
1 x 32768), widths 64 and 128, 32 query heads over 8, causal and full, unwindowed and of no documents
(M-NA-44-a100 at c0a4b1ce7, check 1 over 40 draws and five interleaved rounds): FlashAttention-2's forward
holds check 1 at every one and runs 1.007 to 1.70 times faster than the template's, and its training fails
it at every one (dK 1.73 to 1.79 times the reference's error, dV to 1.65 where causal, against 1.5), so
the cell's kernel infers on FlashAttention-2 and trains on the template ('flash_inference').
On an H100 a bf16 call's: the A100's six pairs, widths 64 and 128, 32 query heads over 8, causal and full,
unwindowed and of no documents (M-NA-44-gh200 at c0a4b1ce7, check 1 over 40 draws and five interleaved
rounds): FlashAttention-3's forward and training step hold check 1 at every one and run 1.17 to 1.96 times
faster than the template's (1.17 to 1.68 the forward, 1.31 to 1.78 the step).
On an H100 and an A100 an fp32 call's: up to 1024 tokens, a training step's attention at Qwen3-8B's widths,
1 x 1024 (CELLS-h100, CELLS-a100).
On an RTX PRO 6000 a bf16 call's: 1 x 4096 and 2 x 8192, widths 64, 128 and 256, 32 query heads over 8,
causal and full (M-NA-39b-g4, its 1 x 4096 d64 causal call retained from M-NA-35-prefillb-g4's sampled
check), parted by width (`CallKind.widths`): the fastest qualified forward infers, FlashAttention-2's at 64
and 256 wide (its time 0.512 to 0.873 of the template's), cuDNN's at 128 (its median time 0.9753 to 0.9781 of
FlashAttention-2's, 2.2 to 2.5% less); every reference's training fails check 1, does not compile or plans
past 40 GiB at every cell run, the template's holds it, so a differentiated call trains on the template
('flash_inference', 'cudnn_inference'), its training's qualified timing at 64 and 128 wide, by default at
256, where no arm's training holds a qualified timing.
On an A100, an H100 and an RTX PRO 6000 a bf16 step over a full key cache's, a query a row, 32 query heads
over 8 (`CallKind.cache`): cuDNN's whole call infers where it measured more than 15% faster than the default
route (`_CACHE_CELLS`; M-NA-119b, M-NA-38), the template where it measured within 15% (a whole model's step,
its fusions counted, decides those) and wherever none timed."""

DECLARED = {cell: (receipt.kernel, receipt.evidence) for cell, receipt in RECEIPTS.items()}
"""Attention's declared cells (`Op.declared`), by (device generation, kind of call)
(`AttentionCase.cell`): where an old route measured faster than the template, the old route and its receipt.
Every other call takes the template (`_attention_preferred`). Nothing is ranked at runtime: the
list shrinks as the template wins."""

def _parts(receipts: Mapping[tuple[str | None, CallKind], Receipt]
           ) -> dict[tuple[str | None, CallKind], tuple[tuple[CallKind, Timed], ...]]:
    """`receipts`' timed shapes by generation and kind of call, each part of them (`CallKind.widths`) with
    the cell it declares."""
    parts: dict[tuple[str | None, CallKind], tuple[tuple[CallKind, Timed], ...]] = {}
    for (where, kind), receipt in receipts.items():
        base = (where, kind._replace(widths=None, cache=False))
        parts[base] = (*parts.get(base, ()), (kind, receipt.timed))
    return parts


MEASURED = _parts(RECEIPTS)
"""The shapes each kind's receipts timed by generation (`RECEIPTS`), each part of them its own cell's
(`CallKind.widths`); a call outside them is a cell none declares (`AttentionCase.cell`), which takes the
template."""


def template_infers(dtype, width: int, causal: bool) -> bool:
    """Whether the template's forward measured faster than xla's attention for a call of `dtype` no
    derivative is taken of, `width` wide, where its kernel is 'inference'. An fp32 call's (its operands as
    bf16 parts): at width 64 everywhere (0.22 to 0.55 of xla's time, 8192
    causal 3.54 against 16.47 ms) and causal at 128 (0.57 to 0.80), at an RMS error from float64 30 to 60
    times xla's lower; not at 128 full (1.19 to 1.37 of xla's, one consumer of 64 columns, its QK products'
    parts run twice), nor at widths unmeasured (M-ET-16, W18-gh200-1, GH200, CUPTI median of 7, 2048 and
    8192 tokens), at the default precision alone: above it the Mosaic mainloop refuses an fp32 call's parts
    (`MosaicForward.refusal`, its products' sums unpromoted) and the template's forward is the Pallas-Triton
    one's, never measured against xla's, whose kernels state no cost Dew's FLOP count reads (a decoder's
    step recomputed whole on an H100 counted 8 unsized calls of it, test_decoder_remat, main 829caf4ff). A
    16-bit call's, which takes 'inference' for its dense bias alone (`_attention_preferred`): everywhere."""
    if jnp.dtype(dtype) != jnp.float32:
        return True
    return (width == 64 or (width == 128 and causal)) and asks_default_precision(None, configured=True)


def _attention_preferred(case: AttentionCase) -> str:
    """The kernel `case` runs where its cell declares no old route that takes it (`DECLARED`): the template
    on every GPU, which hands a call it does not take to the next kernel by legality; splash on a TPU, until
    a receipt (CELLS-v5e) measures the template there (theme A10); xla on a CPU, which has no instruction
    family. A bias that varies by query (`AttentionCase.dense_bias`) trains on the template where it is
    causal on warpgroup MMA alone, and elsewhere infers on it and trains on xla's attention ('inference')
    where that fits a device (`_FITS`), else on the template too:
    the template's forward took 0.32 to 0.72 of xla's time on an H100 and 0.47 to 1.04 on an A100 in 22 to
    73% less memory, a table every row shares or one a row, causal and full; its training step 0.62 to 0.96
    causal on an H100, but 1.07 to 1.48 full there and 1.12 to 2.23 on an A100 (M-DD-8, W55-gh200 and
    W57-a100: bf16, 32/8 heads x 128, 2048 and 8192 tokens, B 1 and 4). An accurate call trains on the
    template whatever its bias, as 'inference' takes the fast form alone (xla's attention computes no
    other). A call only spans express (`AttentionCase.spans_only`: block groups, key validity, runs or counted
    places) runs the template on a GPU and a TPU, which alone reads them as spans: every fused kernel there
    refuses it and the reference path builds its dense mask, `[B, 1, S, S]` (rows 1495, 1953); on a CPU it
    runs as any call there does, jax.nn's xla attention over the dense mask they mean (`visibility_mask`)
    where its scores fit, else the template (a forked decision row's call took the template's plain-JAX
    mainloop, and a run recorded fast its accurate route, once its forks' runs reached the call). A call
    whose products a quantized model's rule owns runs the kernel that computes the rule's arithmetic
    (`AttentionCase.quantized`), which every kernel forming its products whole refuses, a declared cell's
    included. A separable bias (`AttentionCase.separable_bias`, FoX's) runs the template on every backend,
    which alone holds its two terms, not the `[B, H, S, S]` bias every other route writes out; a call of
    each query's own sinks (`AttentionCase.query_sinks`) runs it on a GPU and a TPU, whose initial state
    holds them as it streams, where splash and the decode kernel take a head's alone and the reference path
    forms the scores whole (row 13108)."""
    backend = generation.backend()
    if case.quantized is not None:
        return case.quantized
    if case.separable_bias or ((case.spans_only or case.query_sinks) and backend in ('gpu', 'tpu')):
        return 'template'
    if (backend == 'gpu' and case.dense_bias and case.form == "fast"
            and not (case.causal and generation.gpu_target().architecture.wgmma)):
        # Its training xla's attention, where that fits (`_FITS`).
        return 'inference' if _dense_fits(case) else 'template'
    if backend not in ('gpu', 'tpu'):
        # jax.nn's xla attention, the faster on a CPU (a training step's time 0.3 to 0.7 of the template's
        # plain-JAX mainloop's at 4 x 256 x 4 x 32, 1 x 512 x 4 x 64, 2 x 1024 x 8 x 64 and 1 x 4096 x 8 x 64,
        # 1.1 at 1 x 2048 x 3 x 32, et-cpuattn; row 4826 makes the mainloop competitive), where its scores
        # fit (`_dense_fits`); else the template, whose temporaries grow with the tokens, not their square:
        # the reference path after xla in the order holds them whole too.
        return 'xla' if _dense_fits(case) else 'template'
    return {'gpu': 'template', 'tpu': 'tpu'}.get(backend, 'xla')


def unlowered(kernel: str) -> str | None:
    """Why this host cannot lower the target's `kernel` for a GPU a step is traced for on it, None where it
    lowers it: FlashAttention where its call lowers for no GPU here (`flash_lowered`: its wheel holds no code
    for the target); cuDNN's where this host loads no cuDNN, without which its call traces nothing ("cuDNN
    not found", a CPU environment's host), or where the program is compiled for any GPU of the generation
    (`generation.Assumption.portable`), as a cuDNN plan compiled with no device holds to its GPU's model
    alone: one compiled for a canonical sm90 failed on a GH200 ("CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR:
    cudnnFinalize Descriptor Failed", FS-CANONICAL-CUDNN-gh200), one compiled for that GH200's own topology
    ran there exactly (FS-DEVICELESS-C3B-gh200). The call is refused, not lowered as another kernel: a step
    compiled ahead with XLA's attention in its place was not the GPU's program (an H100's ran XLA's attention,
    its fp32 scores 4.3 GB the run's step never holds, row 3792; every CPU's compile ahead did, row 4616).
    Dew's own Pallas kernels and tokamax's Triton kernel (`generation.assumed`'s cross-compile) lower for
    the target on any host; on its own GPU every kernel does."""
    if gpu_placed():
        return None
    if kernel == 'flash' and not flash_lowered():
        return "FlashAttention's wheel here holds no code for the target"
    found = generation.assumption()
    if kernel != 'cudnn' or found is None:
        return None
    if found.portable:
        return (f"a cuDNN plan compiled with no device holds to its GPU's model alone, and this program is "
                f"compiled for any {found.generation}: compile it for the run host's own GPUs "
                "(`dew.training.ahead.host_gpus`)")
    # The CUDA plugin's cuDNN as the one probe reads it, which keys a compile's state too
    # (`_cache.cuda_libraries`: None where the library does not load, read once a GPU's devices are made).
    loaded = dict(_cache.cuda_libraries()).get("cudnn") is not None
    return None if loaded else "this host loads no cuDNN library"


ATTENTION = Op[AttentionCase](Choice.ATTENTION, (
    FLASH,
    Kernel[AttentionCase]('triton', (_RANGE_SAFE, *TRITON_SUPPORTS), reverse_only=True),
    CUDNN,
    Kernel[AttentionCase]('tpu', (_RANGE_SAFE, *TPU_SUPPORTS), reverse_only=True),
    XLA,
    Kernel[AttentionCase]('reference', (), generic=True),
    Kernel[AttentionCase]('template', TEMPLATE_SUPPORTS),
    INFERENCE,
    FLASH_INFERENCE,
    CUDNN_INFERENCE,
), _attention_preferred, unlowered, DECLARED)
"""Attention's selector: a declared cell's old route where it takes the call (`DECLARED`), else the call's
kernel (`_attention_preferred`: the template on a GPU or a TPU, xla on a CPU), then flash, triton, cuDNN,
splash, xla and the reference path, the first that takes the call. The old routes take only the fast
form (`AttentionCase.form`): an accurate call runs the template, or the reference path on a CPU; a
decode call keeps its own kernels whatever the form (`DECODE`). The template comes last, after the
reference path, which takes every call, so it runs where the preference names it or a call names it; and
'inference' after it, the template for a call no derivative is taken of and xla's attention for one
differentiated (`dew.nn.attention.forward_differentiable`'s `primal_alone`), where a cell declares it or
a dense bias's preference names it; 'flash_inference' and 'cudnn_inference' last, FlashAttention or cuDNN
for a call no derivative is taken of and the template for one differentiated, where a cell declares it
(`primal_alone`)."""



def _decode_preferred(case: AttentionCase) -> str:
    """The kernel a decode call runs: on a GPU the hand-written decode kernel (`decode_attention`, the
    default by policy: the template's decode measured mixed against it, M-DD-10's 0.540 to 1.750 times over
    GH200 dense cells, and M-NA-34 times the priced planner's), which hands a call it does not take to the
    next kernel by legality, a declared cell's old route first (`DECODE_DECLARED`); xla elsewhere; the
    kernel computing a quantized model's rule where the rule owns the call's products, as attention's
    (`AttentionCase.quantized`); the template for a call of each query's own sinks."""
    if case.quantized is not None:
        return case.quantized
    if generation.backend() != 'gpu':
        return 'xla'
    # Each query's own sinks, which the decode kernel takes a head's of alone: the template's initial state
    # (`_attention_preferred`'s, row 13108).
    return 'template' if case.query_sinks else 'decode'


_FP32_DECODE = ("jax.nn's xla attention measured faster than the decode kernel and the attention template's "
                "decode at every fp32 decode shape timed, its products IEEE fp32 as theirs (`highest`; wall "
                "a step over 50 steps in one loop, interleaved rounds, 1 to 128 rows over 4096 and 32768 "
                "keys, 32 or 16 query heads over 8, 128 or 64 wide): {}")
DECODE_XLA = XLA
"""A decode step's xla attention (the folded attention, `folded_attention`): attention's xla kernel (`XLA`),
its needs its own, so a range-safe step is handed on as a whole call is (`_RANGE_SAFE`: its unscaled
products formed first read a query of `2^127` against a key of 4 as infinity; train 1440's review)."""

DECODE_DECLARED: dict[tuple[str | None, CallKind], tuple[Kernel[AttentionCase], str]] = {
    ('sm80', CallKind.of(jnp.float32, decode=True)): (DECODE_XLA, _FP32_DECODE.format(
        "on an A100 2.63 to 3.64 times the decode kernel's speed, 51.2 against 140.5 us at one row over "
        "4096 keys (ET-DFP32B-a100), and 25 to 161 times the template's, 52.5 against 5215.5 us there "
        "(ET-4312-a100)")),
    ('sm90', CallKind.of(jnp.float32, decode=True)): (DECODE_XLA, _FP32_DECODE.format(
        "on an H100 2.75 to 3.60 times the decode kernel's speed, 23.8 against 72.4 us at one row over "
        "4096 keys (ET-DFP32B-h100), and 31 to 250 times the template's, 23.6 against 3669.2 us there "
        "(ET-4312-h100)")),
}
"""The decode selector's declared cells (`Op.declared`), by (device generation, kind of call), each an old
route measured faster than the decode kernel at every shape a receipt timed on the generation, and that
receipt. cuDNN declares none: faster at most 16-bit rows, it measured slower at some on each generation timed
(an A100's 8 rows over 32768 keys, 756 against 734 us, ET-DCELL-a100; an H100 PCIe's one row over 4096, 40.5
to 65 against 35.6, ET-DFP32-h100-pcie)."""


DECODE = Op[AttentionCase](Choice.DECODE, (
    Kernel[AttentionCase]('decode', (_FAST, _WHOLE_PRODUCTS, _HEAD_SINKS, *decode_attention.SUPPORTS)),
    Kernel[AttentionCase]('cudnn', (*CUDNN_NEEDS, decode_attention.PRODUCTS), reverse_only=True),
    DECODE_XLA,
    Kernel[AttentionCase]('template', (*TEMPLATE_SUPPORTS, decode_attention.PRODUCTS)),
    Kernel[AttentionCase]('reference', (), generic=True),
), _decode_preferred, unlowered, DECODE_DECLARED)
"""The selector of a call of few query positions over key lengths (`decodes`): the decode kernel
(`decode_attention.attend`), cuDNN and the folded xla attention (`folded_attention`), a declared cell's
kernel first (`DECODE_DECLARED`), each fused kernel only where it computes the run's declared products
(`decode_attention.PRODUCTS`), the fast form's alone (`_FAST`: a run's accurate numerics, the 2026-11-26
audit found, ran them anyway); the attention template's decode (`attention_decode.attend`, through
`attention_route.attend`) where a call or a run's context names it (`generation.chosen(decode='template')`),
the decode kernel the default until a like-for-like receipt ranks them (M-DD-10 mixed, M-NA-34 pending), and
ahead of the reference path,
whose scores are whole, where every kernel before it refuses the call."""


def keeps_reference_rows(kernel: str, *, masked: bool, filled: bool, sunk: bool, biased: bool) -> bool:
    """Whether every arm of the attention kernel named `kernel`, its forward and its derivatives, reads each
    row of a call as the call's reference path does (`reference_attention`): a row of no mass (its every
    logit -inf) NaN where that reads it NaN and zero where it excludes it (row 14116), for a call that hides
    keys (`masked`), fills them (`filled`, `mask_fill`), has sinks (`sunk`) or a bias or score hook that can
    put -inf on a row's every key (`biased`). The reference path for every call. No other for a fill or
    sinks: a -inf fill's template call is its masked walk, whose row of no mass that sees a key reads zero,
    and a sink's state is its own, its row of no mass zero where the reference's softmax over a -inf sink
    reads NaN. The template for every other call (its spans' exclusion, `KeySpans.excluded`); every kernel
    for a call neither masked nor biased, whose finite logits leave no row of no mass; xla's attention and
    the inference route (the template's forward, xla's derivatives) for an unmasked call, jax.nn's softmax
    op for op, whose finite masked floor reads a row that sees no key as its keys' mean; FlashAttention and
    cuDNN for an unbiased call, which read a row of no mass zero as the reference's excluded rows read the
    rows that see no key. Its rows are the logits -inf as written (a bias, a fill, a hidden key): finite
    products that overflow are a range each kernel answers its own way (the template's prescaled products
    keep finite what the reference's overflow). The one statement a rewrite onto a kernel reads
    (`dew.algebra.recognize`)."""
    if kernel == 'reference':
        return True
    if filled or sunk:
        return False
    if kernel == 'template' or not (masked or biased):
        return True
    if kernel in ('xla', 'inference'):
        return not masked
    return kernel in ('flash', 'flash_inference', 'cudnn', 'cudnn_inference') and not biased


def reverse_only(kernel: str) -> bool:
    """Whether the attention kernel named `kernel`, either selector's (`ATTENTION`, `DECODE`), defines its
    reverse-mode derivative alone (`Kernel.reverse_only`)."""
    return any(each.reverse_only for op in (ATTENTION, DECODE) for each in op.kernels if each.name == kernel)


def decodes(case: AttentionCase) -> bool:
    """Whether a call is the decode selector's (`DECODE`): a few query positions over key lengths, with
    no mask, key validity, bias, causality, window, documents or dropout. Plain, they are the keys' own
    heads, which the folded attention reads (`decode_geometry.folds`) and differentiates; with sinks or a
    softcap, which the decode kernel applies itself, any query heads that group over the key heads on a GPU,
    which the reference path differentiates."""
    if case.dropout or not (case.lengths and case.queries <= decode_attention.QUERIES
            and not (case.mask or case.spans_only or case.bias or case.causal) and case.window is None
            and case.documents is None):
        return False
    if case.sinks or case.softcap is not None:
        return generation.backend() == 'gpu' and case.heads % case.kv_heads == 0
    return case.folds and case.heads == case.kv_heads
