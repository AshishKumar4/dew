"""The attention template as a production route (`dew.nn.attention`'s `implementation='template'`): `attend`,
the template's forward and backward differentiated at every order (`generation.linear_tangent`), on the
mainloops the process's calls run on.

On a CUDA GPU of sm80 or later (`attention.on_gpu`), the forward and the
backward run on the Mosaic template, Mosaic GPU's mainloop, where it runs the call on the device
(`attention_mosaic.forward_declined`, `attention_mosaic.backward_declined` none: its family has a bundle
there, the call is one it takes and a config fits), else by legality on the Pallas-Triton mainloop
(`attention_triton`, which walks no call's runs, `attention_triton.refused`). Everywhere else, or where
neither takes the call, both run the plain-JAX mainloop (`attention_portable`). Every mainloop's training
forward gives the same residuals, so the backward runs on whichever takes it by legality (a 16-bit call's fp16
backward on Triton's, which Mosaic's bf16 backward does not take). The route takes score hooks and the initial
state. The caller applies an output hook past the kernel, because the template's backward takes the output
before it (`templates/attention.py`'s `gradients`). """

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import zero_from_primal

from dew import _facts
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import contracted, straight_through, with_gradients_formed
from dew.nn.float_bits import binade_of
from dew.nn.kernels import generation, selection, tuning
from dew.nn.kernels.templates.attention import (
    ACCURATE,
    BLOCK,
    NATURAL,
    REFERENCE_PRECISION,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Split,
    floating_params,
    on_gpu,
    output_hooked_rows,
    output_split,
    prescaled,
    prologued,
    prologues_taken,
    reference,
    shifted,
    takes_output_residuals,
    walked_initial,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.precision import configured_precision, float32_einsum, two_product
from dew.nn.residuals import REMATTED, Residual

if TYPE_CHECKING:
    from dew.nn.kernels.templates import attention_algebra as algebra


def _plain():
    """The plain-JAX mainloop's config (`attention_portable.Tiles`) and module, imported only when the
    portable fallback runs."""
    from dew.nn.kernels.templates import attention_portable

    return attention_portable, attention_portable.Tiles(BLOCK, BLOCK, BLOCK)



Residuals = tuple[jax.Array, jax.Array, jax.Array, Split]
"""A training forward's residuals, which both backwards read: each query's running maximum and denominator
`[B, H, Q]`, its anchor key `[B, H, Q]` and its split sums (`Split`)."""


FORMS = ("fast", "accurate")
"""The template's forms (kernel-templates.md §1, testing.md): the default, fast (the base-2 fold and
FlashAttention's arithmetic, `NATURAL`, `ACCURATE`), and the accurate form one option away (natural logits and
the accurate products), which a run's numerics name for every template call in their block
(`generation.run_precision`, `Numerics.forms`)."""


@tuning.one_call
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
           *, scale: float | None = None, natural: bool | None = None, accurate: bool | None = None,
           operand_dtypes: tuple | None = None, in_key: bool = False) -> jax.Array:
    """Attention of `query` `[B, Q, H, D]` over `key` and `value` `[B, K, Hk, D]` and `[B, K, Hk, Dv]`.

    Each query reads the keys its `spans` leave it, under the score hooks and initial state of `hooks`. The
    arithmetic is the template's (`templates/attention.py`'s `reference`), and the result is differentiable in
    the query, key and value and in the hooks' parameters and state. `scale` is a Python float, `D ** -0.5` by
    default. An output hook (`Hooks.output`, a gate's) is applied past its kernels to the normalized output
    kept in fp32 (`_Config.out_dtype`), which narrows to the query's dtype once after it, as the template's
    contract takes it (`reference`); its derivative JAX's through it into the attention's cotangent and its
    sides'.

    `natural` and `accurate` name its form, each where None the one the run's numerics name
    (`generation.numerics().forms`, `FORMS`; 'accurate' takes both), else the default's.
    `operand_dtypes`, the key's and the value's `(key, value)` where they arrive wider than the mainloops
    compute them (a wrapper's copies, so their partial gradients sum wide), narrows each to its own and
    hands back the key's and value's gradients unrounded, in their own dtype: the wrapper sums them and
    rounds once. The query is taken as it comes.
    `in_key` states `value` the key's leading columns (`key[..., :Dv]`, an absorbed latent attention's),
    which the Mosaic forward reads from the key's slot, the keys loaded once (`_Config.in_key`).
    """
    hooks = Hooks() if hooks is None else hooks
    walked_initial(hooks.initial)
    narrowed = None
    if operand_dtypes is not None:
        key_dtype, value_dtype = operand_dtypes
        narrowed = (jnp.dtype(key_dtype).name, jnp.dtype(value_dtype).name)
    output = hooks.output
    wide = None if output.fn is None else jnp.promote_types(query.dtype, jnp.float32).name
    config = _Config(scale, *run_forms(natural, accurate), narrowed, in_key,
                     _facts.matmul_precision(), wide, _keeps_output_residuals())
    out = _attend(config, query, key, value, spans, dataclasses.replace(hooks, output=NO_HOOK))
    if output.fn is None:
        return out
    return output_hooked_rows(out, output.fn, output.sides).astype(query.dtype)


def walked_logits(spec: "algebra.Forward", products: jax.Array, seen: jax.Array) -> jax.Array:
    """The natural-unit logits `[..., K]` a walk of `spec` weighs each row's keys by, from their products
    `[..., K]` (fp32, its prescaled query's, `algebra.Forward.prescale`) where `seen`, -inf elsewhere:
    their softmax the walk's weights up to its exponentials' rounding. The raw form's differences of the
    products scaled after (`algebra.Forward.raw`); the fold's exponents as its walk forms them, each
    product times the factor less the row's largest folded logit in one multiply-add (`exp2(s f - m)`, its
    product kept whole, `two_product`), then taken to natural units, so no logit rounds at its magnitude
    (logits rounded there first read a gap of `2^-9` as one ulp of `2^15`, `2^-8`, where the walk's
    multiply-add keeps it; train 1440's review); a row whose folded maximum reaches past
    `algebra.FOLD_REACH` the natural rewalk's scaled logits (`algebra.reached`), a row at a time as a
    portable program and a masked launch rewalk theirs (`algebra.walked`, `walked_launches`' `in_place`;
    a whole launch walks every row again once one reaches, a row below the reach then natural where its
    teacher folds, which differ by the fold's rounding alone, under `2^-8` in an exponent by `FOLD_REACH`'s
    own bound: in contract, row 14087); a natural form's scaled logits.
    What a computation reading the weights the template gives reads (MSA's teacher,
    `block_sparse.msa_scores`), the template's policy stated once (train 1440's review)."""
    from dew.nn.kernels.templates import attention_algebra as algebra

    if spec.raw:
        # The raw form's scale is positive (`algebra.RAW_SCALES`): a hidden key's product -inf.
        masked = jnp.where(seen, products, -jnp.inf)
        largest = jax.lax.stop_gradient(jnp.max(masked, axis=-1, keepdims=True))
        return (masked - jnp.where(jnp.isfinite(largest), largest, 0)) * np.float32(spec.scale)
    # The walk's visibility, sign and zero-scale policy (`algebra.masked_logits`).
    logits = _masked_logits(products, seen, spec.factor)
    if spec.base2:
        largest = jax.lax.stop_gradient(jnp.max(logits, axis=-1, keepdims=True))
        # Split by its bits (`bit_split`), whose split overflows no finite product (a multiplier's split took
        # `-2^124` to `-inf - -inf`, NaN in the loss's row, train 1440's re-review); a product past fp32
        # its own infinity, no residual taken of it.
        high, low = two_product(jnp.where(seen, products, 0), np.float32(spec.factor), bit_split=True)
        shift = jnp.where(jnp.isfinite(largest), largest, 0)
        exponents = jnp.where(jnp.isfinite(high), (high - shift) + low, high - shift)
        natural = jnp.where(seen, exponents * np.float32(np.log(2.0)), -jnp.inf)
    else:
        natural = logits
    if not spec.reaches:
        return natural
    rewalked = algebra.reached(jnp.max(logits, axis=-1, keepdims=True), unseen=True) >= algebra.FOLD_REACH
    return jnp.where(rewalked, _masked_logits(products, seen, algebra.unfolded(spec).factor), natural)


def _masked_logits(products: jax.Array, seen: jax.Array, factor: float) -> jax.Array:
    """`products` times `factor` where `seen`, -inf elsewhere, as a walk's logits take them: the mask on the
    products, at the infinity the factor takes to -inf, or after the scale under a zero factor
    (`algebra.unseen_product`; NaN at a scale of 0, +inf at a negative one, train 1455's review)."""
    from dew.nn.kernels.templates import attention_algebra as algebra

    unseen = algebra.unseen_product(factor)
    if unseen is None:
        return jnp.where(seen, products * np.float32(factor), -jnp.inf)
    return jnp.where(seen, products, unseen) * np.float32(factor)


def softmax_logits(query: jax.Array, key: jax.Array, seen: jax.Array, subscripts: str, *,
                   scale: float | None = None, natural: bool | None = None) -> jax.Array:
    """The natural-unit logits a template call of `query` and `key` weighs each row's keys by, where `seen`,
    in the run's form (`run_forms`): its query prescaled as every mainloop takes it (`prescaled`), its
    products over `subscripts` in fp32, then the walk's policy (`walked_logits`): their
    softmax the call's weights (MSA's teacher on the template's route, `block_sparse.msa_scores`)."""
    from dew.nn.kernels.templates import attention_algebra as algebra

    taken, left, power = prescaled(query, scale)
    products = float32_einsum(subscripts, taken, key, precision=REFERENCE_PRECISION,
                              preferred_element_type=jnp.promote_types(query.dtype, jnp.float32))
    spec = algebra.Forward("spans", key.shape[-2], ids=False, scale=left, natural=run_forms(natural)[0],
                           prescale=power)
    return walked_logits(spec, products, seen)


def run_forms(natural: bool | None = None, accurate: bool | None = None) -> tuple[bool, bool]:
    """A call's form, `(natural, accurate)`: each where given, else the one the run's numerics name
    (`generation.numerics().forms`, `FORMS`: 'accurate' takes both), else the default's (`NATURAL`,
    `ACCURATE`)."""
    wide = generation.numerics().forms == 'accurate'
    return (NATURAL or wide if natural is None else natural,
            ACCURATE or wide if accurate is None else accurate)


@dataclasses.dataclass(frozen=True)
class _Config:
    """A call's static configuration, which its forward and backward share."""

    scale: float | None
    natural: bool
    accurate: bool
    operand_dtypes: tuple[str, str] | None
    in_key: bool = False
    """Whether the values are the keys' leading columns (`attention_mosaic.MosaicForward.in_key`): the
    Mosaic forward reads them from the key's slot; every other mainloop takes the value array as given."""
    precision: str | None = None
    out_dtype: str | None = None
    """The output's dtype where it stays wider than the query's: an output hook's input, the normalized output
    in fp32 (`attend`), None where the call's output is its query's dtype."""
    keep_output_residuals: bool = True
    """Whether a differentiated `Kept.OUTPUT` forward keeps compact `_OutputResiduals(out, peak, total)`
    (`_keeps_output_residuals`), part of `_Config` so `_route`'s cache never reuses one remat rung's
    residuals under another (row 15878)."""

    def narrowed(self, query: jax.Array, key: jax.Array,
                 value: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The query as it comes, and the key and value each at its `operand_dtypes` where they are given."""
        if self.operand_dtypes is None:
            return query, key, value
        key_dtype, value_dtype = self.operand_dtypes
        return query, key.astype(key_dtype), value.astype(value_dtype)

    def held_narrowed(self, key: jax.Array, value: jax.Array, hooks: Hooks) -> tuple[jax.Array, jax.Array]:
        """The key and value as the portable arithmetic of every order takes them (`_route`'s `portable`):
        each at its `operand_dtypes`' values, as the forward reads them (`narrowed`), held in its own dtype
        with the identity's derivative (`derivatives.straight_through`), so a widened copy's cotangent (a
        Banded call's) sums with the others' before its one rounding, as the mainloops' first order hands
        them back unrounded (row 14236: narrowed, each copy's rounded first, a value's copies' cotangents 1
        and -1 - 2^-10 read 0, not -2^-10); a key under a prologue narrowed, its prologue at the key's dtype
        as the forward's (the first order's pullback through it rounds there too, `_pulled`). As they come
        where no `operand_dtypes` are given. Held unnarrowed, a call's forward-mode derivative read keys `1`
        and `1 + 2^-10` that its forward reads as one (batch 25's head review)."""
        if self.operand_dtypes is None:
            return key, value
        key_dtype, value_dtype = self.operand_dtypes

        def held(operand, dtype):
            return straight_through(operand, operand.astype(dtype).astype(operand.dtype))

        return (key.astype(key_dtype) if hooks.key.fn is not None else held(key, key_dtype),
                held(value, value_dtype))


def _on_mosaic() -> bool:
    """Whether the Mosaic mainloop runs where calls are chosen for: a GPU's (`on_gpu`) or a TPU core's, its
    MXU bundle (`mosaic_tpu.MXU`, whose launches the attention programs take through the family's seams)."""
    return on_gpu() or generation.backend() == 'tpu'


def _attending(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
               hooks: Hooks) -> jax.Array:
    """The forward of a call that is not differentiated, which keeps no training state."""
    return _forward(*config.narrowed(query, key, value), spans, hooks, config, residuals=False)


class _OutputResiduals(NamedTuple):
    """Compact residuals for a differentiated forward taking `Kept.OUTPUT` (`_attend_forward`): the output
    and its rows' maxima and denominators, from which `_attend_backward` rebuilds `output_split` and the
    absent-anchor sentinel without saving a wide copy or constant broadcasts."""

    out: jax.Array
    peak: jax.Array
    total: jax.Array


def _keeps_output_residuals() -> bool:
    """Whether Mosaic attention should keep compact `_OutputResiduals(out, peak, total)` rather than split
    residuals: True outside an enclosing block checkpoint (`REMATTED` None) or when `Residual.ATTENTION_KEPT`
    is in the checkpoint's retained names, and False when a block checkpoint replays attention in backward,
    where deferring `output_split` shrinks recomputed attention below MLP backward's working set and lets XLA
    hoist recomputed attention ahead of MLP backward (row 15878)."""
    kept = REMATTED.value
    return kept is None or Residual.ATTENTION_KEPT in kept


@tuning.one_call
def _attend_forward(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                    hooks: Hooks) -> tuple[jax.Array, Residuals | _OutputResiduals]:
    """The forward of a differentiated call, which keeps the residuals its backward reads, named
    (`Residual.ATTENTION_KEPT`) so a remat policy saving them skips this forward's replay in the backward:
    `(out, peak, total)` when a non-portable mainloop runs `Kept.OUTPUT` and attention residuals are kept
    across the step (`_keeps_output_residuals`, rebuilding `output_split` in the backward without storing a
    wide copy or constant broadcasts), else `(out, (peak, total, anchors, split))`."""
    narrow_query, narrow_key, narrow_value = config.narrowed(query, key, value)
    kept, binding, decodes, mainloop = _planned(narrow_query, narrow_key, narrow_value, spans, hooks, config,
                                                residuals=True)
    out, peak, total, anchors, split = _run_forward(
        narrow_query, narrow_key, narrow_value, spans, hooks, config, kept, binding, decodes, mainloop,
        residuals=True)
    if kept is Kept.OUTPUT and mainloop != 'portable' and config.keep_output_residuals:
        out, peak, total = checkpoint_name((out, peak, total), Residual.ATTENTION_KEPT)
        return out, _OutputResiduals(out, peak, total)
    return checkpoint_name((out, (peak, total, anchors, split)), Residual.ATTENTION_KEPT)


@overload
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: Literal[False]) -> jax.Array:
    ...


@overload
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: Literal[True]) -> tuple[jax.Array, *Residuals]:
    ...


@dataclasses.dataclass(frozen=True)
class _Pass:
    """A pass of the template as its mainloop's selector reads it (`MAINLOOP`): whether it runs on a GPU or
    where the Mosaic mainloop runs (`_on_mosaic`), and why each mainloop refuses it, asked only of a mainloop
    the selector reaches (`selection.select` visits a kernel's requirements up to its first refusal): the
    Mosaic one's (`mosaic()`: `attention_mosaic.forward_declined`, `backward_declined`, then its
    certification) and the Triton one's (`triton()`: `attention_triton.refused`, its fitting, then its
    certification), None where it takes it."""

    on_gpu: bool
    on_mosaic: bool
    mosaic: Callable[[], selection.Refusal | None]
    triton: Callable[[], selection.Refusal | None]


_ON_GPU = selection.Requirement[_Pass]('off_gpu', lambda case: case.on_gpu, "requires CUDA sm80 or later",
                                       generation.INHERENT)
_ON_MOSAIC = selection.Requirement[_Pass]('off_mosaic', lambda case: case.on_mosaic,
                                          "requires CUDA sm80 or later, or a TPU", generation.INHERENT)
MAINLOOP = selection.Op[_Pass](generation.Choice.ATTENTION_MAINLOOP, (
    selection.Kernel[_Pass]('mosaic', (_ON_MOSAIC, selection.analysed(
        'declined', lambda case: case.mosaic(), 'roadmap: the Mosaic template takes every call'))),
    selection.Kernel[_Pass]('triton', (_ON_GPU, selection.analysed(
        'spans', lambda case: case.triton(), generation.INHERENT))),
    selection.Kernel[_Pass]('portable', (), generic=True),
), preferred=lambda case: 'mosaic' if case.on_mosaic else 'portable')
"""The template's mainloops, the first that takes a pass: Mosaic's, which a GPU and a TPU prefer, the
Pallas-Triton one's on a GPU (a maintained backend, kernel-templates.md §0), the plain-JAX one's, which a
CPU runs.
`generation.chosen(attention_mainloop=...)` names one for every pass in its block, which runs it or refuses it
by name (`selection.select`); each pass reports its route, so the kernel-route audit sees a call on a GPU that
leaves the Mosaic template, with Mosaic's own reason."""


def _mainloop(mosaic: Callable[[], selection.Refusal | None], spans: KeySpans, hooks: Hooks, unfitted, *,
              interpret: bool = False, published: bool = True) -> str:
    """Choose a pass without preparing another mainloop. A candidate's own requirements run only when
    reached: fit before certification, and a decode plan certifies its own walks. Its route reported where
    `published` (the pass that runs), else asked of nowhere (`selection.decided`: a plan a caller reads)."""
    @functools.cache
    def triton() -> selection.Refusal | None:
        from dew.nn.kernels.templates import attention_triton

        return (attention_triton.refused(spans, hooks) or unfitted()
                or (None if interpret else unfitted(certified=True)))

    case = _Pass(on_gpu() or interpret, _on_mosaic() or interpret, functools.cache(mosaic), triton)
    return (selection.select if published else selection.decided)(MAINLOOP, case).kernel


def _planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool, published: bool = True):
    """`_forward`'s choices, `(kept, binding, decodes, mainloop)`: the residuals it keeps, its Mosaic op and
    bound arguments and whether a decode step serves it (each traced once, where asked), and its mainloop
    (`_mainloop`, its route reported where `published`)."""
    form = {"scale": config.scale, "natural": config.natural}
    if hooks.rounds is not None:
        # A quantized call's weights round at each row's maximum, which the anchored training walk alone
        # knows (`Hooks.rounds`).
        kept = Kept.SPLIT
    elif not residuals:
        kept = Kept.NONE
    elif config.out_dtype is None and takes_output_residuals(hooks, query.dtype, accurate=config.accurate):
        # A call whose output a hook takes past it (`out_dtype`) keeps its split sums, as a hooked call does.
        kept = Kept.OUTPUT
    else:
        kept = Kept.SPLIT

    @functools.cache
    def binding():
        from dew.nn.kernels.templates import attention_mosaic

        return attention_mosaic.bind_forward(query, key, value, spans, hooks, residuals=kept,
                                             in_key=config.in_key, out_dtype=config.out_dtype, **form)

    @functools.cache
    def decodes():
        from dew.nn.kernels.templates import attention_decode

        # A decode step's output is its query's dtype.
        return (kept is Kept.NONE and config.out_dtype is None
                and attention_decode.serves(query, key, hooks, natural=config.natural,
                                            target=generation.gpu_target()))

    def mosaic():
        op, ba = binding()
        target = generation.gpu_target()
        return op.declined(ba, target) or (None if decodes() else op.uncertified(ba, target))

    def unfitted(**check):
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.unfitted(query, key, value, spans, hooks, residuals=kept,
                                         out_dtype=config.out_dtype, **form, **check)

    return kept, binding, decodes, _mainloop(mosaic, spans, hooks, unfitted, published=published)


def holds_prologue(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                   in_key: bool = False) -> bool:
    """Whether a call's forward launches take `hooks`' query prologue where their consumers load the query,
    its primal and its training forward alike (the Mosaic mainloop's, `attention_mosaic._holds_prologue`). A
    caller takes the prologues before a call whose launches hold none, as its eager program takes them:
    taken within the route, a Qwen3-8B layer's compiled peak passed its eager one's by its query and keys
    (M-NA-99)."""
    if hooks.query.fn is None:
        return False
    config = _Config(None, *run_forms(), None, in_key, _facts.matmul_precision())
    for residuals in (False, True):
        _, binding, decodes, mainloop = _planned(query, key, value, spans, hooks, config, residuals=residuals,
                                                 published=False)
        if mainloop != 'mosaic' or decodes() or binding()[0].query_mod is None:
            return False
    return True


@overload
def _run_forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
                 config: _Config, kept: Kept, binding, decodes, mainloop: str, *,
                 residuals: Literal[False]) -> jax.Array:
    ...


@overload
def _run_forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
                 config: _Config, kept: Kept, binding, decodes, mainloop: str, *,
                 residuals: Literal[True]) -> tuple[jax.Array, *Residuals]:
    ...


@overload
def _run_forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
                 config: _Config, kept: Kept, binding, decodes, mainloop: str, *,
                 residuals: bool) -> jax.Array | tuple[jax.Array, *Residuals]:
    ...


def _run_forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
                 config: _Config, kept: Kept, binding, decodes, mainloop: str, *, residuals: bool):
    """Run the forward pass on the selected `mainloop`."""
    form = {"scale": config.scale, "natural": config.natural}
    if mainloop == 'mosaic':
        if decodes():
            from dew.nn.kernels.templates import attention_decode

            return attention_decode.attend(query, key, value, spans, hooks, scale=config.scale,
                                           in_key=config.in_key)
        op, ba = binding()
        return op.run_bound(ba)
    if mainloop == 'triton':
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.forward(query, key, value, spans, hooks, residuals=kept,
                                        out_dtype=config.out_dtype, **form)
    portable, plain = _plain()
    return portable.xla_mainloop(plain, query, key, value, spans, hooks, residuals=residuals,
                                 out_dtype=config.out_dtype, **form)


@tuning.one_call
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool):
    """The forward on its mainloop (`_mainloop`), its output in `config.out_dtype` where it names one (an
    output hook's input, `attend`): a training forward keeping its output for the backward's D
    where the call takes that (`takes_output_residuals`), the Mosaic and the Pallas-Triton one alike,
    whichever mainloop runs the backward (the residuals are every mainloop's, `output_split`)."""
    kept, binding, decodes, mainloop = _planned(query, key, value, spans, hooks, config, residuals=residuals)
    return _run_forward(query, key, value, spans, hooks, config, kept, binding, decodes, mainloop,
                        residuals=residuals)


def rounded(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks) -> jax.Array:
    """A quantized call's forward (`Hooks.rounds`) at a logit scale of 1 on its mainloop (`_forward`): the
    anchored training walk's output, its residuals let go; its backward is its quantization's own
    (`attention_quantized`)."""
    config = _Config(1.0, *run_forms(), None)
    return _forward(query, key, value, spans, hooks, config, residuals=True)[0]


def _attend_backward(config: _Config, saved: Residuals | _OutputResiduals, operands: tuple, dout: jax.Array,
                     live: tuple) -> tuple:
    """The cotangents of the query, key, value, spans and hooks, from the residuals, each in its primal's
    tangent dtype (`float0` along non-floating leaves)."""
    query, key, value, spans, hooks = operands
    narrow_query, narrow_key, narrow_value = config.narrowed(query, key, value)
    query_only = live == (0,)
    residuals: Residuals = (
        (saved.peak, saved.total, jnp.full(saved.peak.shape, -1, jnp.int32), output_split(saved.out))
        if isinstance(saved, _OutputResiduals) else saved)

    def backward(cotangent):
        return _backward(narrow_query, narrow_key, narrow_value, spans, hooks, cotangent, residuals=residuals,
                         scale=config.scale, natural=config.natural, accurate=config.accurate,
                         rounded=config.operand_dtypes is None, query_only=query_only, interpret=False)

    grads = backward(dout) if config.out_dtype is None else _by_range(backward, dout, narrow_query.dtype)
    if query_only:
        dq = grads.query if isinstance(grads, Gradients) else grads
        # Only q is live: no parameter gradient (including key prologue or initial state) may depend
        # on the omitted dK/dV walk. Differentiate the query prologue in its original units.
        if hooks.query.fn is not None:
            def applied(q):
                return prologued(q, hooks.query.fn, hooks.query.sides)
            transformed, pull = jax.vjp(applied, narrow_query)
            dq, = pull(dq.astype(transformed.dtype))
        return (dq.astype(query.dtype),)
    # The mainloops' gradients are of the query and key under their prologues, which each takes where it
    # loads them, of the operands as the forward took them (`narrowed`); the prologues' own pullbacks run
    # here, in XLA, beside their neighbours, at those operands.
    if not isinstance(grads, Gradients):
        raise TypeError("a full attention pullback must return its parameter gradients")
    dquery, query_params = _pulled(narrow_query, hooks.query.fn, hooks.query.sides, grads.query)
    dkey, key_params = _pulled(narrow_key, hooks.key.fn, hooks.key.sides, grads.key)
    inputs, hooked = with_gradients_formed(
        (dquery.astype(query.dtype), dkey.astype(key.dtype), grads.value.astype(value.dtype)),
        _hooks_cotangent(hooks, grads, query_params, key_params))
    leaves = jax.tree.leaves((*inputs, zero_from_primal(spans), hooked))
    return tuple(leaves[index] for index in live)


def _by_range(backward: Callable, dout: jax.Array, dtype):
    """`backward`'s gradients of a hooked call's cotangent `dout` (fp32, its hook's, `_Config.out_dtype`),
    which every launch takes in the operands' `dtype` (`launch_cotangent`): taken in two parts, each beneath
    the power of two that holds its largest entry there (`_lift`), the entries the first part's narrowing
    would flush below `dtype`'s smallest normal the second's, run only where any is (`lax.cond`); each
    part's gradients widened and raised by its power and summed, as the gradients are linear in the
    cotangent, before the call's own casts. An fp16 call's hook ×2^32 on one column held a 2^-13 entry of
    another at 0 taken in one part (row 15326), its derivative of 2^20 at inf taken unlifted."""
    lift = _lift(dout, dtype, raise_small=False)
    scaled = shifted(dout, -lift)
    held = jnp.abs(scaled) >= jnp.finfo(dtype).smallest_normal
    flushed = jnp.where(held, 0, dout)
    grads = _raised(backward(jnp.where(held, scaled, 0)), lift)

    def rest(flushed):
        lifted = _lift(flushed, dtype, raise_small=True)
        return _raised(backward(shifted(flushed, -lifted)), lifted)

    def none(flushed):
        return jax.tree.map(lambda grad: jnp.zeros(grad.shape, grad.dtype), jax.eval_shape(rest, flushed))

    return jax.tree.map(jnp.add, grads, jax.lax.cond(jnp.any(flushed != 0), rest, none, flushed))


def _lift(dout: jax.Array, dtype, *, raise_small: bool) -> jax.Array:
    """The power of two, int32, `dout` is taken beneath so its largest finite entry lies a binade beneath
    `dtype`'s largest (`maxexp - 1`): positive where it reaches it, else 0, or where `raise_small` the
    negative power raising a cotangent of small entries alone into `dtype`'s normal range; 0 for no entry."""
    largest = jnp.max(jnp.where(jnp.isfinite(dout), jnp.abs(dout), 0), initial=0)
    power = jnp.where(largest > 0, binade_of(largest) + 2 - jnp.finfo(dtype).maxexp, 0)
    return jax.lax.stop_gradient(power if raise_small else jnp.maximum(power, 0))


def _raised(grads, power: jax.Array):
    """`grads` widened to at least fp32 and each floating one raised by `power` (`shifted`)."""
    def raised(grad):
        if not jnp.issubdtype(grad.dtype, jnp.floating):
            return grad
        return shifted(grad.astype(jnp.promote_types(grad.dtype, jnp.float32)), power)
    return jax.tree.map(raised, grads)


def _pulled(operand: jax.Array, mod, params: tuple[Side, ...], cotangent: jax.Array
            ) -> tuple[jax.Array, tuple]:
    """`cotangent`, of `operand` `[B, T, H, D]` under its prologue `mod` (`prologued`), taken back to
    `operand` and to the prologue's parameters: each floating one's gradient, zeros of the others (positions,
    as a score hook's integer parameters take, `gradients`); `cotangent` itself where `mod` is None."""
    if mod is None:
        return cotangent, ()
    floating = floating_params([param.value for param in params])

    def applied(operand, *values):
        given = [param.value for param in params]
        for index, value in zip(floating, values, strict=True):
            given[index] = value
        return prologued(operand, mod, tuple(map(Side, given, (param.axes for param in params))))

    _, pull = jax.vjp(applied, operand, *(params[index].value for index in floating))
    found = pull(cotangent.astype(operand.dtype))
    grads = [jnp.zeros_like(param.value) for param in params]
    for index, grad in zip(floating, found[1:], strict=True):
        grads[index] = grad
    return found[0], tuple(grads)


@functools.lru_cache(maxsize=64)
def _route(config: _Config) -> Callable:
    """A template call for `config`, differentiated at every order through `reference` while primal and
    first-order reverse mode run the template's mainloops (`generation.linear_tangent`, row 2654); its forward
    level not nested, so the residuals it names reach an enclosing remat policy (rows 15735, 15751)."""
    def primal(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            return _attending(config, query, key, value, spans, hooks)

    def forward(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            return _attend_forward(config, query, key, value, spans, hooks)

    def backward_rule(saved, operands, dout, live):
        with configured_precision(config.precision):
            return _attend_backward(config, saved, operands, dout, live)

    def portable(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            nk, nv = config.held_narrowed(key, value, hooks)
            nq, nk, hooks = prologues_taken(query, nk, hooks)
            nq, scale, _ = prescaled(nq, config.scale)
            wide = jnp.promote_types(nq.dtype, jnp.float32)
            widened = tuple(
                dataclasses.replace(p, value=p.value.astype(wide))
                if jnp.issubdtype(p.value.dtype, jnp.floating) else p
                for p in hooks.score.sides)
            widened_hooks = dataclasses.replace(hooks, score=dataclasses.replace(hooks.score, sides=widened))
            rounded_to = None if config.operand_dtypes is None else config.operand_dtypes[1]
            return reference(nq, nk, nv, spans, widened_hooks, scale=scale, rounded_to=rounded_to,
                             out_dtype=config.out_dtype)

    return contracted("test_a_fused_attention_kernel_holds_every_order")(
        generation.linear_tangent(forward, backward_rule, portable, kind=KernelGlue(), primal=primal,
                                  live_cotangents=True, nested=False))


def _attend(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
            hooks: Hooks) -> jax.Array:
    """A template call, differentiated at every order (`_route`)."""
    return _route(config)(query, key, value, spans, hooks)

def backward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             dout: jax.Array, *, residuals: Residuals, scale: float | None = None, natural: bool = NATURAL,
             accurate: bool = ACCURATE, rounded: bool = True, interpret: bool = False) -> Gradients:
    """The template's backward from the forward's `residuals` on the mainloop that takes it (`_mainloop`):
    the Mosaic mainloop's, else the Pallas-Triton one's, which takes what the Mosaic one declines for its
    resources, else the plain-JAX one's; its key's and value's gradients unrounded where the call narrowed
    them (`rounded` False, `_Config.operand_dtypes`). `interpret` runs the GPU mainloops on the CPU, as the
    device in effect's (`generation.assumed`'s `interpreted`), where an interpreted call is chosen for."""
    found = _backward(query, key, value, spans, hooks, dout, residuals=residuals, scale=scale,
                      natural=natural, accurate=accurate, rounded=rounded, interpret=interpret,
                      query_only=False)
    if not isinstance(found, Gradients):
        raise TypeError("a full attention backward must return its parameter gradients")
    return found


def _backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate, rounded,
              interpret, query_only):
    walked_initial(hooks.initial)
    call = (query, key, value, spans, hooks, dout)
    form = {"scale": scale, "natural": natural, "accurate": accurate}

    @functools.cache
    def admitted():
        from dew.nn.kernels.templates import attention_mosaic

        target = generation.gpu_target()
        full, bound = attention_mosaic.bind_backward(*call, residuals=residuals, rounded=rounded,
                                                    interpret=interpret, **form)
        if query_only and full.pinned(bound) is None:
            op, ba = attention_mosaic.query_backward(full, bound)
            if op.declined(ba, target) is None and op.uncertified(ba, target) is None:
                return op, ba, None
        # A full pin or a family admitting no independent dQ schedule still takes its original program.
        return full, bound, full.declined(bound, target) or full.uncertified(bound, target)

    def mosaic():
        return admitted()[2]

    def unfitted(**check):
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.backward_unfitted(*call, residuals=residuals, **form, **check)

    mainloop = _mainloop(mosaic, spans, hooks, unfitted, interpret=interpret)
    if mainloop == 'mosaic':
        op, ba, _ = admitted()
        return op.run_bound(ba)
    if mainloop == 'triton':
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.backward(*call, residuals=residuals, rounded=rounded, interpret=interpret,
                                         **form)
    portable, plain = _plain()
    return portable.backward(plain, *call, residuals=residuals, rounded=rounded, **form)


def _hooks_cotangent(hooks: Hooks, grads: Gradients, query_params: tuple = (), key_params: tuple = ()
                     ) -> Hooks:
    """The cotangent of `hooks` in its own structure: each score and prologue parameter's gradient in its
    `Side` (`_pulled`'s for the prologues', `zero_from_primal` for non-floating params), the initial state's
    where there is one, and `zero_from_primal` along non-differentiable fields (`drop`, the output hook's)."""
    def given(params: tuple[Side, ...], found) -> tuple[Side, ...]:
        return tuple(
            dataclasses.replace(param, value=grad if jnp.issubdtype(param.value.dtype, jnp.inexact)
                                else zero_from_primal(param.value))
            for param, grad in zip(params, found, strict=True))

    return Hooks(score=Hook(hooks.score.fn, given(hooks.score.sides, grads.score_params)),
                 initial=grads.initial, output=zero_from_primal(hooks.output),
                 drop=zero_from_primal(hooks.drop),
                 rounds=hooks.rounds, query=Hook(hooks.query.fn, given(hooks.query.sides, query_params)),
                 key=Hook(hooks.key.fn, given(hooks.key.sides, key_params)))
