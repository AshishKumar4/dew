"""The attention template as a production route (`dew.nn.attention`'s `implementation='template'`): `attend`,
the template's forward and backward differentiated at every order (`generation.linear_tangent`), on the
mainloops the process's calls run on.

On a GPU the process places calls on, of sm80 or later (`generation.bf16_dot_runs`), the forward and the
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
from typing import TYPE_CHECKING, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import zero_from_primal

from dew.nn.derivatives import KernelGlue, contracted, straight_through, with_gradients_formed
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
    prescaled,
    prologued,
    prologues_taken,
    reference,
    takes_output_residuals,
    walked_initial,
)
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import configured_precision, float32_einsum, two_product

if TYPE_CHECKING:
    from dew.nn.kernels.templates import attention_algebra as algebra


def _plain():
    """The plain-JAX mainloop's config (`attention_portable.Tiles`) and module, imported only when the
    portable fallback runs."""
    from dew.nn.kernels.templates import attention_portable

    return attention_portable, attention_portable.Tiles(BLOCK, BLOCK, BLOCK)


def _unfitted_none(**_kw) -> None:
    return None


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
    default. An output hook is refused: a differentiated call applies `output_mod` to the output past the
    kernel, where its own derivative runs, so the caller applies it.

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
    if hooks.output.fn is not None:
        raise ValueError("the attention route takes score hooks and the initial state; its backward takes "
                         "the output before an output hook, so the caller applies `output_mod` to the result")
    narrowed = None
    if operand_dtypes is not None:
        key_dtype, value_dtype = operand_dtypes
        narrowed = (jnp.dtype(key_dtype).name, jnp.dtype(value_dtype).name)
    config = _Config(scale, *run_forms(natural, accurate), narrowed, in_key,
                     jax.config.jax_default_matmul_precision)
    return _attend(config, query, key, value, spans, hooks)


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
    own bound: in contract, Main's ruling of 2026-11-28, row 14087); a natural form's scaled logits.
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


def _on_gpu() -> bool:
    """Whether calls are chosen for a GPU of sm80 or later, where the GPU mainloops run (`bf16_dot_runs`):
    the target's backend (`generation.backend`), which an assumed GPU answers for, so a step a Trainer or an
    AOT lowering traces under `generation.assumed` compiles the mainloop the GPU runs, not the host's (audit
    K5: the host's placement, `gpu_placed`, sent such a step to the plain-JAX mainloop)."""
    return generation.backend() == 'gpu' and generation.bf16_dot_runs()


def _on_mosaic() -> bool:
    """Whether the Mosaic mainloop runs where calls are chosen for: a GPU's (`_on_gpu`) or a TPU core's, its
    MXU bundle (`mosaic_tpu.MXU`, whose launches the attention programs take through the family's seams)."""
    return _on_gpu() or generation.backend() == 'tpu'


DROPS_NOT = ("the template's GPU mainloops draw probability dropout over 16-bit operands alone (the Mosaic "
             "dropping walk's, forward and backward; the Triton mainloop takes none): a dropping fp32 call "
             "there would run the plain-JAX mainloop, so the selector leaves it to the reference path")
"""Why 'auto' leaves a dropping call on a GPU to the reference path where the Mosaic walk does not draw it
(`drops`)."""


def drops(dtype) -> bool:
    """Whether the route's own mainloop here draws probability dropout over operands of `dtype`: the plain-JAX
    mainloop's off a GPU (or on one before sm80, where the GPU mainloops do not run, `_on_gpu`), and the
    Mosaic mainloop's dropping walk over bf16 or fp16 operands on an sm80 or later GPU, its forward and its
    backward, at the call's own query and key places or a sequence slice's global ones (`DropPlaces`)
    (`attention_mosaic_program.refused`: but for fp16 past a rate of 1 - 2^-16, whose dropped weights pass
    its largest, which the plain-JAX one takes); fp32 there runs the plain-JAX one (`DROPS_NOT`)."""
    return not _on_gpu() or jnp.dtype(dtype).itemsize == 2


def _attending(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
               hooks: Hooks) -> jax.Array:
    """The forward of a call that is not differentiated, which keeps no training state."""
    return _forward(*config.narrowed(query, key, value), spans, hooks, config, residuals=False)


def _attend_forward(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                    hooks: Hooks) -> tuple[jax.Array, Residuals]:
    """The forward of a differentiated call, which keeps the residuals its backward reads."""
    out, peak, total, anchors, split = _forward(*config.narrowed(query, key, value), spans, hooks, config,
                                                residuals=True)
    return out, (peak, total, anchors, split)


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
    where the Mosaic mainloop runs (`_on_mosaic`), why the Mosaic mainloop declines it
    (`attention_mosaic.forward_declined`, `backward_declined`, None where it takes it) and why the Triton one
    refuses its spans (`attention_triton.refused`)."""

    on_gpu: bool
    on_mosaic: bool
    mosaic: selection.Refusal | None
    triton: selection.Refusal | None


_ON_GPU = selection.Requirement[_Pass]('off_gpu', lambda case: case.on_gpu, "the call runs off a GPU",
                                       generation.INHERENT)
_ON_MOSAIC = selection.Requirement[_Pass]('off_mosaic', lambda case: case.on_mosaic,
                                          "the call runs on neither a GPU nor a TPU", generation.INHERENT)
MAINLOOP = selection.Op[_Pass](generation.Choice.ATTENTION_MAINLOOP, (
    selection.Kernel[_Pass]('mosaic', (_ON_MOSAIC, selection.analysed(
        'declined', lambda case: case.mosaic, 'roadmap: the Mosaic template takes every call'))),
    selection.Kernel[_Pass]('triton', (_ON_GPU, selection.analysed(
        'spans', lambda case: case.triton, generation.INHERENT))),
    selection.Kernel[_Pass]('portable', (), generic=True),
), preferred=lambda case: 'mosaic' if case.on_mosaic else 'portable')
"""The template's mainloops, the first that takes a pass: Mosaic's, which a GPU and a TPU prefer, the
Pallas-Triton one's on a GPU (a maintained backend, kernel-templates.md §0), the plain-JAX one's, which a
CPU runs.
`generation.chosen(attention_mainloop=...)` names one for every pass in its block, which runs it or refuses it
by name (`selection.select`); each pass reports its route, so the kernel-route audit sees a call on a GPU that
leaves the Mosaic template, with Mosaic's own reason."""


def _mainloop(declined: selection.Refusal | None, spans: KeySpans, hooks: Hooks, unfitted, *,
              interpret: bool = False, uncertified=None) -> str:
    """The mainloop a pass runs, reported (`MAINLOOP`), from Mosaic's reason it `declined` the pass and the
    Triton mainloop's refusal of its spans and hooks (`attention_triton.refused`: a dropping call's) or of
    the call, no config of whose launch fits the GPU (`unfitted()`, its own fitting); the GPU in effect's
    mainloops where `interpret` runs them on the CPU. The selected mainloop's launch is certified, the GPU's
    assembler refusing each config that spills or serializes its products: Mosaic's (`uncertified()`) and,
    where the Triton mainloop is the one selected, Triton's (`unfitted(certified=True)`: each config it
    derives compiled alone, a spilling one refused and the next derived, to its least tile). A call every
    config of which is refused is declined for its registers, reported so, and the next mainloop takes it, a
    call another mainloop takes compiling none of the refused mainloop's kernels."""
    on_gpu = _on_gpu() or interpret
    if on_gpu:
        from dew.nn.kernels.templates import attention_triton

        triton = attention_triton.refused(spans, hooks) or unfitted()
    else:
        triton = None
    case = _Pass(on_gpu, _on_mosaic() or interpret, declined, triton)
    if uncertified is not None and declined is None and selection.selected(MAINLOOP, case).name == 'mosaic':
        case = dataclasses.replace(case, mosaic=uncertified())
    if on_gpu and not interpret and triton is None and selection.selected(MAINLOOP, case).name == 'triton':
        case = dataclasses.replace(case, triton=unfitted(certified=True))
    return selection.select(MAINLOOP, case).kernel


def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool):
    """The forward on its mainloop (`_mainloop`): a training forward keeping its output for the backward's D
    where the call takes that (`takes_output_residuals`), the Mosaic and the Pallas-Triton one alike,
    whichever mainloop runs the backward (the residuals are every mainloop's, `output_split`)."""
    form = {"scale": config.scale, "natural": config.natural}
    if hooks.rounds is not None:
        # A quantized call's weights round at each row's maximum, which the anchored training walk alone
        # knows (`Hooks.rounds`).
        kept = Kept.SPLIT
    elif not residuals:
        kept = Kept.NONE
    elif takes_output_residuals(hooks, query.dtype, accurate=config.accurate):
        kept = Kept.OUTPUT
    else:
        kept = Kept.SPLIT
    on_mosaic = _on_mosaic()
    if on_mosaic:
        from dew.nn.kernels.templates import attention_decode, attention_mosaic

        declined = attention_mosaic.forward_declined(query, key, value, spans, hooks, residuals=kept,
                                                     in_key=config.in_key, **form)
        # A decode step's work list certifies the launches its plan derives (`attention_decode.plan`).
        decodes = kept is Kept.NONE and attention_decode.serves(query, key, hooks, natural=config.natural,
                                                                target=generation.gpu_target())
        uncertified = None if decodes else functools.partial(
            attention_mosaic.forward_declined, query, key, value, spans, hooks, residuals=kept,
            in_key=config.in_key, certified=True, **form)
    else:
        declined, decodes, uncertified = None, False, None
    if _on_gpu():
        from dew.nn.kernels.templates import attention_triton

        unfitted = functools.partial(attention_triton.unfitted, query, key, value, spans, hooks,
                                     residuals=kept, **form)
    else:
        unfitted = _unfitted_none
    mainloop = _mainloop(declined, spans, hooks, unfitted, uncertified=uncertified)
    if mainloop == 'mosaic':
        from dew.nn.kernels.templates import attention_decode, attention_mosaic

        if decodes:
            # A memory-bound inference call (a decode step's, a verify block's) as the decode's work list.
            return attention_decode.attend(query, key, value, spans, hooks, scale=config.scale,
                                           in_key=config.in_key)
        return attention_mosaic.forward(query, key, value, spans, hooks, residuals=kept, in_key=config.in_key,
                                        **form)
    if mainloop == 'triton':
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.forward(query, key, value, spans, hooks, residuals=kept, **form)
    portable, plain = _plain()
    return portable.xla_mainloop(plain, query, key, value, spans, hooks, residuals=residuals, **form)


def rounded(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks) -> jax.Array:
    """A quantized call's forward (`Hooks.rounds`) at a logit scale of 1 on its mainloop (`_forward`): the
    anchored training walk's output, its residuals let go; its backward is its quantization's own
    (`attention_quantized`)."""
    config = _Config(1.0, *run_forms(), None)
    return _forward(query, key, value, spans, hooks, config, residuals=True)[0]


def _attend_backward(config: _Config, saved: Residuals, operands: tuple, dout: jax.Array) -> tuple:
    """The cotangents of the query, key, value, spans and hooks, from the residuals, each in its primal's
    tangent dtype (`float0` along non-floating leaves)."""
    query, key, value, spans, hooks = operands
    grads = backward(*config.narrowed(query, key, value), spans, hooks, dout, residuals=saved,
                     scale=config.scale, natural=config.natural, accurate=config.accurate,
                     rounded=config.operand_dtypes is None)
    # The mainloops' gradients are of the query and key under their prologues, which each takes where it
    # loads them, of the operands as the forward took them (`narrowed`); the prologues' own pullbacks run
    # here, in XLA, beside their neighbours, at those operands.
    narrow_query, narrow_key, _ = config.narrowed(query, key, value)
    dquery, query_params = _pulled(narrow_query, hooks.query.fn, hooks.query.sides, grads.query)
    dkey, key_params = _pulled(narrow_key, hooks.key.fn, hooks.key.sides, grads.key)
    inputs, hooked = with_gradients_formed(
        (dquery.astype(query.dtype), dkey.astype(key.dtype), grads.value.astype(value.dtype)),
        _hooks_cotangent(hooks, grads, query_params, key_params))
    return (*inputs, zero_from_primal(spans), hooked)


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
    first-order reverse mode run the template's mainloops (`generation.linear_tangent`, row 2654)."""
    def primal(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            return _attending(config, query, key, value, spans, hooks)

    def forward(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            return _attend_forward(config, query, key, value, spans, hooks)

    def backward_rule(saved, operands, dout):
        with configured_precision(config.precision):
            return _attend_backward(config, saved, operands, dout)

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
            return reference(nq, nk, nv, spans, widened_hooks, scale=scale, rounded_to=rounded_to)

    return contracted("test_a_fused_attention_kernel_holds_every_order")(
        generation.linear_tangent(forward, backward_rule, portable, kind=KernelGlue(), primal=primal))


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
    walked_initial(hooks.initial)
    call = (query, key, value, spans, hooks, dout)
    form = {"scale": scale, "natural": natural, "accurate": accurate}
    on_mosaic = _on_mosaic() or interpret
    if on_mosaic:
        from dew.nn.kernels.templates import attention_mosaic

        declined = attention_mosaic.backward_declined(*call, residuals=residuals, rounded=rounded, **form)
        uncertified = functools.partial(attention_mosaic.backward_declined, *call, residuals=residuals,
                                        rounded=rounded, certified=True, **form)
    else:
        declined, uncertified = None, None
    if _on_gpu() or interpret:
        from dew.nn.kernels.templates import attention_triton

        unfitted = functools.partial(attention_triton.backward_unfitted, *call, residuals=residuals, **form)
    else:
        unfitted = _unfitted_none
    mainloop = _mainloop(declined, spans, hooks, unfitted, interpret=interpret, uncertified=uncertified)
    if mainloop == 'mosaic':
        from dew.nn.kernels.templates import attention_mosaic

        return attention_mosaic.backward(*call, residuals=residuals, rounded=rounded, interpret=interpret,
                                         **form)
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
