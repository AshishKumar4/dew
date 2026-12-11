"""Production attention route (`attend`): dispatches forward and backward across Mosaic, Triton, and
portable mainloops, with higher-order derivatives bound through `dew.nn.derivatives.bind`."""

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import zero_from_primal

from dew import _facts
from dew.nn.derivatives import Realization, Statement, bind, straight_through, with_gradients_formed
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
    OutputResiduals,
    Split,
    floating_params,
    on_gpu,
    output_hooked_rows,
    output_residuals_split,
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
from dew.nn.residuals import REMATTED, RETAINED, Residual

if TYPE_CHECKING:
    from dew.nn.kernels.templates import attention_algebra as algebra


def _plain():
    """Return `(attention_portable, default_tiles)` lazily."""
    from dew.nn.kernels.templates import attention_portable

    return attention_portable, attention_portable.Tiles(BLOCK, BLOCK, BLOCK)


Residuals = tuple[jax.Array, jax.Array, jax.Array, Split]
"""Training forward residuals: `(peak, total, anchors, split)`."""


FORMS = ("fast", "accurate")
"""Template numerical forms (`generation.numerics().forms`)."""


@tuning.one_call
@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
           *, scale: float | None = None, natural: bool | None = None, accurate: bool | None = None,
           operand_dtypes: tuple | None = None, in_key: bool = False,
           stats: Literal[False] = False) -> jax.Array: ...


@overload
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
           *, scale: float | None = None, natural: bool | None = None, accurate: bool | None = None,
           operand_dtypes: tuple | None = None, in_key: bool = False,
           stats: Literal[True]) -> tuple[jax.Array, jax.Array, jax.Array]: ...


def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
           *, scale: float | None = None, natural: bool | None = None, accurate: bool | None = None,
           operand_dtypes: tuple | None = None, in_key: bool = False, stats: bool = False
           ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """Scaled dot-product attention over `spans` and `hooks`, differentiable at every order.

    Applies `Hooks.output` after the kernel in fp32 before narrowing to `query.dtype`. When `stats=True`,
    returns `(out_fp32, stop_gradient(peak), total)` and rejects output hooks. `operand_dtypes` narrows
    key/value inputs while keeping their gradients unrounded; `in_key` reads values from leading key columns.
    """
    hooks = Hooks() if hooks is None else hooks
    walked_initial(hooks.initial)
    narrowed = None
    if operand_dtypes is not None:
        key_dtype, value_dtype = operand_dtypes
        narrowed = (jnp.dtype(key_dtype).name, jnp.dtype(value_dtype).name)
    output = hooks.output
    if stats and output.fn is not None:
        raise ValueError("a call returning its softmax's rows takes no output hook: its output is the rows'")
    wide = None if output.fn is None and not stats else jnp.promote_types(query.dtype, jnp.float32).name
    config = _Config(scale, *run_forms(natural, accurate), narrowed, in_key,
                     _facts.matmul_precision(), wide,
                     not REMATTED.value or Residual.ATTENTION_KEPT in RETAINED.value, stats)
    out = _attend(config, query, key, value, spans, dataclasses.replace(hooks, output=NO_HOOK))
    if isinstance(out, tuple) or output.fn is None:
        return out
    return output_hooked_rows(out, output.fn, output.sides).astype(query.dtype)


def walked_logits(spec: "algebra.Forward", products: jax.Array, seen: jax.Array) -> jax.Array:
    """Natural-unit logits matching a `spec` walk's softmax weights, including base-2 FMA rounding and
    rewalk fallback above `FOLD_REACH`."""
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
        # `-2^124` to `-inf - -inf`, yielding NaN in the loss row); a product past fp32 keeps its own
        # infinity, with no residual taken of it.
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
    """Scale `products` by `factor` where `seen`, masking unseen entries to `-inf` without `0 * inf` NaNs."""
    from dew.nn.kernels.templates import attention_algebra as algebra

    unseen = algebra.unseen_product(factor)
    if unseen is None:
        return jnp.where(seen, products * np.float32(factor), -jnp.inf)
    return jnp.where(seen, products, unseen) * np.float32(factor)


def softmax_logits(query: jax.Array, key: jax.Array, seen: jax.Array, subscripts: str, *,
                   scale: float | None = None, natural: bool | None = None) -> jax.Array:
    """Natural-unit logits matching the template's prescaled `query`/`key` weights under `seen`."""
    from dew.nn.kernels.templates import attention_algebra as algebra

    taken, left, power = prescaled(query, scale)
    products = float32_einsum(subscripts, taken, key, precision=REFERENCE_PRECISION,
                              preferred_element_type=jnp.promote_types(query.dtype, jnp.float32))
    spec = algebra.Forward("spans", key.shape[-2], ids=False, scale=left, natural=run_forms(natural)[0],
                           prescale=power)
    return walked_logits(spec, products, seen)


def run_forms(natural: bool | None = None, accurate: bool | None = None) -> tuple[bool, bool]:
    """Resolve `(natural, accurate)` from explicit flags, `generation.numerics().forms`, and defaults."""
    wide = generation.numerics().forms == 'accurate'
    return (NATURAL or wide if natural is None else natural,
            ACCURATE or wide if accurate is None else accurate)


@dataclasses.dataclass(frozen=True)
class _Config:
    """Static forward/backward route configuration."""

    scale: float | None
    natural: bool
    accurate: bool
    operand_dtypes: tuple[str, str] | None
    in_key: bool = False
    precision: str | None = None
    out_dtype: str | None = None
    # Part of `_Config` so `_route`'s cache never shares compact `OutputResiduals` across remat rungs.
    keep_output_residuals: bool = True
    stats: bool = False

    def narrowed(self, query: jax.Array, key: jax.Array,
                 value: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        if self.operand_dtypes is None:
            return query, key, value
        key_dtype, value_dtype = self.operand_dtypes
        return query, key.astype(key_dtype), value.astype(value_dtype)

    def held_narrowed(self, key: jax.Array, value: jax.Array, hooks: Hooks) -> tuple[jax.Array, jax.Array]:
        """Narrow key/value values via straight-through so higher-order derivatives see narrowed primals
        while summing unrounded cotangents; a key prologue narrows directly to run at key dtype."""
        if self.operand_dtypes is None:
            return key, value
        key_dtype, value_dtype = self.operand_dtypes

        def held(operand, dtype):
            return straight_through(operand, operand.astype(dtype).astype(operand.dtype))

        return (key.astype(key_dtype) if hooks.key.fn is not None else held(key, key_dtype),
                held(value, value_dtype))


@tuning.one_call
def _attend_forward(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                    hooks: Hooks) -> tuple[jax.Array, Residuals | OutputResiduals]:
    """Differentiated forward returning checkpoint-named residuals for the backward pass."""
    narrow_query, narrow_key, narrow_value = config.narrowed(query, key, value)
    kept, binding, decodes, mainloop = _planned(narrow_query, narrow_key, narrow_value, spans, hooks, config,
                                                residuals=True)
    out, peak, total, anchors, split = _run_forward(
        narrow_query, narrow_key, narrow_value, spans, hooks, config, kept, binding, decodes, mainloop,
        residuals=True)
    if kept is Kept.OUTPUT and mainloop != 'portable' and config.keep_output_residuals:
        # The output as it leaves, a hook's fp32 input too: D and the hook's derivative read the one array.
        out, peak, total = checkpoint_name((out, peak, total), Residual.ATTENTION_KEPT)
        return out, OutputResiduals(out, peak, total)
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
    """Lazy mainloop admission probe for `MAINLOOP`."""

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
"""Attention mainloop selector: Mosaic (GPU/TPU), Triton (GPU fallback), or portable JAX."""


def _mainloop(mosaic: Callable[[], selection.Refusal | None], spans: KeySpans, hooks: Hooks, unfitted, *,
              interpret: bool = False, published: bool = True) -> str:
    """Select the first eligible mainloop, running each backend's admission checks lazily."""
    @functools.cache
    def triton() -> selection.Refusal | None:
        from dew.nn.kernels.templates import attention_triton

        return (attention_triton.refused(spans, hooks) or unfitted()
                or (None if interpret else unfitted(certified=True)))

    on_mosaic = on_gpu() or generation.backend() == 'tpu'
    case = _Pass(on_gpu() or interpret, on_mosaic or interpret, functools.cache(mosaic), triton)
    return (selection.select if published else selection.decided)(MAINLOOP, case).kernel


def _planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool, published: bool = True):
    """Resolve `(kept, binding, decodes, mainloop)` for a forward call."""
    form = {"scale": config.scale, "natural": config.natural}
    if hooks.rounds is not None:
        # A quantized call's weights round at each row's maximum, which the anchored training walk alone
        # knows (`Hooks.rounds`).
        kept = Kept.SPLIT
    elif not residuals:
        kept = Kept.NONE
    elif takes_output_residuals(hooks, query.dtype, accurate=config.accurate):
        # A call whose output a hook takes past it (`out_dtype`) keeps that fp32 output beside its rows, its
        # split sums let go.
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
        return op.declined(ba, target) or (None if decodes() else op.uncertified(ba, target, checked=True))

    def unfitted(**check):
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.unfitted(query, key, value, spans, hooks, residuals=kept,
                                         out_dtype=config.out_dtype, **form, **check)

    return kept, binding, decodes, _mainloop(mosaic, spans, hooks, unfitted, published=published)


def holds_prologue(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                   in_key: bool = False) -> bool:
    """Whether both primal and training Mosaic forwards fuse `hooks.query` inside the kernel."""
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
    """Plan and run the forward pass on the selected mainloop."""
    kept, binding, decodes, mainloop = _planned(query, key, value, spans, hooks, config, residuals=residuals)
    return _run_forward(query, key, value, spans, hooks, config, kept, binding, decodes, mainloop,
                        residuals=residuals)


def rounded(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks) -> jax.Array:
    """Run an anchored quantized forward (`Hooks.rounds`) at unit logit scale."""
    config = _Config(1.0, *run_forms(), None)
    return _forward(query, key, value, spans, hooks, config, residuals=True)[0]


def _attend_backward(config: _Config, saved: Residuals | OutputResiduals, operands: tuple, dout: jax.Array,
                     live: tuple) -> tuple:
    """Compute cotangents for the live inputs of `attend`."""
    query, key, value, spans, hooks = operands
    narrow_query, narrow_key, narrow_value = config.narrowed(query, key, value)
    query_only = live == (0,)
    offset = None
    if config.stats:
        # A cotangent on the denominator takes `total` times it off D (`gradients`' `offset`); the held
        # maximum's takes nothing.
        dout, _, dtotal = dout
        total = saved.total if isinstance(saved, OutputResiduals) else saved[1]
        offset = dtotal.astype(jnp.float32) * total.astype(jnp.float32)

    def backward(cotangent):
        return _backward(narrow_query, narrow_key, narrow_value, spans, hooks, cotangent, residuals=saved,
                         scale=config.scale, natural=config.natural, accurate=config.accurate,
                         rounded=config.operand_dtypes is None, query_only=query_only, interpret=False,
                         offset=offset)

    split = config.out_dtype is not None and not config.stats
    grads = _by_range(backward, dout, narrow_query.dtype) if split else backward(dout)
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
    """Split an fp32 hooked `dout` into up to two power-of-two scaled backward passes so narrow `dtype`
    launches neither overflow large entries nor flush smaller entries below `dtype`'s smallest normal."""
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
    """Power-of-two exponent shifting `dout`'s max finite magnitude one binade below `dtype`'s max."""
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
    """Pull `cotangent` back through operand prologue `mod` to `operand` and its floating parameters."""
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
    first-order reverse mode run the template's mainloops (`dew.nn.derivatives.bind`); its forward level
    is not nested so the residuals it names reach an enclosing remat policy."""
    def forward(query, key, value, spans, hooks):
        with configured_precision(config.precision):
            out, saved = _attend_forward(config, query, key, value, spans, hooks)
        if not config.stats:
            return out, saved
        peak, total = (saved.peak, saved.total) if isinstance(saved, OutputResiduals) else saved[:2]
        return (out, jax.lax.stop_gradient(peak), total), saved

    def primal(query, key, value, spans, hooks):
        if config.stats:
            return forward(query, key, value, spans, hooks)[0]
        with configured_precision(config.precision):
            return _forward(*config.narrowed(query, key, value), spans, hooks, config, residuals=False)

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
            if not config.stats:
                return reference(nq, nk, nv, spans, widened_hooks, scale=scale, rounded_to=rounded_to,
                                 out_dtype=config.out_dtype)
            out, peak, total = reference(nq, nk, nv, spans, widened_hooks, scale=scale, rounded_to=rounded_to,
                                         out_dtype=config.out_dtype, residuals=True)
            # The denominator's derivative at its maximum held: `exp(s - peak)` a key's.
            held = jax.lax.stop_gradient(peak)
            moved = jnp.where(total > 0, total * jnp.exp(peak - held), 0.0)
            return out, held, moved

    return bind(Statement("test_a_fused_attention_kernel_holds_every_order", meaning=portable),
                Realization(primal, launch=True, forward=forward, pulled=backward_rule, primal=primal,
                            nested=False))


def _attend(config: _Config, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
            hooks: Hooks) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """A template call, differentiated at every order (`_route`)."""
    return _route(config)(query, key, value, spans, hooks)

def backward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             dout: jax.Array, *, residuals: Residuals, scale: float | None = None, natural: bool = NATURAL,
             accurate: bool = ACCURATE, rounded: bool = True, interpret: bool = False) -> Gradients:
    """Run the backward pass from `residuals` on the first eligible mainloop."""
    found = _backward(query, key, value, spans, hooks, dout, residuals=residuals, scale=scale,
                      natural=natural, accurate=accurate, rounded=rounded, interpret=interpret,
                      query_only=False)
    if not isinstance(found, Gradients):
        raise TypeError("a full attention backward must return its parameter gradients")
    return found


def _backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate, rounded,
              interpret, query_only, offset=None):
    walked_initial(hooks.initial)
    call = (query, key, value, spans, hooks, dout)
    form = {"scale": scale, "natural": natural, "accurate": accurate}

    @functools.cache
    def admitted():
        from dew.nn.kernels.templates import attention_mosaic

        target = generation.gpu_target()
        full, bound = attention_mosaic.bind_backward(*call, residuals=residuals, rounded=rounded,
                                                    interpret=interpret, offset=offset, **form)
        if query_only and full.pinned(bound) is None:
            op, ba = attention_mosaic.query_backward(full, bound)
            if op.declined(ba, target) is None and op.uncertified(ba, target, checked=True) is None:
                return op, ba, None
        # A full pin or a family admitting no independent dQ schedule still takes its original program.
        return full, bound, full.declined(bound, target) or full.uncertified(bound, target, checked=True)

    def mosaic():
        return admitted()[2]

    def expanded():
        return output_residuals_split(residuals) if isinstance(residuals, OutputResiduals) else residuals

    def unfitted(**check):
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.backward_unfitted(*call, residuals=expanded(), **form, **check)

    mainloop = _mainloop(mosaic, spans, hooks, unfitted, interpret=interpret)
    if mainloop == 'mosaic':
        op, ba, _ = admitted()
        return op.run_bound(ba)
    if mainloop == 'triton':
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.backward(*call, residuals=expanded(), rounded=rounded, interpret=interpret,
                                         offset=offset, **form)
    portable, plain = _plain()
    return portable.backward(plain, *call, residuals=expanded(), rounded=rounded, offset=offset, **form)


def _hooks_cotangent(hooks: Hooks, grads: Gradients, query_params: tuple = (), key_params: tuple = ()
                     ) -> Hooks:
    """Pack score, prologue, and initial-state gradients into `hooks`' tree structure."""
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
