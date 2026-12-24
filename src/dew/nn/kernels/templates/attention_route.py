"""Production attention route (`attend`): dispatches forward and backward across Mosaic, Triton, and
portable mainloops, with higher-order derivatives bound through `dew.nn.derivatives.bind`."""

import contextlib
import dataclasses
import functools
import weakref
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
    Kind,
    OutputResiduals,
    Split,
    kept_dtype,
    kinds_of,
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
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side, lowers
from dew.nn.precision import configured_precision, float32_einsum, two_product
from dew.nn.residuals import Residual
from dew.nn.rope import pullback_without_rotation, rotary_pullback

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


@tuning.one_call
def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
           *, scale: float | None = None, natural: bool | None = None, accurate: bool | None = None,
           operand_dtypes: tuple | None = None, in_key: bool = False, stats: bool = False
           ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
    """Scaled dot-product attention over `spans` and `hooks`, differentiable at every order.

    Applies `Hooks.output` to the fp32 output before narrowing to `query.dtype`: in the fast form's Mosaic or
    decode epilogue where the hook allows it (`_epilogue_takes`), else in XLA past the kernel's fp32 output.
    When `stats=True`, returns `(out_fp32, stop_gradient(peak), total)` and rejects output hooks.
    `operand_dtypes` narrows key/value inputs while keeping their gradients unrounded; `in_key` reads values
    from leading key columns.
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
    config = _Config(scale, *run_forms(natural, accurate), narrowed, in_key, _facts.matmul_precision(), wide,
                     stats)
    return _attend(config, query, key, value, spans, hooks)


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
                    hooks: Hooks) -> tuple[jax.Array, tuple[Residuals | OutputResiduals, jax.Array | None]]:
    """Differentiated forward returning checkpoint-named residuals for the backward pass: the attention's,
    and the output hook's input (the kept output, or the one beside split sums) where there is a hook."""
    output = hooks.output
    kept, _, launch = _planned(*config.narrowed(query, key, value), spans, hooks, config, residuals=True)
    out, peak, total, anchors, split = launch()
    if kept is Kept.OUTPUT:
        # The output as it leaves, a hook's fp32 input too: D and the hook's derivative read the one array,
        # under a block's replay too: its split form's transposed fp32 copy cost a looped hybrid's step 7
        # fusions with no lower peak (row 16844).
        out, peak, total = checkpoint_name((out, peak, total), Residual.ATTENTION_KEPT)
        saved = OutputResiduals(out, peak, total)
    else:
        out, saved = checkpoint_name((out, (peak, total, anchors, split)), Residual.ATTENTION_KEPT)
    before = out if output.fn is not None else None
    if output.fn is not None:
        out = output_hooked_rows(out, output.fn, output.sides).astype(query.dtype)
    return out, (saved, before)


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
    selection.Kernel[_Pass]('portable', (), generic=True, portable=True),
), preferred=lambda case: 'mosaic' if case.on_mosaic else 'portable')
"""Attention mainloop selector: Mosaic (GPU/TPU), Triton (GPU fallback), or portable JAX."""


def _mainloop(mosaic: Callable[[], selection.Refusal | None], spans: KeySpans, hooks: Hooks, unfitted, *,
              interpret: bool = False, published: bool = True) -> str:
    """Select the first eligible mainloop, running each backend's admission checks lazily."""
    @functools.cache
    def triton() -> selection.Refusal | None:
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.refused(spans, hooks) or unfitted(certified=not interpret)

    gpu = interpret or on_gpu()
    case = _Pass(gpu, gpu or generation.backend() == "tpu", functools.cache(mosaic), triton)
    return (selection.select if published else selection.decided)(MAINLOOP, case).kernel


_EPILOGUE_HOOKS: weakref.WeakValueDictionary[int, Callable] = weakref.WeakValueDictionary()
"""The output hooks' functions declared entrywise at every extent of their tiles (`epilogue_hook`), each by
its identity, so an unhashable callable is asked of as any other."""


def epilogue_hook[F: Callable](fn: F) -> F:
    """Declare `fn`, an output hook's function, entrywise at every extent of its tiles: each entry of its
    result its output's and sides' entries' alone, by arithmetic that reads none of their extents. A fast
    form's epilogue replays such a hook on its padded and blocked tiles as XLA applies it to the logical
    output (`_epilogue_takes`); no trace can show it of a hook that branches on its tiles' shapes. Returns
    `fn`."""
    _EPILOGUE_HOOKS[id(fn)] = fn
    return fn


def declared_entrywise(fn: Callable | None) -> bool:
    """Whether `fn`, an output hook's function (or a prepared one's source, `tuning.Prepared`), is declared
    entrywise at every extent (`epilogue_hook`): a model's gate, which a call may apply in any layout of its
    rows and in its epilogue."""
    fn = fn.source if isinstance(fn, tuning.Prepared) else fn
    return fn is not None and _EPILOGUE_HOOKS.get(id(fn)) is fn


def _epilogue_takes(output: Hook, rows: tuple[int, ...], width: int) -> bool:
    """Whether an inference call's epilogue may apply `output` in place of XLA past the fp32 output: its
    function declared entrywise at every extent (`epilogue_hook`), its program at XLA's logical tile, a row's
    and head's `[Q, Dv]` (`output_hooked`), entrywise as its trace shows it
    (`attention_mosaic_program.output_program`), each side whole along every axis of its kind (an epilogue
    reads a side's tile at its own origins and broadcasts none), and every primitive of it lowered by Mosaic
    GPU (`hooks.lowers`). A hook its probes cannot trace stays in XLA."""
    from dew.nn.kernels.templates import attention_mosaic_program

    fn = output.fn
    if fn is None or not declared_entrywise(fn):
        return False
    batch, queries, heads = rows
    extents = {"batch": batch, "queries": queries, "heads": heads, "width": width}
    if any(tuple(extents.get(axis, -1) for axis in side.axes) != tuple(side.value.shape)
           for side in output.sides):
        return False
    kinds = kinds_of(output.sides)
    dtypes = tuple(kept_dtype(side.value.dtype) for side in output.sides)
    closed, entrywise = attention_mosaic_program.output_program(fn, kinds, dtypes, (queries, width))
    if closed is None or not entrywise:
        return False
    tiles = (jax.ShapeDtypeStruct((queries, width), jnp.float32),
             *(jax.ShapeDtypeStruct(() if kind == Kind.HEAD else (queries, width), dtype)
               for kind, dtype in zip(kinds, dtypes, strict=True)))

    def hooked(out, *sides):
        return fn(out, *sides)

    with contextlib.suppress(TypeError, ValueError):
        return lowers(hooked, tiles, generation.gpu_target(), None)
    return False


def _planned(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool, published: bool = True):
    """Return the saved form, whether the kernel holds the query prologue, and the selected launch. A call
    of no residuals launches to its hooked output: the fast form's decode launches and the Mosaic ones whose
    walk the hook leaves as it is apply its output hook in their epilogues (`walks_fused`), the rest past
    their fp32 output; a call with residuals launches to the output before its hook."""
    output = hooks.output
    hooks = dataclasses.replace(hooks, output=NO_HOOK)
    call = query, key, value, spans, hooks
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
    # An inference call's epilogue applies the hook to the fp32 output in its registers and stores the hooked
    # output alone; a training call keeps the fp32 output its backward reads, the hook in XLA past it.
    @functools.cache
    def fused() -> bool:
        return (output.fn is not None and kept is Kept.NONE and not config.accurate
                and _epilogue_takes(output, query.shape[:3], value.shape[3]))

    def taken() -> Hooks:
        return dataclasses.replace(hooks, output=output) if fused() else hooks

    def finished(launch, hooked: bool = False):
        if residuals or output.fn is None or hooked:
            return launch
        return lambda: output_hooked_rows(launch(), output.fn, output.sides).astype(query.dtype)

    @functools.cache
    def binding(fuse: bool):
        from dew.nn.kernels.templates import attention_mosaic

        return attention_mosaic.bind_forward(query, key, value, spans, taken() if fuse else hooks,
                                             residuals=kept, in_key=config.in_key, accurate=config.accurate,
                                             out_dtype=None if fuse else config.out_dtype, **form)

    @functools.cache
    def walks_fused() -> bool:
        # The Mosaic epilogue takes the hook where its walk derives the tiles it derives without it, or tiles
        # priced no slower: the hook's registers can cost the walk tiles (an sm103 gated d256 forward's two
        # consumers to one), which the hook's XLA pass it saves need not repay.
        if not fused():
            return False
        target = generation.gpu_target()
        (op, ba), (plain_op, plain_ba) = binding(fuse=True), binding(fuse=False)
        walk, plain = op.derived(ba, target), plain_op.derived(plain_ba, target)
        if walk is None or plain is None or walk == plain:
            return walk is not None
        prices = op.price_config(ba, walk, target), plain_op.price_config(plain_ba, plain, target)
        return prices[0] is not None and prices[1] is not None and prices[0] <= prices[1]

    @functools.cache
    def decode_step() -> Callable | None:
        # A decode step's output is its query's dtype, its output hook fused in its merge: its packed walks
        # planned once and run as planned, or none where they derive no config, the call then the regular
        # forward's to admit; none of packed keys' bits (`KeySpans.bits`), whose rows its packing keeps not.
        from dew.nn.kernels.templates import attention_decode

        if not (kept is Kept.NONE and spans.bits is None and (config.out_dtype is None or fused())
                and attention_decode.serves(query, key, taken(), natural=config.natural,
                                            target=generation.gpu_target())):
            return None
        return attention_decode.stepped(query, key, value, spans, taken(), scale=config.scale,
                                        in_key=config.in_key, accurate=config.accurate)

    def mosaic():
        if decode_step() is not None:
            return None
        op, ba = binding(fuse=walks_fused())
        target = generation.gpu_target()
        return op.declined(ba, target) or op.uncertified(ba, target, checked=True)

    @functools.cache
    def triton():
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.bind_forward(*call, residuals=kept, out_dtype=config.out_dtype,
                                             accurate=config.accurate, **form)

    mainloop = _mainloop(mosaic, spans, hooks, lambda **check: triton()[0](**check), published=published)
    if mainloop == "mosaic":
        if (step := decode_step()) is not None:
            return kept, False, finished(step, fused())
        op, ba = binding(fuse=walks_fused())
        return kept, op.query_mod is not None, finished(functools.partial(op.run_bound, ba), walks_fused())
    if mainloop == "triton":
        return kept, False, finished(triton()[1])

    def portable():
        module, tiles = _plain()
        return module.xla_mainloop(tiles, *call, residuals=residuals, out_dtype=config.out_dtype,
                                   accurate=config.accurate, **form)

    return Kept.SPLIT if residuals else Kept.NONE, False, finished(portable)


def holds_prologue(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                   in_key: bool = False) -> bool:
    """Whether both primal and training Mosaic forwards fuse `hooks.query` inside the kernel."""
    if hooks.query.fn is None:
        return False
    config = _Config(None, *run_forms(), None, in_key, _facts.matmul_precision())
    return all(_planned(query, key, value, spans, hooks, config, residuals=kept, published=False)[1]
               for kept in (False, True))


def holds_backward_rotary(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                          hooks: Hooks) -> tuple[bool, bool]:
    """Whether Mosaic backward stores absorb inverse-RoPE + scale pullback for `(hooks.query, hooks.key)`."""
    natural, accurate = run_forms()
    if accurate or generation.backend() != "gpu":
        return False, False
    q_rot, k_rot = rotary_pullback(hooks.query), rotary_pullback(hooks.key)
    if q_rot is None and k_rot is None:
        return False, False
    if generation.kernel_named(generation.Choice.ATTENTION_MAINLOOP) not in (None, "mosaic"):
        return False, False
    from dew.nn.kernels.templates import attention_mosaic_scores

    plain_hooks = dataclasses.replace(hooks, query=NO_HOOK, key=NO_HOOK, output=NO_HOOK)
    return attention_mosaic_scores.backward_rotary_held(
        query, key, value, spans, plain_hooks, natural=natural, query_rotary=q_rot, key_rotary=k_rot)


@overload
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: Literal[False]) -> jax.Array: ...


@overload
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: Literal[True]) -> tuple[jax.Array, *Residuals]: ...


@tuning.one_call
def _forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
             config: _Config, *, residuals: bool):
    _, _, launch = _planned(query, key, value, spans, hooks, config, residuals=residuals)
    return launch()


def rounded(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks) -> jax.Array:
    """Run an anchored quantized forward (`Hooks.rounds`) at unit logit scale, its output hook taking the
    fp32 output (`_planned`: a launch with residuals stops before the hook)."""
    output = hooks.output
    wide = None if output.fn is None else jnp.promote_types(query.dtype, jnp.float32).name
    out = _forward(query, key, value, spans, hooks, _Config(1.0, *run_forms(), None, out_dtype=wide),
                   residuals=True)[0]
    return out if output.fn is None else output_hooked_rows(out, output.fn, output.sides).astype(query.dtype)


def _hook_angles_live(operands: tuple, live: tuple) -> tuple[bool, bool]:
    """Whether `operands[4]` (`Hooks`)'s query or key angle sides (`sides[-2:]`) carry live cotangents."""
    live_set = frozenset(live)
    hooks: Hooks = operands[4]
    prefix = sum(len(jax.tree.leaves(op)) for op in operands[:4])
    before_q = prefix + sum(len(jax.tree.leaves(field))
                            for field in (hooks.score, hooks.initial, hooks.output, hooks.drop))
    q_leaves = len(jax.tree.leaves(hooks.query))
    q_angles = len(jax.tree.leaves(hooks.query.sides[-2:])) if len(hooks.query.sides) >= 2 else 0
    q_live = any(idx in live_set for idx in range(before_q + q_leaves - q_angles, before_q + q_leaves))
    before_k = before_q + q_leaves
    k_leaves = len(jax.tree.leaves(hooks.key))
    k_angles = len(jax.tree.leaves(hooks.key.sides[-2:])) if len(hooks.key.sides) >= 2 else 0
    k_live = any(idx in live_set for idx in range(before_k + k_leaves - k_angles, before_k + k_leaves))
    return q_live, k_live


def _attend_backward(config: _Config, kept: tuple[Residuals | OutputResiduals, jax.Array | None],
                     operands: tuple, dout: jax.Array, live: tuple) -> tuple:
    """Compute cotangents for the live inputs of `attend`: an output hook's pulled back at fp32 from the input
    `_attend_forward` kept for it, then the attention's."""
    query, key, value, spans, hooks = operands
    q_angles_live, k_angles_live = _hook_angles_live(operands, live)
    saved, before = kept
    output, hooks = hooks.output, dataclasses.replace(hooks, output=NO_HOOK)
    pulled_output = zero_from_primal(output)
    if before is not None:
        # Pulled back at fp32 whatever dtype the output was kept in, so a cotangent past the call's dtype's
        # largest reaches the launch lowered into range (`_by_range`), never narrowed to infinity first.
        _, pull = jax.vjp(lambda out, hook: output_hooked_rows(out, hook.fn, hook.sides).astype(query.dtype),
                          before.astype(jnp.promote_types(before.dtype, jnp.float32)), output)
        dout, pulled_output = pull(dout.astype(query.dtype))
    narrow_query, narrow_key, narrow_value = config.narrowed(query, key, value)
    query_only = live == (0,)
    q_rot = None if config.accurate else rotary_pullback(hooks.query, angles_live=q_angles_live)
    k_rot = (None if config.accurate or query_only
             else rotary_pullback(hooks.key, angles_live=k_angles_live))
    offset = None
    if config.stats:
        # A cotangent on the denominator takes `total` times it off D (`gradients`' `offset`); the held
        # maximum's takes nothing.
        dout, _, dtotal = dout
        total = saved.total if isinstance(saved, OutputResiduals) else saved[1]
        offset = dtotal.astype(jnp.float32) * total.astype(jnp.float32)

    fused_rotary: list[tuple[bool, bool]] = []

    def backward(cotangent):
        out, absorbed = _backward(narrow_query, narrow_key, narrow_value, spans, hooks, cotangent,
                                  residuals=saved, scale=config.scale, natural=config.natural,
                                  accurate=config.accurate, rounded=config.operand_dtypes is None,
                                  query_only=query_only, interpret=False, offset=offset,
                                  query_rotary=q_rot, key_rotary=k_rot, return_rotary=True)
        fused_rotary.append(absorbed)
        return out

    narrowed = not config.stats and narrow_query.dtype != dout.dtype
    grads = _by_range(backward, dout, narrow_query.dtype) if narrowed else backward(dout)
    fused_q, fused_k = fused_rotary[0]
    if query_only:
        dq = grads.query if isinstance(grads, Gradients) else grads
        # Only q is live: no parameter gradient (including key prologue or initial state) may depend
        # on the omitted dK/dV walk. Differentiate the query prologue in its original units.
        if hooks.query.fn is not None:
            if fused_q:
                dq, _ = pullback_without_rotation(narrow_query, hooks.query, dq)
            else:
                def applied(q):
                    return prologued(q, hooks.query.fn, hooks.query.sides)
                transformed, pull = jax.vjp(applied, narrow_query)
                dq, = pull(dq.astype(transformed.dtype))
        return (dq.astype(query.dtype),)
    # The mainloops' gradients are of the query and key under their prologues, which each takes where it
    # loads them, of the operands as the forward took them (`narrowed`); the prologues' own pullbacks run
    # here, in XLA, beside their neighbours, at those operands (skipping inverse RoPE + scale where the
    # attention backward store already absorbed it).
    if not isinstance(grads, Gradients):
        raise TypeError("a full attention pullback must return its parameter gradients")
    dquery, q_hook = _pulled(narrow_query, hooks.query, grads.query, rotary_absorbed=fused_q)
    dkey, k_hook = _pulled(narrow_key, hooks.key, grads.key, rotary_absorbed=fused_k)
    sides = tuple(Side(grad if jnp.issubdtype(side.value.dtype, jnp.inexact)
                       else zero_from_primal(side.value), side.axes)
                  for side, grad in zip(hooks.score.sides, grads.score_params, strict=True))
    inputs, hooked = with_gradients_formed(
        (dquery.astype(query.dtype), dkey.astype(key.dtype), grads.value.astype(value.dtype)),
        Hooks(query=q_hook, key=k_hook, score=Hook(hooks.score.fn, sides), initial=grads.initial,
              output=pulled_output, drop=zero_from_primal(hooks.drop), rounds=hooks.rounds))
    leaves = jax.tree.leaves((*inputs, zero_from_primal(spans), hooked))
    return tuple(leaves[index] for index in live)


def _by_range(backward: Callable, dout: jax.Array, dtype):
    """An fp32 hooked `dout` taken by `dtype` launches with no entry overflowing: lowered by a power of two
    (`_lift`) where its largest passes `dtype`'s, its gradients raised back. A `dtype` narrower in range than
    fp32 (fp16's) also flushes entries below its smallest normal, which a second launch takes raised into
    range; one holding fp32's exponents (bf16) rounds their mantissas alone, as FlashAttention's backward
    takes an fp32 output hook's cotangent, so it launches once."""
    from dew.nn.kernels.templates.attention_algebra import once

    lift = jnp.maximum(_lift(dout, dtype), 0)
    scaled = shifted(dout, -lift)

    def merge(main, tail=None, *, power=lift):
        if not jnp.issubdtype(main.dtype, jnp.floating):
            return main
        wide = jnp.promote_types(main.dtype, jnp.float32)
        raised = shifted(main.astype(wide), lift)
        if tail is not None:
            raised = raised + shifted(tail.astype(wide), power)
        return raised.astype(main.dtype)

    narrow, wide = jnp.finfo(dtype), jnp.finfo(dout.dtype)
    if narrow.maxexp >= wide.maxexp and narrow.minexp <= wide.minexp:
        # Keep the launch's own buffers where nothing is lowered (`once`: no copy on the common side).
        return once(lift != 0, lambda tree: jax.tree.map(merge, tree), backward(scaled))
    held = jnp.abs(scaled) >= narrow.smallest_normal
    first = backward(jnp.where(held, scaled, 0))
    active = jnp.any(~held & (dout != 0))

    def rest(carried):
        flushed = jnp.where(held, 0, dout)
        power = _lift(flushed, dtype)
        tail = backward(shifted(flushed, -power))
        return jax.tree.map(functools.partial(merge, power=power), carried, tail)

    def correct(carried):
        return jax.lax.cond(active, rest, lambda tree: jax.tree.map(merge, tree), carried)

    # Keep the launch's own buffers when nothing needs rescaling. A conditional
    # returning an empty tail still writes a full tree of zeros on that path.
    return once(active | (lift != 0), correct, first)


def _lift(dout: jax.Array, dtype) -> jax.Array:
    """Power-of-two exponent shifting `dout`'s max finite magnitude one binade below `dtype`'s max."""
    largest = jnp.max(jnp.where(jnp.isfinite(dout), jnp.abs(dout), 0), initial=0)
    power = jnp.where(largest > 0, binade_of(largest) + 2 - jnp.finfo(dtype).maxexp, 0)
    return jax.lax.stop_gradient(power)


def _pulled(operand: jax.Array, hook: Hook, cotangent: jax.Array, *,
            rotary_absorbed: bool = False) -> tuple[jax.Array, Hook]:
    """Pull back the operand and its hook together, including integer sides' float0 tangents."""
    if hook.fn is None:
        return cotangent, NO_HOOK
    if rotary_absorbed:
        dx, d_weights = pullback_without_rotation(operand, hook, cotangent)
        sides = (*(Side(dw, side.axes) for dw, side in zip(d_weights, hook.sides[:-2], strict=True)),
                 *(zero_from_primal(side) for side in hook.sides[-2:]))
        return dx, Hook(hook.fn, sides)
    _, pull = jax.vjp(lambda x, h: prologued(x, h.fn, h.sides), operand, hook)
    return pull(cotangent.astype(operand.dtype))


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
        kept = saved[0]
        peak, total = (kept.peak, kept.total) if isinstance(kept, OutputResiduals) else kept[:2]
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
                # An output hook takes the fp32 output and its result rounds to the query's dtype.
                return reference(nq, nk, nv, spans, widened_hooks, scale=scale, rounded_to=rounded_to,
                                 out_dtype=None if hooks.output.fn is not None else config.out_dtype)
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


@overload
def _backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate, rounded,
              interpret, query_only, offset=None, query_rotary=None, key_rotary=None,
              return_rotary: Literal[True]) -> tuple[Gradients | jax.Array, tuple[bool, bool]]: ...


@overload
def _backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate, rounded,
              interpret, query_only, offset=None, query_rotary=None, key_rotary=None,
              return_rotary: Literal[False] = False) -> Gradients | jax.Array: ...


@tuning.one_call
def _backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate, rounded,
              interpret, query_only, offset=None, query_rotary=None, key_rotary=None,
              return_rotary: bool = False):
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

    @functools.cache
    def expanded():
        return output_residuals_split(residuals) if isinstance(residuals, OutputResiduals) else residuals

    @functools.cache
    def triton():
        from dew.nn.kernels.templates import attention_triton

        return attention_triton.bind_backward(*call, residuals=expanded(), rounded=rounded,
                                              interpret=interpret, offset=offset, **form)

    mainloop = _mainloop(mosaic, spans, hooks, lambda **check: triton()[0](**check), interpret=interpret)
    if mainloop == "mosaic":
        from dew.nn.kernels.templates import attention_mosaic_scores

        op, ba, _ = admitted()
        op, ba = attention_mosaic_scores.with_rotary_pullback(
            op, ba, query_rotary=query_rotary, key_rotary=None if query_only else key_rotary)
        out = op.run_bound(ba)
        absorbed = (op.query_rotary is not None, op.key_rotary is not None)
        return (out, absorbed) if return_rotary else out
    if mainloop == "triton":
        out = triton()[1]()
        return (out, (False, False)) if return_rotary else out
    portable, plain = _plain()
    out = portable.backward(plain, *call, residuals=expanded(), rounded=rounded, offset=offset, **form)
    return (out, (False, False)) if return_rotary else out
