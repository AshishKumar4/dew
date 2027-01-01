"""The normalizations Dew's modules share: RMS (`rms_normalized`, a residual stream's
`stream_rms_normalized`, a gated one), group, L2 and unweighted RMS forms, and their modules (`RMSNorm`,
`LayerNorm`, `GroupNorm`); a gated RMS norm's forms (`OutputNorm`), their arithmetic (`gated_norm_rows`),
a launch's row epilogue of them (`norm_row_hook`) and their portable application (`output_normed`), the
recurrences' and the layers' alike. The RMS and group forms take their statistics in at least float32 by
default (`normalized_in_fp32`), the RMS ones in the input's dtype where a caller asks; L2 computes in its
input's.
"""

import dataclasses
import enum
import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn, struct
from flax.linen.dtypes import canonicalize_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew._rime import rows_dispatch as _rime_rows
from dew.mesh import mesh_axes

from .activations import GATE_ACTIVATIONS, cast_rounded, logistic, silu
from .dense import Dense
from .derivative_kinds import FieldHook
from .derivatives import Realization, Statement, bind
from .kernels import norm_swiglu
from .parameters import stored_param
from .precision import (
    at_least_fp32,
    float32_dot_general,
    rms_of_total,
    rms_statistics,
    rms_weighted,
    rounded_to,
    spread,
    widened,
    widened_reduction,
)
from .sharding import (
    LogicalAxes,
    constrain,
    declared,
    explicit_spec,
    residual_axes,
    spec_partitions,
    sums_first,
    whole_along,
)
from .weighed_rows import rows_weighed_first


class NormSite(enum.StrEnum):
    """The decoder's norms, each by the module name it is built under
    (`dew.nn.backbones.decoder_block.decoder_norm`), the one place each is named: a block's
    (`DecoderBlock._built_norms`), a cross-attention block's, and the model's own. A `NormSpec` may change
    any of them (`CausalTransformer.norms`)."""

    INPUT = 'input_layernorm'
    POST_ATTENTION = 'post_attention_layernorm'
    ATTENTION_OUTPUT = 'attention_output_norm'
    MLP_OUTPUT = 'mlp_output_norm'
    PER_LAYER_INPUT = 'post_per_layer_input_norm'
    EMBEDDING = 'embedding_layernorm'
    FINAL = 'norm'
    HEAD = 'head_norm'


def normalized_in_fp32(normalize, static_argnums: tuple[int, ...] = ()):
    """Wrap a norm body in `jax.checkpoint` so nothing fp32 is retained.

    The norms reduce in fp32 for bf16 stability, and differentiated as written
    the backward pass would keep two fp32 copies of the activations per norm
    (2.35 GiB on one SimpleDiT step). Saving nothing keeps the arguments (the
    bf16 input, the weight and the bias) and leaves the residuals to the policy
    that recomputes the block (`residuals.RESIDUALS`). The wrapped function
    takes arrays first and static arguments last, so no flax lifting sits
    between the checkpoint and the module; forward values are unchanged.
    """
    return jax.checkpoint(normalize, policy=jax.checkpoint_policies.nothing_saveable,
                          static_argnums=static_argnums)


def _offset_gain(scale: jax.Array, dtype=None) -> jax.Array:
    """RMS adds one in storage precision. Offset layer norm casts to its activation precision first."""
    return 1.0 + jnp.asarray(scale, dtype)


def rms_gain(scale: jax.Array | None, offset: bool) -> jax.Array | None:
    """Apply the offset to a stored scale in its own dtype. A weightless norm has no offset."""
    return _offset_gain(scale) if offset and scale is not None else scale


def _rms_pre_activation(x, scale, epsilon, dtype, scale_offset: bool, scale_after_cast: bool,
                        fp32_statistics: bool, weight_first: bool = False,
                        rounding: Callable = rounded_to, *, inverse=None):
    """RMSNorm value immediately before `activation` and the final cast to `dtype`."""
    weight = rms_gain(scale, scale_offset)
    if fp32_statistics:
        x = widened(x)
        if inverse is None:
            inverse = rms_statistics(x, epsilon)[1]
        normalized = None
    else:
        # The reference rounds every step to the input dtype. XLA fuses the
        # chain and carries fp32 between the ops, so each rounding is explicit.
        inverse = rounding(jax.lax.rsqrt(rounding(
            rounding(jnp.mean(rounding(jnp.square(x), x.dtype), axis=-1, keepdims=True), x.dtype)
            + epsilon, x.dtype)), x.dtype)
        normalized = functools.partial(rounding, dtype=x.dtype)
    after_cast = weight is not None and scale_after_cast
    # The reference casts the activations, then multiplies by its weight: a
    # bf16 product for a bf16 weight, an fp32 one for an fp32 master that the
    # next layer rounds. Rounding in place keeps both roundings under jit,
    # where XLA drops a narrowing cast that a widening one follows, and keeps
    # the weight's product and gradient in fp32.
    rounded = normalized if not after_cast else (
        lambda y: rounding(y if normalized is None else normalized(y), dtype))
    return rms_weighted(x, inverse, weight=weight, rounded=rounded, weight_first=weight_first)


def _rms_body(x, scale, epsilon: float, dtype, scale_offset: bool, scale_after_cast: bool,
              fp32_statistics: bool, activation=None, weight_first: bool = False,
              rounding: Callable = rounded_to, *, inverse=None):
    """Normalize `x` by its root mean square, then apply `scale`."""
    pre = _rms_pre_activation(x, scale, epsilon, dtype, scale_offset, scale_after_cast, fp32_statistics,
                              weight_first=weight_first, rounding=rounding, inverse=inverse)
    y = pre if activation is None else activation(pre)
    after_cast = scale is not None and scale_after_cast
    return (rounding(y, dtype) if after_cast else y).astype(dtype)


def _rms_body_lifted(x, scale, epsilon, act_consts, dtype, scale_offset: bool, scale_after_cast: bool,
                     fp32_statistics: bool, activation, weight_first: bool = False):
    return _rms_body(x, scale, epsilon, dtype, scale_offset, scale_after_cast, fp32_statistics,
                     lambda z: activation(z, *act_consts), weight_first)


_xla_rms_normalized_static = normalized_in_fp32(_rms_body, static_argnums=(2, 3, 4, 5, 6, 7, 8))
_xla_rms_normalized_dynamic = normalized_in_fp32(_rms_body, static_argnums=(3, 4, 5, 6, 7, 8))
_xla_rms_lifted_static = normalized_in_fp32(_rms_body_lifted, static_argnums=(2, 4, 5, 6, 7, 8, 9))
_xla_rms_lifted_dynamic = normalized_in_fp32(_rms_body_lifted, static_argnums=(4, 5, 6, 7, 8, 9))


def _xla_rms_normalized(x, scale, epsilon, dtype, scale_offset: bool, scale_after_cast: bool,
                        fp32_statistics: bool, activation=None, weight_first: bool = False, *,
                        act_consts: tuple = ()):
    """`_rms_body` as the module calls it: its residuals recomputed (`normalized_in_fp32`), keeping
    Python-scalar `epsilon` static so compiled HLO matches base and routing traced/array `epsilon`
    and lifted activation operands dynamically."""
    dyn_eps = norm_swiglu.is_dynamic_epsilon(epsilon)
    if act_consts:
        call = _xla_rms_lifted_dynamic if dyn_eps else _xla_rms_lifted_static
        return call(x, scale, epsilon, act_consts, dtype, scale_offset, scale_after_cast, fp32_statistics,
                    activation, weight_first)
    call = _xla_rms_normalized_dynamic if dyn_eps else _xla_rms_normalized_static
    return call(x, scale, epsilon, dtype, scale_offset, scale_after_cast, fp32_statistics,
                activation, weight_first)


def _lift_activation(activation, stream_aval: jax.ShapeDtypeStruct, scale, epsilon, dtype,
                     scale_offset: bool, scale_after_cast: bool, fp32_statistics: bool,
                     weight_first: bool):
    """Lift traced, device, or non-scalar array operands captured by `activation` into explicit dynamic
    operands traced at the exact pre-activation aval through `rows_dispatch.analyze_activation`."""
    if activation is None:
        return None, ()
    scale_aval = None if scale is None else jax.ShapeDtypeStruct(scale.shape, scale.dtype)
    eps_aval = (jax.ShapeDtypeStruct(epsilon.shape, epsilon.dtype)
                if norm_swiglu.is_dynamic_epsilon(epsilon) else epsilon)
    pre_aval = jax.eval_shape(
        lambda a, s, e: _rms_pre_activation(a, s, e, dtype, scale_offset, scale_after_cast,
                                            fp32_statistics, weight_first=weight_first),
        stream_aval, scale_aval, eps_aval)
    analyzed = _rime_rows.analyze_activation(activation, pre_aval.shape, pre_aval.dtype)
    return analyzed.fn, analyzed.operands


def rms_normalized(x, scale, epsilon: float, dtype, scale_offset: bool, scale_after_cast: bool,
                   fp32_statistics: bool, *, implementation: str = 'auto', axes=None,
                   weight_first: bool = False):
    """Normalize the last axis and apply an optional vector weight.

    `scale_offset` adds one to the stored weight; `scale_after_cast` rounds
    the normalized activation before multiplying and rounds the product
    again; `weight_first` folds the weight into the inverse RMS before the
    rows, as Flax's `nn.RMSNorm` associates it (`x * (inverse * weight)`, Dew's
    own `(x * inverse) * weight`), with no cast between.
    `fp32_statistics=False` retains the input-dtype arithmetic.
    `implementation` selects the generation's measured kernel by default;
    off a GPU, 'rime' too runs XLA's arithmetic. The fused VJP retains only the
    narrow input, weight and per-row mean square, not fp32 activations.
    Unsupported variants run the checkpointed XLA reference instead
    (`norm_swiglu.rms_kernel`), including float64 and input-dtype statistics.
    `axes`, `x`'s logical axes, place the kernel's rows on a mesh; without
    them a split mesh runs XLA.
    """
    return stream_rms_normalized(x, None, scale, epsilon, dtype, scale_offset, scale_after_cast,
                                 fp32_statistics, implementation=implementation, axes=axes,
                                 weight_first=weight_first, stream_out=False)[1]


def _xla_norm[T](implementation: str, call: Callable[..., T],
                 *operands: jax.typing.ArrayLike | None) -> T:
    """Keep an explicit XLA norm choice off Stage 5 `rime.row_norm_fwd` recognition on XLA CUDA targets."""
    from .kernels import generation, selection

    if implementation == 'xla' or selection.forced(generation.Choice.RMS_NORM) == 'xla':
        from dew._rime.composites.common import xla_passthrough

        return xla_passthrough(call, *operands)
    return call(*operands)


def _xla_bound_norm(implementation: str, portable: Callable, inputs: tuple, epsilon, scale, *,
                    act_consts: tuple = ()):
    """Bind and dispatch an XLA norm keeping `scale` as the last operand (`derivatives.bind`'s
    parameter barrier), keeping scalar `epsilon` static so base HLO and cache keys stay unchanged,
    and carrying traced/array `epsilon` and lifted activation operands dynamically before `scale`."""
    if norm_swiglu.is_dynamic_epsilon(epsilon):
        body, operands = portable, (*inputs, *act_consts, epsilon, scale)
    else:
        def body(*args):
            return portable(*args[:-1], epsilon, args[-1])
        operands = (*inputs, *act_consts, scale)
    call = bind(Statement("test_a_bound_launch_holds_every_order", meaning=body),
                Realization(body, launch=True))
    return _xla_norm(implementation, call, *operands)


@rows_weighed_first
def stream_rms_normalized(x, branch, scale, epsilon: float, dtype, scale_offset: bool,
                          scale_after_cast: bool, fp32_statistics: bool, *, implementation: str = 'auto',
                          axes=None, activation=None, weight_first: bool = False,
                          stream_out: bool = True):
    """A pre-norm block's seam: the residual stream `x` plus `branch` (None
    adds nothing) and that stream's `rms_normalized`, as `(stream, normed)`.

    The caller carries the returned stream on, so the fused kernel
    (`norm_swiglu.stream_rms_norm`) owns both ends of the norm: its forward
    reads the two addends once and writes the sum beside the norm, and its
    reverse adds the stream's own cotangent to the norm's in the same pass.
    XLA's add and norm are the portable path and the oracle. `activation`
    (None for none) runs on the norm before its last cast, in the launch where
    it is an element program of its entry (`rows_dispatch.epilogue_programs`),
    else on XLA's path.
    `weight_first` as `rms_normalized`'s.

    An `Injected` branch is a hyper-connection's write joining a grouped
    seam: the streams `x` `[..., groups, features]` plus the write, each
    group's norm under `scale`, a weight row a group; the fused launch reads
    each stream, the write's output and its injections once, the write never
    formed whole.
    """
    if weight_first and scale_after_cast and scale is not None:
        raise ValueError("a weight folded into the inverse (weight_first) multiplies before any cast; "
                         "scale_after_cast multiplies after one")
    x, total = x if isinstance(x, Squared) else (x, None)
    output, injection = (branch.output, branch.injection) if isinstance(branch, Injected) else (branch, None)
    if injection is not None:
        # Match gated_write before choosing the launch. It can widen its inputs on load,
        # but a wider write must already have rounded to the stream's dtype. Rime takes
        # the injection as fp32, so keep its rounding through that second conversion.
        if jnp.result_type(x, output) != x.dtype:
            output = output.astype(x.dtype)
        if jnp.result_type(x, injection) != x.dtype:
            injection = rounded_to(injection, x.dtype).astype(x.dtype)
    plain_seam = (stream_out and branch is None and total is None
                  and not norm_swiglu.is_dynamic_epsilon(epsilon))
    chosen = norm_swiglu.rms_kernel(implementation, x, scale, dtype, fp32_statistics, branch=output,
                                    inject=injection, axes=axes, epilogue=activation,
                                    supplied_total=total is not None and branch is None,
                                    weight_offset=scale_offset, after_cast=scale_after_cast,
                                    weight_first=weight_first, epsilon=epsilon, stream_out=plain_seam)

    n_inj = 0 if injection is None else 1

    def _make_portable(act_fn):
        def portable(x, branch, *rest):
            from .hyper_connections import gated_write  # the streams' module reads this one's norms

            injected = rest[:n_inj]
            lifted = rest[n_inj:-2]
            eps, scale = rest[-2], rest[-1]
            stream = (x if branch is None else x + branch if not injected
                      else gated_write(x, injected[0], branch))
            return stream, _xla_rms_normalized(stream, scale, eps, dtype, scale_offset, scale_after_cast,
                                               fp32_statistics, act_fn, weight_first, act_consts=lifted)
        return portable

    if chosen == 'rime':
        dyn_eps = norm_swiglu.is_dynamic_epsilon(epsilon)
        if branch is None and (total is not None or dyn_eps):
            def _rime_body(rows, sc, e):
                return _rms_body(rows, sc, e, dtype, scale_offset, scale_after_cast,
                                 fp32_statistics=True, activation=activation, weight_first=weight_first)

            body = _rime_body if dyn_eps else functools.partial(_rime_body, e=epsilon)
            return x, norm_swiglu.rms_norm(x, scale, epsilon, dtype, scale_offset, scale_after_cast,
                                           body, axes=axes, total=total, epilogue=activation,
                                           weight_first=weight_first)
        portable = _make_portable(activation)
        return norm_swiglu.stream_rms_norm(
            x, output, scale, epsilon, dtype, scale_offset, scale_after_cast,
            lambda *args: portable(*args[:-1], epsilon, args[-1]), inject=injection, axes=axes,
            weight_first=weight_first, epilogue=activation, stream_out=plain_seam)
    stream_dt = (x.dtype if output is None or injection is not None
                 else jnp.result_type(x.dtype, output.dtype))
    act_fn, act_consts = _lift_activation(
        activation, jax.ShapeDtypeStruct(x.shape, stream_dt), scale, epsilon, dtype,
        scale_offset, scale_after_cast, fp32_statistics, weight_first)
    # The weight's gradient, a reduction over every row, through the rule (a launch of its meaning,
    # `derivatives.bind`): XLA otherwise put it off to the step's end, each layer's normalized rows held to it
    # (DeepSeek V4's `q_a_norm`, an fp32 `[rows, 1024]` a layer, row 6027).
    inputs = (x, output) if injection is None else (x, output, injection)
    return _xla_bound_norm(implementation, _make_portable(act_fn), inputs, epsilon, scale,
                           act_consts=act_consts)


@rows_weighed_first
def collapsed_rms_normalized(streams, pre, scale, epsilon: float, dtype, scale_offset: bool,
                             scale_after_cast: bool, fp32_statistics: bool, *, implementation: str = 'auto',
                             axes=None, activation=None, weight_first: bool = False):
    """A hyper-connection's read of its streams and the read's norm, `(read, normed)`: the streams
    `[..., H, D]` collapsed by `pre` `[..., H]` (`hyper_connections.collapse_by`: fp32, rounded once to their
    dtype) and the read's `rms_normalized`. The fused kernel (`norm_swiglu.collapsed_rms_norm`) reads each
    stream once and writes the read beside its norm, its reverse forming the streams' and `pre`'s cotangents,
    the read's own joining the norm's, in its pass; XLA's collapse and norm are the portable path and the
    oracle. `axes` are the read's logical axes; the kernel runs wherever its map runs whole rows, a mesh
    splitting the streams or their features among them (`norm_swiglu.collapsed_rms_kernel`). `activation`
    and `weight_first` as `stream_rms_normalized`'s."""
    from .hyper_connections import collapse_by  # the streams' module reads this one's norms

    if weight_first and scale_after_cast and scale is not None:
        raise ValueError("a weight folded into the inverse (weight_first) multiplies before any cast; "
                         "scale_after_cast multiplies after one")
    chosen = norm_swiglu.collapsed_rms_kernel(implementation, streams, pre, scale, dtype, fp32_statistics,
                                              axes=axes, epilogue=activation, weight_offset=scale_offset,
                                              after_cast=scale_after_cast, weight_first=weight_first,
                                              epsilon=epsilon)

    def _make_portable(act_fn):
        def portable(streams, pre, *rest):
            lifted, eps, scale = rest[:-2], rest[-2], rest[-1]
            read = collapse_by(pre, streams)
            return read, _xla_rms_normalized(read, scale, eps, dtype, scale_offset, scale_after_cast,
                                             fp32_statistics, act_fn, weight_first, act_consts=lifted)
        return portable

    if chosen == 'rime':
        each = norm_swiglu.collapsed_weights(streams, pre)
        portable = _make_portable(activation)
        return norm_swiglu.collapsed_rms_norm(
            streams, each, scale, epsilon, dtype, scale_offset, scale_after_cast,
            lambda streams, pre, scale: portable(streams, pre, epsilon, scale), axes=axes,
            weight_first=weight_first, epilogue=activation)
    read_shape = (*streams.shape[:-2], streams.shape[-1])
    act_fn, act_consts = _lift_activation(
        activation, jax.ShapeDtypeStruct(read_shape, streams.dtype), scale, epsilon, dtype,
        scale_offset, scale_after_cast, fp32_statistics, weight_first)
    # The weight's gradient through the rule, as `stream_rms_normalized`'s.
    return _xla_bound_norm(implementation, _make_portable(act_fn), (streams, pre), epsilon, scale,
                           act_consts=act_consts)


class Injected(NamedTuple):
    """A grouped seam's branch written into each of its groups (`RMSNorm.seam`): `output` `[..., features]`,
    a row of each group, times each group's `injection` `[..., groups]`, their product formed in the stream's
    dtype, each widened to it first, as the fused launch forms it (in fp32, rounded to the stream's) and a
    hyper-connection's write forms it (`dew.nn.hyper_connections.gated_write`): fp32 streams take a 16-bit
    write's product unrounded."""

    output: jax.Array
    injection: jax.Array


@rows_weighed_first
def gated_rms_normalized(x, gate, scale, epsilon: float, dtype, activation: str, *,
                         implementation: str = 'auto', axes=None, form: str = 'gate after'):
    """Qwen3-Next's gated norm (`Qwen3NextRMSNormGated`,
    modeling_qwen3_next.py:57-74): `x` normalized in fp32, times `scale`,
    times `activation(gate)` ('silu' or 'sigmoid'), cast once to `dtype`; of
    another `form` (`OutputNorm.form`), Mamba-2's (`gated_norm_rows`).
    The fused kernel (`norm_swiglu.gated_rms_norm`) reads both inputs once a
    pass; XLA's arithmetic is the portable path and the oracle. `axes`, the
    inputs' logical axes, place the kernel's rows on a mesh.
    """
    def portable(x, gate, eps, scale):
        wide = at_least_fp32(x.dtype)
        x = x.astype(wide)
        if form != 'gate after':
            norm = OutputNorm(eps, activation, gate_first=form.startswith('gate first'),
                              rounded=form.endswith('rounded'))
            activate = GATE_ACTIVATIONS[activation]
            rows = gated_rows(norm, x, gate.astype(wide), activate=activate)
            return gated_norm_rows(norm, rows, rms_statistics(rows, eps)[1], gate.astype(wide), scale,
                                   dtype, activate=activate)
        weight = None if scale is None else scale.astype(wide)
        activated = GATE_ACTIVATIONS[activation](gate.astype(wide))
        return rms_weighted(x, rms_statistics(x, eps)[1], weight=weight, gate=activated).astype(dtype)

    chosen = norm_swiglu.gated_rms_kernel(implementation, x, gate, scale, dtype, activation, axes=axes,
                                          form=form, epsilon=epsilon)
    if chosen == 'rime':
        body = ((lambda x, gate, scale, e: portable(x, gate, e, scale))
                if norm_swiglu.is_dynamic_epsilon(epsilon)
                else (lambda x, gate, scale: portable(x, gate, epsilon, scale)))
        return norm_swiglu.gated_rms_norm(
            x, gate, scale, epsilon, dtype, activation, body, axes=axes, form=form)
    return _xla_bound_norm(implementation, portable, (x, gate), epsilon, scale)


@functools.partial(normalized_in_fp32, static_argnums=(3, 4, 5, 6, 7))
def group_normalized(x, scale, bias, groups: int, epsilon: float, activation, requested, dtype):
    """`x` `[batch, ..., channels]` (or `[channels]`, one row of no batch) normalized over each of `groups`
    channel groups and every axis but the batch, as flax's `nn.GroupNorm` normalizes it: its statistics in
    `requested`, else `x`'s dtype, at least fp32, with its centered variance (`use_fast_variance=False`),
    E[(x - E[x])^2] as torch's GroupNorm takes it, where the fast E[x^2] - E[x]^2 cancels where a group's
    mean dwarfs its spread (FLUX.2's published VAE's input gradient sat twice torch's distance from float64,
    its worst seeds 6 to 10 times); then `(x - mean) * (rsqrt(var + epsilon) * scale) + bias`, flax's order.
    Its affine result is kept at the statistics' width, `activation` (None for none) runs on it, and the
    result rounds once to `dtype`; an input wider than `requested` (float64 under a float32 module) is
    normalized at `requested`'s width, as flax's module of that dtype normalizes it.

    Its sums are Dew's: the statistics' reductions (`widened_reduction`) and every per-channel value's
    spread over the positions (`spread`), whose transposes are the sums its scale's, bias's and input's
    gradients take. A CPU under Dew's wide arithmetic takes them in float64, rounded once, as a convolution's
    bias gradient takes its, where flax's module left them XLA:CPU's float32 reductions: JAX 0.12.1's
    summed a VAE encoder's group-norm bias gradients 1.5 to 1.67 times torch's distance from float64
    (train 1533). Elsewhere the statistics are flax's reductions, and a float32 value's spread sums its
    positions in blocks on any CPU (`precision.spread`), JAX's own sum on an accelerator."""
    wide = at_least_fp32(x.dtype if requested is None else requested)
    values = x.astype(wide)
    *leading, channels = values.shape
    width = channels // groups
    grouped = values.reshape(*leading, groups, width)
    axes = (*range(1, grouped.ndim - 2), grouped.ndim - 1)

    def statistic(of: jax.Array) -> jax.Array:
        """`of`'s mean over each group, spread back over its channels: `[batch, 1, ..., 1, channels]`."""
        (mean,) = widened_reduction(lambda of: (jnp.mean(of, axis=axes),), of)
        return jnp.repeat(mean, width, axis=-1).reshape(*leading[:1], *(1,) * (len(leading) - 1), channels)

    mean = statistic(grouped)
    centered = values - spread(mean, values.shape)
    variance = statistic(jnp.square(centered).reshape(grouped.shape))
    per_channel = (1,) * (values.ndim - 1) + (channels,)
    deviation = jax.lax.rsqrt(variance + jnp.asarray(epsilon, wide))
    multiplier = deviation * scale.astype(wide).reshape(per_channel)
    offset = bias.astype(wide).reshape(per_channel)
    y = centered * spread(multiplier, values.shape) + spread(offset, values.shape)
    return (y if activation is None else activation(y)).astype(dtype)


def l2_normalized(x, eps: float = 1e-12):
    """torch's `F.normalize`: `x` over its L2 norm on the last axis, the norm
    held at `eps` at least.

    The norm is the root of the squared norm held at `eps`², the same value,
    so a zero vector's gradient is zero: the root of a sum that is zero has
    an infinite slope, which the floor's zero gradient would turn into NaN.
    The norm is then held at `eps` again, a no-op that keeps the division off
    a bare square root, which XLA rewrites to a product with rsqrt, so the
    quotient rounds as torch's does."""
    norm = jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(x), axis=-1, keepdims=True), eps * eps))
    return x / jnp.maximum(norm, eps)


def cosine(a: jax.Array, b: jax.Array, eps: float = 1e-12) -> jax.Array:
    """The cosine of `a` and `b` over their last axis, at least fp32 wide from the operands on
    (`at_least_fp32`), their norms and the sum of their product both: each over its L2 norm held at
    `eps` (`l2_normalized`), summed. Normalized in bfloat16, XLA's CPU compiler fused the two norms and the
    sum into one YNNPACK reduction, which came back different in each process, NaNs among them; at fp32
    the same fusion is right (row 5495)."""
    wide = at_least_fp32(jnp.result_type(a, b))
    return jnp.sum(l2_normalized(a.astype(wide), eps) * l2_normalized(b.astype(wide), eps), axis=-1)


@sums_first
def unweighted_rmsnorm(x, eps: float, *, implementation: str = 'auto', axes: LogicalAxes | None = None):
    """Normalize the last axis by its root mean square, with no learned weight.

    The reduction runs in fp32 and the inverse deviation is cast back
    before it multiplies, which is what `DeepseekV4UnweightedRMSNorm`
    (modeling_deepseek_v4.py:66-72) and its GLM twin do; the fused RMSNorm
    takes it where the target's row names it, rounding the inverse as they do
    (`norm_swiglu.rms_norm`'s `inverse_rounded`). `axes`, `x`'s logical axes,
    place the kernel's rows on a mesh of automatic axes.
    """
    chosen = norm_swiglu.rms_kernel(implementation, x, None, x.dtype, fp32_statistics=True, axes=axes,
                                    inverse_rounded=True, epsilon=eps)
    dyn_eps = norm_swiglu.is_dynamic_epsilon(eps)
    if chosen == 'rime':
        # Its arithmetic as XLA's alone (`_unweighted_rms`): a portable path asking the selector again took
        # the chosen kernel there too, and a derivative through it bound the launch inside itself (row 16791).
        # Avoid closing over an array `eps` so `derivatives.bind` span keying never reads device values.
        portable = ((lambda x, scale, e: _unweighted_rms(x, e)) if dyn_eps
                    else (lambda x, scale: _unweighted_rms(x, eps)))
        return norm_swiglu.rms_norm(x, None, eps, x.dtype, offset=False, after_cast=False,
                                    portable=portable, axes=axes, inverse_rounded=True)
    if dyn_eps:
        return _xla_norm(implementation, _unweighted_rms, x, eps)
    return _xla_norm(implementation, lambda v: _unweighted_rms(v, eps), x)


def residual_rmsnorm(x, eps: float):
    """`x`, a residual `[batch, length, ..., width]` or a token's stack of them, normalized without a weight
    on XLA's arithmetic (`unweighted_rmsnorm`), placed as a residual (`sharding.residual_axes`) where a run's
    chosen kernel takes it: a residual read's keys and stream, a pass's message, a differential reference's
    strength."""
    return unweighted_rmsnorm(x, eps, implementation='xla', axes=residual_axes(x))


def _unweighted_rms(x, eps: float):
    """`unweighted_rmsnorm`'s arithmetic in XLA: `x`'s statistics in at least fp32, its inverse deviation
    rounded to `x`'s dtype before it multiplies."""
    fp32 = widened(x)
    inverse = rms_statistics(fp32, eps)[1]
    return x * inverse.astype(x.dtype)


@struct.dataclass
class NormBounds:
    """Bounds on a norm's derivatives in its input (`dew.nn.protocols.BoundedNorm`), as a curvature bound
    through the norm reads them (a damped in-context step's, `CausalTransformer.head_bounds`): `gain` the
    largest |gain| its weight puts on a feature, `epsilon` its own, `group` the width each of its statistics
    reads.

    The norm is N(a) = g P a / r, r = sqrt(|P a|^2 / w + e) over each group of w features, P the identity
    (an RMS norm) or the group's centering (a layer norm), a projection. Its Jacobian
    g (I - P a (P a)^T / (w r^2)) P / r has a factor of norm at most 1, so it is at most |g| / r; its second
    derivative's four terms are at most 1, 1, 1 and 3 times |g| / (sqrt w r^2), as |P a| / sqrt w <= r. Both
    are block diagonal over the groups, so the bound is the groups' largest, at their least r."""

    gain: jax.Array
    epsilon: float = struct.field(pytree_node=False)
    group: int = struct.field(pytree_node=False)

    def at(self, floor: jax.Array, moved: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Bounds on the norm's Jacobian and second derivative, operator norms, over every input within
        `moved` (its 2-norm) of an input whose spread (`BoundedNorm.spread`) is at least `floor`: the
        spread is 1 / sqrt(w)-Lipschitz in the 2-norm, so there it is at least floor - moved / sqrt(w)."""
        reached = jnp.maximum(floor - moved / math.sqrt(self.group), 0)
        squared = jnp.square(reached) + self.epsilon
        return self.gain / jnp.sqrt(squared), 6 * self.gain / (math.sqrt(self.group) * squared)


def _centered_spread(x: jax.Array) -> jax.Array:
    """Per row, the root mean square of `x` less its mean over the last axis, in at least fp32: what a
    layer norm's statistic reads (`BoundedNorm.spread`)."""
    wide = widened(x)
    return jnp.sqrt(jnp.mean(jnp.square(wide - jnp.mean(wide, axis=-1, keepdims=True)), axis=-1))


@dataclasses.dataclass(frozen=True)
class RowNorm(FieldHook):
    """An RMS norm's arithmetic on rows as plain jnp: its call's portable arithmetic itself
    (`_rms_body` with fp32 statistics, one group, no activation, the weight after the rows), with
    no module, kernel or custom derivative of its own: what runs inside a kernel that takes the norm where
    it loads its operand (an attention prologue, `dew.nn.attention.scaled_dot_product_attention`'s
    `query_prologue`), which JAX differentiates as written (`RMSNorm.rows`); `whole` is its module's own call
    (`rms_normalized` at its `implementation`), what a call taking the norm before it runs, as its model's
    eager program does. Its `dtype` None, the rows' own; its `inverse`, where given, the rows' inverse root
    mean square a caller formed (a projection's fp32 totals, `RmsRead`), none formed again."""

    epsilon: float
    dtype: str | None
    scale_offset: bool
    scale_after_cast: bool
    implementation: str = 'auto'
    axes: LogicalAxes | None = None
    """The rows' logical axes, which its module's call places its kernel by and constrains its output to."""

    def result_dtype(self, row_dtype) -> jnp.dtype:
        """The rows' own dtype unless the norm declares one, independent of its scale's dtype."""
        return jnp.dtype(row_dtype if self.dtype is None else self.dtype)

    def __call__(self, x: jax.Array, weight: jax.Array | None = None, *, inverse=None) -> jax.Array:
        return _rms_body(x, weight, self.epsilon, self.result_dtype(x.dtype), self.scale_offset,
                         self.scale_after_cast, fp32_statistics=True, rounding=cast_rounded, inverse=inverse)

    def whole(self, x: jax.Array, weight: jax.Array | None = None) -> jax.Array:
        normed = rms_normalized(x, weight, self.epsilon, self.result_dtype(x.dtype), self.scale_offset,
                                self.scale_after_cast, fp32_statistics=True,
                                implementation=self.implementation, axes=self.axes)
        return normed if self.axes is None else constrain(normed, self.axes)


@dataclasses.dataclass(frozen=True)
class RmsRead:
    """A norm reading a projection's fp32 row totals, as its consumer's price asks it: its arithmetic
    (`norm`, a `RowNorm` given the inverse the totals make) and its weight's abstract `scale` beside it, no
    weight retained in the projection's trace."""

    norm: RowNorm
    scale: jax.ShapeDtypeStruct | None
    dynamic_epsilon: bool = False


class Squared(NamedTuple):
    """A projection followed immediately by RMS normalization. Its total
    is a saved statistic of its rounded rows, never a second derivative path."""

    rows: jax.Array
    total: jax.Array


class RMSNorm(nn.Module):
    """Normalize the last axis by its root mean square, reducing in fp32 by default.

    `scale_offset` stores the weight as Gemma does, (1 + w), initialized to
    zeros, so a Gemma checkpoint's weights land unchanged. Gemma multiplies in
    fp32 and casts the product (modeling_gemma3.py:147-150); Llama and Qwen3
    cast first and multiply by the weight (modeling_qwen3.py:61-64), which
    `scale_after_cast` reproduces. The two agree at fp32 and differ under bf16.
    `fp32_statistics=False` with `scale_after_cast` is timm's `RmsNorm2d`
    order, x * rsqrt(mean(x^2) + eps) * w in the input dtype. The backward pass
    keeps the input in its own dtype (`normalized_in_fp32`). `activation`
    (None for none) runs on the norm before its last cast, as `GroupNorm`'s.
    `groups` takes the statistics over each of that many equal, contiguous
    parts of the axis, under one weight over the whole axis, as
    `K2HorizonRMSNorm` does (modeling_k2_horizon.py:613-636).
    """
    epsilon: float | None = 1e-5
    """Llama 2's and 3's and Mistral's published `rms_norm_eps`, the decoders Dew's defaults follow
    (`CausalTransformer.norm_eps`), where Flax's RMSNorm takes 1e-6, Qwen's, which its configs set. None
    is the machine epsilon of the dtype its input accumulates in (at least float32, `at_least_fp32`), as
    torch's RMSNorm(eps=None) takes it (2.8, layer_norm.cpp `rms_norm_symint`: float32's for a half,
    bfloat16 or float32 input, float64's for a float64 one), Kimi K3's MoonViT's."""
    scale_offset: bool = False
    scale_after_cast: bool = False
    with_scale: bool = True
    fp32_statistics: bool = True
    dtype: Dtype | None = None
    implementation: str = 'auto'
    activation: Callable[[jax.Array], jax.Array] | None = None
    groups: int = 1
    scale_axes: LogicalAxes | None = None
    """The scale's logical axes, as its owner declares them where it makes it; None declares none."""
    weight_dtype_reads: bool = False
    """With no `dtype`, the normed output in its weight's dtype rather than its input's: how a model whose
    residual stream sums in fp32 (`CausalTransformer.residual_in_fp32`) with no compute dtype reads it, as
    mamba_ssm's Block and transformers' Mamba blocks cast the residual to the norm weight's dtype before
    the norm (`self.norm(residual.to(dtype=self.norm.weight.dtype))`)."""

    @property
    def reads_squares(self) -> bool:
        """Whether the norm takes a projection's FP32 totals of its rows in place of them (`square_read`), as
        its own form states, no parameter read."""
        return (self.fp32_statistics and self.groups == 1 and self.activation is None
                and type(self).__call__ is RMSNorm.__call__ and type(self).seam is RMSNorm.seam)

    @nn.nowrap
    def square_read(self, rows) -> RmsRead:
        """Bind the call consuming a projection's FP32 totals on its residual rows, of a norm that reads them
        (`reads_squares`)."""
        weight = self.weight(rows.shape[-1])
        # The projection supplies complete local rows. The norm replicates
        # the weight and applies it at its stored dtype on every row shard.
        scale = None if weight is None else jax.ShapeDtypeStruct(weight.shape, weight.dtype)
        dtype = self._norm_result_dtype(weight)
        eps = self._epsilon(jnp.float32)
        dynamic_eps = norm_swiglu.is_dynamic_epsilon(eps)
        static_eps = float(jnp.finfo(jnp.float32).eps) if dynamic_eps else float(eps)
        return RmsRead(RowNorm(static_eps, None if dtype is None else jnp.dtype(dtype).name,
                               self.scale_offset, self.scale_after_cast, self.implementation),
                       scale, dynamic_epsilon=dynamic_eps)

    @nn.nowrap
    def _norm_result_dtype(self, scale):
        if self.dtype is not None:
            return self.dtype
        return scale.dtype if self.weight_dtype_reads and scale is not None else None

    @nn.nowrap
    def _epsilon(self, dtype):
        return float(jnp.finfo(at_least_fp32(dtype)).eps) if self.epsilon is None else self.epsilon

    def __call__(self, x, *, axes=None):
        """The norm of `x`. `axes`, `x`'s logical axes, place the fused kernel on a mesh."""
        return self.seam(x, axes=axes)[1]

    def spread(self, x: jax.Array) -> jax.Array:
        """Per row, the root mean square each of its statistics reads, the least over its groups, in at
        least fp32 (`dew.nn.protocols.BoundedNorm`)."""
        grouped = widened(x).reshape(*x.shape[:-1], self.groups, -1)
        return jnp.min(jnp.sqrt(jnp.mean(jnp.square(grouped), axis=-1)), axis=-1)

    def derivative_bounds(self, width: int, *, dtype: Dtype = jnp.float32) -> NormBounds:
        """Its derivative bounds over `width` features (`NormBounds`), its weight read from the bound norm:
        |w|, or |1 + w| stored as its offset (`scale_offset`), one without a weight. An activation on the
        norm adds derivatives these do not bound: refused."""
        if self.activation is not None:
            raise ValueError("a curvature bound through an RMS norm reads its derivatives, and this norm "
                             "applies an activation after it, whose derivatives it does not bound")
        # An epsilon its input's dtype decides is at least float64's, the least it takes: the bound for it.
        epsilon = float(jnp.finfo(jnp.float64).eps) if self.epsilon is None else self.epsilon
        return NormBounds(_gain_of(self, offset=self.scale_offset), epsilon, width // self.groups)

    @nn.compact
    def weight(self, width: int) -> jax.Array | None:
        """Its stored weight over `width` features, `[width]` fp32 (the offset `w` of `1 + w` under
        `scale_offset`), declared as its call declares it and read without normalizing anything: what a
        kernel taking the norm where it loads its operand reads beside its arithmetic (`rows`); None for a
        weightless norm."""
        if not self.with_scale:
            return None
        return stored_param(
            self, 'scale',
            declared(nn.initializers.zeros if self.scale_offset else nn.initializers.ones, self.scale_axes),
            (width,), jnp.float32)

    @nn.nowrap
    def rows(self, dtype, weight: jax.Array | None = None, axes: LogicalAxes | None = None) -> RowNorm | None:
        """Its arithmetic on rows of `dtype` as plain jnp (`RowNorm`), its `weight` (`weight`'s) given apart,
        where its call's portable arithmetic is that: statistics in fp32, one group, no activation, its
        output in the rows' dtype (or its own `dtype`, the rows' too) rather than its weight's, and a weight a
        kernel holds as stored (no wider than the fp32 it keeps a side at:
        a loaded float64 scale of 2^130 narrowed there is inf, row 15217), at the rows' logical `axes` its
        call places them by (`RowNorm.whole`); None elsewhere, where only its call computes it."""
        retyped = self.dtype is not None and jnp.dtype(self.dtype) != jnp.dtype(dtype)
        wide = weight is not None and jnp.dtype(weight.dtype).itemsize > 4
        if (not self.fp32_statistics or self.groups != 1 or self.activation is not None
                or self.weight_dtype_reads or retyped or wide
                or norm_swiglu.is_dynamic_epsilon(self.epsilon)):
            return None
        return RowNorm(float(self._epsilon(dtype)), jnp.dtype(dtype).name, self.scale_offset,
                       self.scale_after_cast, self.implementation, axes)

    def seam(self, x, branch=None, *, axes=None):
        """A pre-norm block's residual seam: `(stream, normed)` for the stream
        `x + branch` (`x` for a None branch) and its norm, whose fused kernel
        owns the add and the stream's cotangent (`stream_rms_normalized`); a
        grouped norm's `Injected` branch written into each group."""
        projected = None
        if isinstance(x, Squared):
            projected, x = x, x.rows
        # An injected write is formed in the stream's dtype (`Injected`).
        injected = isinstance(branch, Injected)
        stream_dtype = x.dtype if branch is None or injected else jnp.result_type(x, branch)
        epsilon = self._epsilon(stream_dtype)
        scale = self.weight(x.shape[-1])
        dtype = self._norm_result_dtype(scale) or x.dtype
        shape = None
        if self.groups != 1 or injected:
            # A plain residual summed first, as it broadcasts; then the groups' own last axis, which the one
            # norm body reduces over under the weight laid out alike, the width's logical axis naming the
            # groups and each group's own span none. An injected write joins each group in the launch.
            def grouped(value):
                return None if value is None else value.reshape(*value.shape[:-1], self.groups, -1)

            if not injected:
                x, branch = (x if branch is None else x + branch), None
            shape, x, scale = x.shape, grouped(x), grouped(scale)
            axes = None if axes is None else (*axes, None)
        rows = projected if projected is not None and shape is None else x
        stream, normed = stream_rms_normalized(rows, branch, scale, epsilon, dtype, self.scale_offset,
                                               self.scale_after_cast, self.fp32_statistics,
                                               implementation=self.implementation, axes=axes,
                                               activation=self.activation)
        return (stream, normed) if shape is None else (stream.reshape(shape), normed.reshape(shape))

    def collapsed(self, streams, pre, *, axes=None):
        """A hyper-connection's read of `streams` `[..., H, D]` by `pre` `[..., H]`
        (`hyper_connections.collapse_by`) and its norm, `(read, normed)`, one fused pass reading each stream
        once (`collapsed_rms_normalized`); a grouped norm norms the read as its call does. `axes`, the read's
        logical axes."""
        if self.groups != 1:
            from .hyper_connections import collapse_by  # the streams' module reads this one's norms

            read = collapse_by(pre, streams)
            return read, self(read, axes=axes)
        epsilon = self._epsilon(streams.dtype)
        scale = self.weight(streams.shape[-1])
        dtype = self._norm_result_dtype(scale) or streams.dtype
        return collapsed_rms_normalized(streams, pre, scale, epsilon, dtype, self.scale_offset,
                                        self.scale_after_cast, self.fp32_statistics,
                                        implementation=self.implementation, axes=axes,
                                        activation=self.activation)


class NormGate(nn.Module):
    """A norm's low-rank gate: `fc2(silu(fc1(y)))` of the normed `y`, unbiased, `rank` wide between
    (A.X-K2's AXK2GateMLP, modeling_axk2.py:72-84), both maps Dew's projections at the model's
    `precision`."""

    rank: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, y):
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        return dense(y.shape[-1], name='fc2')(silu(dense(self.rank, name='fc1')(y)))


class GatedRMSNorm(nn.Module):
    """An RMS norm whose output its own low-rank gate scales: `y = norm(x)`, then `y * sigmoid(gate(y))`
    in at least fp32, rounded once to `y`'s dtype (A.X-K2's AXK2GatedRMSNorm, modeling_axk2.py:87-101,
    Megatron's GatedNormWrapper). `norm` is the `RMSNorm` it gates, built under the name `norm`; the gate
    is `NormGate` under `mlp`, as the checkpoint names them."""

    rank: int
    norm: Callable[..., RMSNorm]
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def __call__(self, x, *, axes=None):
        return self.seam(x, axes=axes)[1]

    @nn.compact
    def seam(self, x, branch=None, *, axes=None):
        """The residual seam of its norm (`RMSNorm.seam`), its normed output gated."""
        stream, normed = self.norm(name='norm').seam(x, branch, axes=axes)
        gate = NormGate(self.rank, dtype=self.dtype, precision=self.precision, name='mlp')(normed)
        wide = at_least_fp32(normed.dtype)
        return stream, (normed.astype(wide) * logistic(gate.astype(wide))).astype(normed.dtype)


SHIFT = "layer_norm_shift"
"""The name of a layer norm's row shift (`_Shifted`), the one value its rematerialized body saves
(`LayerNorm`)."""


def row_shift(x: jax.Array, axes, *, mask: jax.Array | None = None) -> jax.Array:
    """Each row's mean over `axes`, kept, in at least float32 and constant to the gradient: what a layer norm
    takes from its rows before their statistics (`_Shifted`), which a layer norm does not change, so a row
    whose mean dwarfs its spread rounds as a row near zero does (`[2^24, 2^24 + 2]` is `[-1, 1]` over the
    root of its variance and epsilon; its statistics read unshifted, `[0, 2]` over another). The one shift
    of Dew's layer norm and of the kernels that compute one
    (`dew.nn.kernels.recurrence_inner.layer_normed`)."""
    wide = jnp.promote_types(x.dtype, jnp.float32)
    return jax.lax.stop_gradient(jnp.mean(x, axis=axes, keepdims=True, dtype=wide, where=mask))


class _Shifted(nn.LayerNorm):
    """flax's `nn.LayerNorm` over its input less each row's mean, which a layer norm does not change: its
    statistics read rows centered near zero, so a row whose mean dwarfs its spread rounds as a row near
    zero does. The shift is a constant to the gradient, whose own term a layer norm's invariance makes
    zero, named (`SHIFT`); one shift over every shard its statistics read (`axis_name`), and taken in
    float32 at least, as flax's statistics read a narrower input, its output in the dtype flax gives that
    input."""


    @nn.compact
    def __call__(self, x, *, mask=None):
        axes = (self.reduction_axes,) if isinstance(self.reduction_axes, int) else tuple(self.reduction_axes)
        shift = row_shift(x, axes, mask=mask)
        if self.axis_name is not None:
            shift = jax.lax.pmean(shift, self.axis_name, axis_index_groups=self.axis_index_groups)
        shift = checkpoint_name(shift, SHIFT)
        normed = super().__call__(x.astype(shift.dtype) - shift, mask=mask)
        # The parameters' values, out of the partitioning box a norm declaring its axes stores them in.
        held = [nn.unbox(self.get_variable("params", name)) for name in ("scale", "bias")
                if self.has_variable("params", name)]
        return normed.astype(canonicalize_dtype(x, *held, dtype=self.dtype))


class LayerNorm(nn.remat(_Shifted, policy=jax.checkpoint_policies.save_only_these_names(SHIFT))):
    """flax's `nn.LayerNorm`, rematerialized saving nothing but its rows' shift: its backward pass keeps the
    input as it arrived and its parameters, not the two fp32 copies flax's own differentiation keeps
    (2.35 GiB of them on one SimpleDiT step). The parameter tree and the module's name are flax's, so
    checkpoints and scopes move both ways. Its statistics read each row less its mean (`_Shifted`), then
    the shifted rows' mean and mean square in one read (`use_fast_variance`), the variance the second
    less the first's square, which a shifted row's tiny mean leaves uncancelled: as near float64 as a
    corrected two-pass (at a width of 64, a hundredth of torch's distance at rows a hundred from zero,
    where flax's E[x^2] - E[x]^2 over the rows as given cancels: row 5907, Gemma 4's audio subsampling at
    1.58 times Transformers' distance on a GH200), without the third read that kept a SimpleDiT step's
    residual sums alive (291 MiB of its temporaries on a GH200, row 6741). A caller that states
    `use_fast_variance=False` takes the corrected two-pass, its centered rows centered again.

    The shift (`SHIFT`) is one value a row, which its backward reads where recomputed each norm's mean was a
    reduction of its own there (row 6740)."""

    def spread(self, x: jax.Array) -> jax.Array:
        """Per row, the root mean square of `x` centered, its statistic (`dew.nn.protocols.BoundedNorm`),
        over the last axis it reduces; another reduction is refused."""
        axes = (self.reduction_axes,) if isinstance(self.reduction_axes, int) else tuple(self.reduction_axes)
        if tuple(axis % x.ndim for axis in axes) != (x.ndim - 1,):
            raise ValueError("a layer norm's derivative bounds read its statistic over the last axis, and "
                             f"this one reduces {self.reduction_axes}")
        return _centered_spread(x)

    def derivative_bounds(self, width: int, *, dtype: Dtype = jnp.float32) -> NormBounds:
        """Its derivative bounds over `width` features (`NormBounds`), its weight |w| read from the bound
        norm, one without a weight."""
        return NormBounds(_gain_of(self, offset=False), self.epsilon, width)


def _gain_of(norm: nn.Module, *, offset: bool, dtype=None) -> jax.Array:
    """Maximum absolute applied gain, including the layer norm's cast before its offset."""
    scale = nn.unbox(norm.get_variable("params", "scale"))
    if scale is None:
        return jnp.float32(1.0)
    gain = _offset_gain(scale, dtype) if offset else scale
    return jnp.max(jnp.abs(widened(gain)))


class OffsetLayerNorm(nn.Module):
    """A LayerNorm whose weight is stored as its offset from one, zero at initialization: the input
    normalized as `LayerNorm` normalizes it (its rows shifted by their mean, then their mean and mean
    square in one read), times (1 + `scale`), plus `bias` (MaxText's `Gpt3LayerNorm`,
    maxtext/models/gpt3.py, PaxML's layer norm)."""

    epsilon: float = 1e-5
    use_bias: bool = True
    dtype: Dtype | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        normed = LayerNorm(epsilon=self.epsilon, use_scale=False, use_bias=False, dtype=self.dtype,
                           name="normalized")(x)
        scale = self.param("scale", nn.initializers.zeros, (x.shape[-1],), jnp.float32)
        y = normed * _offset_gain(scale, normed.dtype)
        if self.use_bias:
            y = y + self.param("bias", nn.initializers.zeros, (x.shape[-1],), jnp.float32).astype(y.dtype)
        return y

    def spread(self, x: jax.Array) -> jax.Array:
        """Per row, the root mean square of `x` centered, its statistic (`dew.nn.protocols.BoundedNorm`)."""
        return _centered_spread(x)

    def derivative_bounds(self, width: int, *, dtype: Dtype = jnp.float32) -> NormBounds:
        """Its derivative bounds over `width` features (`NormBounds`), its weight |1 + w| read from the
        bound norm."""
        return NormBounds(_gain_of(self, offset=True, dtype=self.dtype or dtype), self.epsilon, width)


DecoderNorm = RMSNorm | GatedRMSNorm | LayerNorm | OffsetLayerNorm
"""A decoder layer's norm (`dew.nn.backbones.decoder_block.decoder_norm`'s)."""


class GroupNorm(nn.Module):
    """Flax's `nn.GroupNorm` over the last axis, with its parameter tree, its
    variance centered as torch's GroupNorm takes it (`group_normalized`),
    and an `activation` applied to its fp32 output before the one cast to
    `dtype`.

    Diffusers' norms keep their fp32 affine output into the activation and
    the next layer casts its result (vae_flax.py:154 and its UNet), so a
    norm that rounded first and activated after would round where they do
    not. The backward pass keeps the input as it arrived
    (`normalized_in_fp32`), so the activation's fp32 input is recomputed,
    not stored.
    """
    num_groups: int = 32
    epsilon: float = 1e-6
    activation: Callable[[jax.Array], jax.Array] | None = None
    dtype: Dtype | None = None
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        width = (x.shape[-1],)
        scale = self.param('scale', nn.initializers.ones, width, self.param_dtype)
        bias = self.param('bias', nn.initializers.zeros, width, self.param_dtype)
        return group_normalized(x, scale, bias, self.num_groups, self.epsilon, self.activation, self.dtype,
                                canonicalize_dtype(x, scale, bias, dtype=self.dtype))


@dataclasses.dataclass(frozen=True)
class OutputNorm:
    """A gated RMS norm's form, a recurrence's output's (`kernels.recurrence.Hooks.output`, the template's
    epilogue's and the layers' norm after it alike): `rms_norm(o) weight act(z)`, the norm in fp32 with
    `epsilon`, `activation` the gate's ('silu' or 'sigmoid'), the output first read back in `read_in` where it
    names a dtype: the one the layer's input projection computes in, the projections' dtype, where its
    reference casts the scan's output before its norm (transformers' Qwen3-Next and Kimi `.to(query.dtype)`),
    as the layer's unfused token does. Normalized unrounded, a fused bf16 token sat nearer float64 than its
    reference and apart from the layer's own unfused token (row 6963). Its form (`gated_rows`,
    `gated_norm_rows`): the gate after the weighted norm (Qwen3-Next's, Kimi's, Falcon-H1's
    `norm_before_gate`), or with `gate_first` before the norm (Mamba-2's `MambaRMSNormGated`); with `rounded`,
    the normalized rows rounded to the output's dtype before the weight, in that dtype, multiplies them
    (Mamba-2's weight not `scale_wide`)."""
    epsilon: float
    activation: str = 'silu'
    read_in: str | None = None
    gate_first: bool = False
    rounded: bool = False
    heads: int = 1
    """The value heads a norm group spans: one, each head's values normalized alone (Qwen3-Next's, Kimi's,
    Mamba-2's where its groups are its heads), or several, the group's heads' values together
    (`MambaRMSNormGated` over `n_groups` groups of `heads` heads each: Nemotron-H 4B's eight groups of twelve
    80-value heads). An output launch running a program a head takes several's statistics apart from their
    norm: it emits each head's (`norm_row_hook`) and the norm takes them up after it (`grouped_finished`)."""

    @property
    def form(self) -> str:
        """Its form as the norm's selector names it (`norm_swiglu.GATED_FORMS`)."""
        return f"gate {'first' if self.gate_first else 'after'}{', rounded' if self.rounded else ''}"


def gated_rows(norm: OutputNorm, rows, gate, *, activate):
    """The rows `norm` normalizes: `rows` (wide) times `activate(gate)` (its gate's activation) where the gate
    comes first (`OutputNorm.gate_first`), else as they are."""
    return rows * activate(gate) if norm.gate_first else rows


def weighted_rows(norm: OutputNorm, rows, inverse, weight, dtype):
    """`norm`'s gated rows (`gated_rows`) times their `inverse` RMS and the `weight`
    (`precision.rms_weighted`), in the rows' dtype, or where `rounded` the normalized rows rounded to `dtype`
    first and the weight taken in it."""
    if norm.rounded:
        return rms_weighted(rows, inverse, weight=weight.astype(dtype), rounded=lambda x: x.astype(dtype))
    return rms_weighted(rows, inverse, weight=weight.astype(rows.dtype))


def gated_norm_rows(norm: OutputNorm, rows, inverse, gate, weight, dtype, *, activate):
    """`norm`'s arithmetic past its statistics, in `dtype`: its weighted rows (`weighted_rows`), then where
    the gate comes after, times `activate(gate)` in the rows' dtype, rounded once to `dtype`. The one form
    the recurrence's norm after its launches, its output launch's epilogue (`norm_row_hook`) and its decode
    step's take; `MambaRMSNormGated` takes its `weighted_rows` over its groups, its gate broadcast after."""
    normed = weighted_rows(norm, rows, inverse, weight, dtype)
    if not norm.gate_first:
        normed = normed.astype(rows.dtype) * activate(gate)
    return normed.astype(dtype)


def output_normed(norm: OutputNorm, out, z, weight, dtype, work, *, axes=None):
    """An output `[..., Hv, Dv]` through the epilogue's gated RMS norm `norm`, in `dtype`: the layers' one
    gated norm (`gated_rms_normalized`, its fused kernel where its selector gives it, else its arithmetic in
    XLA), the output first read back in `OutputNorm.read_in`, `axes` its logical axes where a mesh places the
    kernel's rows (a chunked call's `[B, S, Hv, Dv]`, `dew.nn.sharding.HEADS`). Its statistics and gate at
    least in the recurrence's `work`: a read-back narrower than it (a float64 recurrence's fp32 `read_in`) is
    the read-back's rounding alone, widened again before the norm, where the norm's own working dtype from it
    took a sigmoid gate of -100 to zero."""
    if norm.read_in is not None:
        out = out.astype(norm.read_in)
        out = out if at_least_fp32(out.dtype) == jnp.dtype(work) else out.astype(work)
    if norm.heads > 1:
        return _grouped(norm, out, None, z, weight, dtype)
    return gated_rms_normalized(out, z, weight, norm.epsilon, dtype, norm.activation, axes=axes,
                                form=norm.form)


def _cuts_groups(x, axis: int, groups: int) -> bool:
    """Whether an Explicit axis splits `x`'s heads (its dimension `axis`) at other than a boundary of its
    `groups`: a split the groups' reshape cannot place from its operand."""
    placed = explicit_spec(x)
    if placed is None:
        return False
    parts = spec_partitions(placed.spec, x.ndim)
    return groups % math.prod(placed.mesh.shape[name] for name in mesh_axes(parts[axis])) != 0


def _grouped(norm: OutputNorm, out, totals, z, weight, dtype):
    """`norm` over each group of `norm.heads` heads of `out` `[..., Hv, Dv]` in XLA (`MambaRMSNormGated`'s
    groups), its statistics the group's values' (`rms_statistics`) or, given each head's squares' `totals`
    `[..., Hv]`, theirs summed (`precision.rms_of_total`), then `gated_norm_rows` in `dtype`."""
    *lead, heads, width = out.shape
    if heads % norm.heads:
        raise ValueError(f"a norm over groups of {norm.heads} heads takes a multiple of them, not {heads}")
    groups = heads // norm.heads
    wide = at_least_fp32(out.dtype)
    activate = GATE_ACTIVATIONS[norm.activation]
    gate = z.astype(wide)
    rows = gated_rows(norm, out.astype(wide), gate, activate=activate)
    # The gated rows (which a split output or gate splits) split over their heads by an Explicit axis that
    # cuts a group: each head's sums of squares gathered whole, not its values, which keep their placement.
    if totals is None and _cuts_groups(rows, -2, groups):
        totals = jnp.sum(jnp.square(rows), axis=-1)
    if totals is not None and _cuts_groups(totals, -1, groups):
        totals = whole_along(totals, totals.ndim - 1)
    if totals is None:
        # The heads split into their groups, then a group's values joined: two reshapes, each of which an
        # Explicit mesh places from its operand, where one splitting and joining at once it refuses.
        grouped = rows.reshape(*lead, groups, norm.heads, width).reshape(*lead, groups, norm.heads * width)
        inverse = rms_statistics(grouped, norm.epsilon)[1]
    else:
        total = jnp.sum(totals.astype(wide).reshape(*lead, groups, norm.heads), axis=-1)
        inverse = rms_of_total(total, norm.heads * width, norm.epsilon)[1]
    inverse = jnp.repeat(inverse.reshape(*lead, groups), norm.heads, axis=-1)[..., None]
    weight = jnp.broadcast_to(weight, (heads, width))
    return gated_norm_rows(norm, rows, inverse, gate, weight, dtype, activate=activate)

