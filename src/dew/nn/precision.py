"""The precision a bf16 model's fp32 boundaries multiply at.

A model's last matmul before a loss (the patch output head, the vocabulary
head) keeps an fp32 result, since the loss is fp32; `head_product` says why
the vocabulary head still rounds to bf16 values at the default precision.
`preferred_element_type=jnp.float32` alone makes that dot's cotangent fp32,
so the mixed f32 x bf16 backward products run at the fp32 rate. XLA's
`BF16_BF16_F32` dot algorithm names the arithmetic instead (bf16 operands,
fp32 accumulation, whatever the storage), and jax carries `precision` into
the transpose rules, so the backward follows; jax's own xla attention sets it
for this reason (jax-ml/jax#24047). Dew's products at that algorithm type
their operands bf16 instead (`bf16_dot_general`, which the dot family runs
for it): an A100 computes the algorithm wrong where a dot has a vector side
or sits below XLA's GEMM rewrite threshold.

On a CPU, a float32 contraction's sums are XLA's own, one sequential FMA chain an output, on every mesh,
which GSPMD partitions natively (row 5448: CPU is not where Dew competes, and a blocked sum of Dew's own
reached a product whole on one device alone). A GPU's and a TPU's products are their backend's. Dew's test
processes run wide CPU arithmetic instead (`WIDE_CPU_ARITHMETIC`, which tests/lane_environment.py sets): a
CPU sums those products in float64 and rounds once, outside a scope stating `FP32_SUMS`, which sums them
as every process's CPU does.
Convolutions, depthwise ones included, keep XLA's fp32 sum on a CPU: no convolution's check 1
failed there, and XLA:CPU's float64 convolution cost a 3x3 one's training step 44 times (15.5 to
675 ms on a 4x32x32x128 map), its best rewrite 2 to 4. Should a convolution's check 1 resolve above
its bar, the recorded fix is that rewrite: the kernel's shifted windows taken inside the float64
scope and contracted with the taps as one 2D product (stride 1 train 3.9 times, stride 2 1.6)."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import math
import sys
from collections.abc import Callable, Hashable, Sequence
from typing import Protocol, Self, overload

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import Dtype, PrecisionLike
from jax._src import dispatch
from jax._src.interpreters.batching import get_sharding_for_vmap
from jax.core import ShapedArray
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from jax.typing import DTypeLike
from numpy.lib.array_utils import normalize_axis_tuple

from dew import _cache, _environment, _facts
from dew._devices import on_cuda
from dew._records import scoped
from dew.mesh import explicit_placement, kept_axes, mesh_axes
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import (
    Realization,
    Reverse,
    Statement,
    bind,
    bound_span,
    contracted,
    surrogate,
    with_gradients_formed_at,
    with_tangents_formed,
)
from dew.nn.derived import tangents

# The division's public names, which its callers read here as before it had a module of its own; its
# lowerings and software form its own module's (`dew.nn.division`).
from dew.nn.division import correctly_rounded_divide as correctly_rounded_divide
from dew.nn.float_bits import exact_power2, split_bits, two_factor_reach, whole_power2, widened_exactly
from dew.nn.nested import nested
from dew.nn.precision_values import asks_default_precision, effective_precision, precision_names
from dew.nn.programs import canonical_precision, equations, own_preset
from dew.nn.sharding import explicit_spec, holds_partial, holds_sum, resharded_as, spec_partitions, summed_to

__all__ = [
    "EXACT_FLOAT32",
    "FP32_SUMS",
    "L2NORM_EPS",
    "ROUNDING_STREAM",
    "WIDE_CPU_ARITHMETIC",
    "accumulated",
    "activation_and_slope",
    "added_to",
    "asks_default_precision",
    "at_least_fp32",
    "at_precision",
    "bf16_dot_general",
    "bf16_einsum",
    "bf16_logits",
    "bf16_product",
    "biased",
    "biased_value",
    "capped_logits",
    "compensated_add",
    "compensated_difference",
    "compensated_total",
    "compensates_loops",
    "computed_dot",
    "computed_einsum",
    "configurable_precision",
    "configured_precision",
    "correctly_rounded_divide",
    "effective_precision",
    "exact_float32",
    "exact_products",
    "float32_dot_general",
    "float32_einsum",
    "float32_matmul",
    "float64_sum",
    "float64_summed",
    "fp32_result_dot_general",
    "fp32_sum",
    "head_dot_general",
    "head_product",
    "iteration_dtype",
    "l2norm",
    "operand_precision",
    "paired_sum",
    "precision_names",
    "products_dtype",
    "ragged",
    "rms_statistics",
    "rms_weighted",
    "rounded_operand",
    "rounded_to",
    "rounds_products",
    "rounds_to_bf16",
    "running_sum",
    "running_total",
    "scaled",
    "scaled_logits",
    "span_means",
    "spread",
    "sqrt_or_zero",
    "stochastic_bf16",
    "summed_once",
    "summed_pairs",
    "summed_total",
    "twice_scaled",
    "two_product",
    "two_sum",
    "uncontracted",
    "weighted_total",
    "wide_cpu_arithmetic",
    "widened_reduction",
]


def stochastic_bf16(x, noise):
    """fp32 `x` rounded to bf16 up in magnitude with the probability of its dropped low 16 bits: `noise`'s
    low 16 bits (uint32, uniform) added below the kept bits and the sum truncated, which carries into them
    exactly with that probability. It does not saturate: a value past bf16's largest finite rounds to
    infinity with its dropped bits' probability, as rounding to nearest would. NaN stays NaN. The noise is
    its caller's policy: a hash of the state's own bits and the token (`recurrence.round_to_bf16`), of the
    step's seed and the element's index (`dew._moments.stochastic_round_bf16`)."""
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    rounded = jax.lax.bitcast_convert_type((bits + (noise & jnp.uint32(0xFFFF))) & jnp.uint32(0xFFFF0000),
                                           jnp.float32)
    return jnp.where(jnp.isnan(x), x, rounded).astype(jnp.bfloat16)


def at_least_fp32(dtype: DTypeLike | None, *more: DTypeLike | None) -> jnp.dtype:
    """The dtype arithmetic Dew keeps from rounding below float32 runs in:
    float32 for float32, every narrower float and a module's unset dtype
    (None), and `dtype` itself where it is wider; of several (`more`), the
    widest of their floors.
    Norm statistics, softmaxes, rotary and time-embedding angles, the
    vocabulary head's product and loss reductions read it, so a bfloat16 model
    reduces in float32 and a float64 model computes in float64 throughout, not
    with its float32 twin's roundings; a sum of several dtypes' terms (a
    gathered product's routes) in the widest of their floors. An 8-bit float,
    which promotes implicitly to nothing, reads float32 as every narrower
    float does, never promoted against another dtype."""
    floors = (jnp.promote_types(each, jnp.float32) for each in (dtype, *more)
              if each is not None and jnp.dtype(each).itemsize >= 4)
    return functools.reduce(jnp.promote_types, floors, jnp.dtype(jnp.float32))


def widened(x) -> jax.Array:
    """`x` as an array of at least float32 (`at_least_fp32`): a float64 one's own dtype."""
    x = jnp.asarray(x)
    return x.astype(at_least_fp32(x.dtype))


def rms_statistics(x: jax.Array, epsilon: float, *, axis=-1, keepdims: bool = True,
                   count: int | None = None) -> tuple[jax.Array, jax.Array]:
    """Mean square and inverse RMS in at least fp32. A padded kernel tile supplies its logical
    `count` after zeroing padding; an ordinary array uses its reduction dimensions. Both means multiply
    by the reciprocal count, as XLA's mean does. Callers own when the inverse, normalized values and
    learned scale round. The count's reciprocal is a Python float, where `jnp.reciprocal` of the count's
    array is an integer power, which a Pallas Triton kernel cannot lower on a folded constant."""
    wide = widened(x)
    # A multiply carries the caller's mark; otherwise keep square's own JVP.
    square = wide * wide if _MARKING.get() else jnp.square(wide)
    if count is None:
        mean = jnp.mean(square, axis=axis, keepdims=keepdims)
        return mean, jax.lax.rsqrt(mean + epsilon)
    return rms_of_total(jnp.sum(square, axis=axis, keepdims=keepdims), count, epsilon)


def rms_of_total(total: jax.Array, count: int, epsilon: float) -> tuple[jax.Array, jax.Array]:
    """`rms_statistics`' mean square and inverse RMS from its squares' `total` over `count` entries: the
    total times the count's reciprocal (a Python float), as a kernel summing its rows' squares across its
    steps or lanes takes them (the recurrence's output launch, its decode step)."""
    mean = total * (1.0 / count)
    return mean, jax.lax.rsqrt(mean + epsilon)


def activation_and_slope(gate, activation: str) -> tuple[jax.Array, jax.Array]:
    """An fp32 gate's `act(gate)` and its derivative, for 'silu' or 'sigmoid', its sigmoid and its slope the
    one logistic's arithmetic (`logistic_and_slope`), as a kernel's body takes them; a gate differentiated by
    JAX takes Dew's one logistic itself (`activations.gate_activation`), whose tangent is declared.

    silu's derivative `s + g s s(-g)`, with `s = sigmoid(g)`, cancels to
    zero near g = -1.28; formed as the product rule forms it, `s + g (s s(-g))`,
    its worst element there is half `(g s) s(-g) + s`'s, as XLA's is."""
    sigmoid, slope = logistic_and_slope(gate)
    if activation == 'sigmoid':
        return sigmoid, slope
    return gate * sigmoid, sigmoid + gate * slope


def rms_weighted(x: jax.Array, inverse: jax.Array, *, weight: jax.Array | None = None,
                 gate: jax.Array | None = None,
                 rounded: Callable[[jax.Array], jax.Array] | None = None, weight_first: bool = False
                 ) -> jax.Array:
    """An RMS norm's arithmetic past its statistics: `x` times its rows' `inverse` RMS (`rms_statistics`'s, or
    a kernel's own), times `weight`, times the activated `gate` (Qwen3-Next's gated norm: a kernel's body
    activates it by `activation_and_slope`, a gate JAX differentiates by `activations.GATE_ACTIVATIONS`),
    in that order and in `x`'s dtype, which the caller widens (at least fp32) and rounds once after; with
    `weight_first`, the weight folded into the inverse before the rows (Flax's `nn.RMSNorm`,
    `x * (inverse * weight)`). `rounded` rounds the normalized rows, before any weight
    multiplies them (Llama's and Qwen3's cast first, `RMSNorm.scale_after_cast`; a norm computing in its
    input's dtype), which a weight folded first has none of. The fused norm kernel, the recurrence's gated
    output norm, the portable norm and the portable gated norm compute it alike, each keeping its own
    statistics, memory schedule and derivative."""
    if weight is not None and weight_first:
        if rounded is not None:
            raise ValueError("a weight folded into the inverse leaves no normalized rows to round first")
        y = x * (inverse * weight)
    else:
        y = x * inverse if rounded is None else rounded(x * inverse)
        if weight is not None:
            y = y * weight
    return y if gate is None else y * gate


def weighted_total(x: jax.Array, weights: jax.Array, axis=None) -> tuple[jax.Array, jax.Array]:
    """Weighted total and mass along `axis` (an int, a tuple, or None for every axis), in `x`'s
    dtype, each summed in at least float32 (`fp32_sum`). Broadcastable weights mark excluded values with
    zero; those values are selected away before multiplication, so their NaNs and infinities cannot reach
    the sum. The caller owns its denominator policy."""
    weights = jnp.broadcast_to(jnp.asarray(weights, x.dtype), x.shape)
    kept = jnp.where(weights != 0, x, 0)
    axes = tuple(range(x.ndim)) if axis is None else tuple(
        dimension % x.ndim for dimension in ((axis,) if isinstance(axis, int) else axis))
    return fp32_sum(kept * weights, axes), fp32_sum(weights, axes)


def biased(product: jax.Array, bias: jax.Array) -> jax.Array:
    """`product` plus `bias` broadcast over its leading axes, in the dtype their addition promotes
    to, as flax's layer adds them.
    Rounding a 16-bit product and a bias converted inside the step once together, as torch's addmm
    does, wrote an fp32 product and a pass of its own on every biased layer (a DiT-B step 17.5% slower
    on an A100), for a bf16 output 1.37 times torch's rounding, which the parity rule holds already:
    XLA fuses an fp32 product's epilogue into its GEMM only where the bias is a parameter (row 634), so
    a layer whose bias is stored at fp32 adds it to its fp32 product and rounds once
    (`dew.nn.dense._rounds_once`), and a 16-bit bias adds here as flax adds it.

    JAX transposes a broadcast into a sum in the broadcast operand's dtype (jax-ml/jax#30310), so
    a bfloat16 bias added to bfloat16 products sums its gradient over every position in bfloat16,
    where torch's addmm sums its in float32: Qwen 2's projection biases, summed over 8192 tokens,
    came out up to 3.75 times further from float64 than torch's own bfloat16 gradients. Broadcast
    at fp32, the gradient sums at fp32 and rounds once into the bias. A CPU running Dew's wide
    arithmetic (`WIDE_CPU_ARITHMETIC`) sums it in float64, as it sums a float32 product (`spread`).

    Its reverse mode returns the product's cotangent only with the bias's gradient formed (the rule's
    dual, `with_tangents_formed`): XLA's sum of a bias's gradient, a reduction over every row of the
    cotangent, was put off to a step's end, each layer's cotangent held to it (a biased attention decoder's
    temporaries grew 27 MB a layer, tests/test_declared_cells_memory.py)."""
    return _biased(product, bias)


def biased_value(product: jax.Array, bias: jax.Array) -> jax.Array:
    """`biased`'s value: `product` plus `bias` spread at fp32 (`broadcast_summed`) over the product's
    trailing axes, as flax's layers reshape it, so no rank is promoted implicitly; rounded back, it adds as
    flax adds it (XLA folds the round trip, so the product and bias fuse as before). Differentiated as it
    is, its bias's gradient sums at fp32 (`broadcast_summed`'s): a projection's rule over its product and
    bias together reads it so (`dew.nn.kernels.projections.dot_general`'s `bias`)."""
    dtype = jnp.result_type(product, bias)
    leading = product.ndim - bias.ndim
    # A replicated broadcast's transpose gathers the entire activation cotangent. Broadcast
    # directly onto the rows that consume it so only the column sum crosses devices.
    rows = explicit_spec(product)
    if rows is not None and (holds_sum(product) or holds_sum(bias) or explicit_spec(bias) is not None or
                             any(axis is not None and size != 1 for axis, size in
                                 zip(rows.spec.partitions[leading:], bias.shape, strict=True))):
        rows = None
    spread_bias = broadcast_summed(bias, product.shape, tuple(range(leading, product.ndim)),
                                   dtype=dtype, out_sharding=rows)
    return product.astype(dtype) + spread_bias


_biased = bind(Statement("test_a_biased_sum_holds_every_order", meaning=biased_value),
               Realization(biased_value, kind=Protected(), schedule=with_tangents_formed, intercepted=False))
"""`biased`, its derivatives JAX's of its value (`biased_value`): the product's and the bias's directions
added as it adds them, formed together (`with_tangents_formed`), the bias's gradient summed at fp32
(`broadcast_summed`'s transpose); its spread Dew's own arithmetic, which no model's interception takes."""


def broadcast_summed(value: jax.Array, shape: tuple[int, ...], dimensions: tuple[int, ...], *,
                     dtype: DTypeLike | None = None,
                     out_sharding: jax.sharding.NamedSharding | None = None) -> jax.Array:
    """`jax.lax.broadcast_in_dim(value, shape, dimensions)` in `dtype` (the value's where None), whose
    gradient, the sum of a cotangent over every position the value spread over, sums at fp32 or wider
    and rounds once to the value's dtype, as torch's autograd sums a bf16 one: the value widened to fp32
    between exact casts and spread (`spread`), which a CPU running Dew's wide arithmetic sums in
    float64, then cast to `dtype`, so a cotangent wider than the value sums before it rounds. Every
    order JAX forms its transpose at takes it, forward mode's included. A bias's spread (`biased`, in
    the dtype its addition promotes to) and a tier-3 model's broadcasts (`dew.interop.torchax_fallback`)
    are each this (ledger 3038)."""
    wide = at_least_fp32(value.dtype)
    kept = iter(value.shape)
    placed = tuple(next(kept) if axis in dimensions else 1 for axis in range(len(shape)))
    spread_value = _spread(jnp.reshape(value.astype(wide), placed), shape, out_sharding)
    return spread_value.astype(value.dtype if dtype is None else dtype)


def spread(value: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """`value` broadcast to `shape`, whose transpose, the sum of a cotangent over every position the
    value spread over (a bias's gradient), every CPU process takes as products' sums: a float32 value's
    broadcast is outer products of ones and the value (`_blocked_spread`), whose transpose sums the
    positions in blocks, each block's and then the blocks', an error of about `N / B + B` float32
    roundings where XLA:CPU's reduction of the broadcast's transpose sums the N positions in order, and
    a program summing whole and one summing by shard each a product's sum, not a reduction XLA's CPU
    fusions sum one way in one program and another in the other (row 4520); a user's process sums it
    so, as check 1 measures it (ledger 4882: the blocked sum every CPU process's, where it
    was the suite's alone). A CPU running Dew's wide arithmetic (`WIDE_CPU_ARITHMETIC`, its tests) in no
    scope that states fp32 sums (`FP32_SUMS`) takes the one outer product summed in float64 and rounded
    once (`accumulated`). An accelerator, and a quantized model's trace, take the broadcast, whose
    transpose JAX sums in the value's dtype. A value an Explicit axis places along an axis it spreads
    over (never a bias, whose leading axes `biased` adds) is broadcast: the outer product does not keep
    that placement on a dropped size-one axis."""
    return _spread(value, shape, None)


def _spread(value, shape, out_sharding):
    def broadcast(value):
        return jnp.broadcast_to(value, shape, out_sharding=out_sharding)

    axes = tuple(axis for axis, (size, total) in enumerate(zip(value.shape, shape, strict=True))
                 if size == 1 and total != 1)
    placed = explicit_spec(value)
    parts = () if placed is None else spec_partitions(placed.spec, value.ndim)
    if (_cache.INLINE_DEFAULT.value or not axes
            or (placed is not None and any(parts[axis] is not None for axis in axes))
            or not _float32_products(value)):
        return broadcast(value)
    kept = tuple(axis for axis in range(len(shape)) if axis not in axes)

    # Products by ones at float32's own precision, whatever dot algorithm the process states: a narrower
    # one would round the spread values themselves, where a broadcast moves them exactly.
    outer_product = functools.partial(jax.lax.dot_general, dimension_numbers=(((), ()), ((), ())),
                                      precision=jax.lax.Precision.HIGHEST)
    sizes = tuple(shape[axis] for axis in axes)

    def outer_local(local_value: jax.Array) -> jax.Array:
        # Only the size-one axes are dropped, so a sharded kept axis keeps its own sharding.
        squeezed = jnp.squeeze(local_value, axes)
        if sums_in_float64(local_value):
            product = accumulated(outer_product, jnp.ones(sizes, local_value.dtype), squeezed)
        else:
            product = _blocked_spread(squeezed, sizes, outer_product)
        return jnp.transpose(product, tuple(np.argsort((*axes, *kept))))

    def outer(value: jax.Array) -> jax.Array:
        # Preserve the blocked/wide CPU broadcast transpose for Explicit reduced/unreduced sums via
        # `float_bits.bitwise` (row 18767).
        from dew.nn.float_bits import bitwise

        out = bitwise(outer_local, value)
        return out if out_sharding is None else jax.sharding.reshard(out, out_sharding)

    return jax.lax.platform_dependent(value, cpu=outer, default=broadcast)


def _spread_block(count: int) -> int:
    """The positions a CPU sums together first where Dew states a sum over a call's positions: a bias's
    gradient (`_blocked_spread`) and a layer's parameter's (`accumulated`'s `parameter`): the power of two
    nearest the square root of `count`, a function of the count alone, so every program, every site and
    every host sums one count of positions in one order; one where there are none."""
    return 2 ** max(0, round(math.log2(math.sqrt(max(count, 1)))))


positions_dot_p = core.Primitive("positions_dot")
"""`jax.lax.dot_general` of its parameters, typed, differentiated and batched as it is, whose contraction (a
call's positions: a layer's kernel gradient, `_parameter_blocked`) a CPU sums in blocks of `_spread_block(N)`
consecutive positions, each block's first and then the blocks' sums in order (`_positions_blocked`), every
host alike: XLA:CPU's library splits one sum of positions into blocks it sizes by the host's L1 data cache at
run time. Every other platform lowers it as `dot_general`, and only a CPU's lowering traces the blocks, so no
accelerator program stages them. Its contracted axes are each device's own (`_parameter_blocked` maps a split
of them); its derivatives are `dot_general`'s, as no order past the first sums a gradient over positions."""


def _positions_blocked(lhs: jax.Array, rhs: jax.Array, *, dimension_numbers, precision,
                       preferred_element_type, out_sharding) -> jax.Array:
    """`positions_dot_p`'s CPU lowering: the contracted axes of each operand laid last as one axis of the
    `N` positions, in the pairs' order, padded with zeros to whole blocks; each block's positions summed as
    one product, then the blocks' sums in order. `dot_general` itself where there are fewer than two blocks
    (no positions at all among them, a context of none)."""
    (contracted, against), (lhs_batch, rhs_batch) = dimension_numbers
    count = math.prod(lhs.shape[axis] for axis in contracted)
    block = _spread_block(count)
    blocks = -(-count // block)
    product = functools.partial(jax.lax.dot_general, precision=precision,
                                preferred_element_type=preferred_element_type, out_sharding=out_sharding)
    if blocks < 2:
        return product(lhs, rhs, dimension_numbers)

    def laid(x: jax.Array, batch: Sequence[int], summed: Sequence[int]) -> jax.Array:
        kept = [axis for axis in range(x.ndim) if axis not in batch and axis not in summed]
        x = jnp.transpose(x, (*batch, *kept, *summed))
        x = jnp.reshape(x, (*x.shape[:x.ndim - len(summed)], count))
        return jnp.pad(x, ((0, 0),) * (x.ndim - 1) + ((0, blocks * block - count),))

    lhs, rhs = laid(lhs, lhs_batch, contracted), laid(rhs, rhs_batch, against)
    batch = tuple(range(len(lhs_batch)))
    numbers = (((lhs.ndim - 1,), (rhs.ndim - 1,)), (batch, batch))

    def block_sum(index):
        taken, given = (jax.lax.dynamic_slice_in_dim(x, index * block, block, axis=x.ndim - 1)
                        for x in (lhs, rhs))
        return product(taken, given, numbers)

    return jax.lax.fori_loop(1, blocks, lambda index, total: total + block_sum(index), block_sum(0))


def _positions_batched(axis_data, operands, dims, *, dimension_numbers, out_sharding, **params):
    """`positions_dot_p` mapped: the mapped axis each operand's leading one (broadcast where one is not
    mapped) and a batch axis of the product, its result's leading axis, so a mapped gradient sums its
    positions as one call's does."""
    size = next(x.shape[dim] for x, dim in zip(operands, dims, strict=True) if dim is not None)
    lhs, rhs = (batching.bdim_at_front(x, dim, size, mesh_axis=axis_data.explicit_mesh_axis)
                for x, dim in zip(operands, dims, strict=True))
    (contracted, against), (lhs_batch, rhs_batch) = dimension_numbers

    def moved(axes):
        return tuple(axis + 1 for axis in axes)

    numbers = ((moved(contracted), moved(against)), ((0, *moved(lhs_batch)), (0, *moved(rhs_batch))))
    placed = None if out_sharding is None else get_sharding_for_vmap(axis_data, out_sharding, 0)
    return positions_dot_p.bind(lhs, rhs, dimension_numbers=numbers, out_sharding=placed, **params), 0


positions_dot_p.def_impl(functools.partial(dispatch.apply_primitive, positions_dot_p))
positions_dot_p.def_effectful_abstract_eval(jax.lax.dot_general_p.abstract_eval)
ad.defjvp(positions_dot_p,
          lambda tangent, lhs, rhs, **params: jax.lax.dot_general_p.bind(tangent, rhs, **params),
          lambda tangent, lhs, rhs, **params: jax.lax.dot_general_p.bind(lhs, tangent, **params))
ad.primitive_transposes[positions_dot_p] = ad.primitive_transposes[jax.lax.dot_general_p]
batching.fancy_primitive_batchers[positions_dot_p] = _positions_batched
mlir.register_lowering(positions_dot_p, mlir.lower_fun(
    lambda lhs, rhs, **params: jax.lax.dot_general_p.bind(lhs, rhs, **params), multiple_results=False))
mlir.register_lowering(positions_dot_p, mlir.lower_fun(_positions_blocked, multiple_results=False),
                       platform="cpu")


def _blocked_spread(value: jax.Array, sizes: tuple[int, ...], outer_product) -> jax.Array:
    """`value` spread over `sizes` as two outer products of ones, whose transpose sums a cotangent's `N`
    positions in blocks of `_spread_block(N)` consecutive ones, each block's positions first and then the
    blocks' sums, each an fp32 product sum (`accumulated`): an error of about `(N / B + B)`
    units of float32's roundoff, where one sum of every position, which XLA:CPU accumulates in order, loses
    about `N` of them (a padded flow's bias, row 4520) and a reduction XLA's fusions block their own
    way sums the whole and a shard's otherwise (row 4520). Consecutive positions sum together first, as an
    ordered sum does: terms that cancel where they lie together (a question's options' shares of a bias
    under its softmax) cancel before any sum reaches another row's (test_decision_packing). The
    positions past `N` the blocks pad are the zeros the transpose of the slice that drops them adds to the
    cotangent."""
    count = math.prod(sizes)
    block = _spread_block(count)
    blocks = -(-count // block)
    across = accumulated(outer_product, jnp.ones((blocks,), value.dtype), value)
    within = accumulated(outer_product, jnp.ones((block,), value.dtype), across)
    # Laid out block by block, so the transpose sums a block's consecutive positions (`within`'s) first.
    flat = jnp.swapaxes(within, 0, 1).reshape((blocks * block, *value.shape))[:count]
    return flat.reshape((*sizes, *value.shape))


FP32_PRODUCTS = frozenset({"HIGHEST", "F32_F32_F32"})
"""The precision names that declare fp32 operands' products in IEEE fp32 (`precision_names`): `highest` and
the F32_F32_F32 preset, which `jax_default_matmul_precision` spells 'highest', 'float32' or the preset's
name. On a GPU a program holding such a dot compiles its GEMMs on cuBLAS
(`dew.nn.kernels.compiling.targeted`, reading the program's own dots, an operation's precision as
a run's), whose sum is the one a float32 reference is computed with: XLA's Triton GEMM sums farther from
float64 (rows 5026/5028/5029). That is the price of 'highest' meeting its reference, a wrong result
weighed against a slower one: a decode-sized float32 forward is slower on cuBLAS, a training step and a long
forward are not (on an A100 and a GH200)."""


def declares_fp32_products(precision: jax.lax.PrecisionLike) -> bool:
    """Whether `precision` (a run's `jax_default_matmul_precision`, `Numerics.matmul`) declares fp32
    operands' products in IEEE fp32 (`FP32_PRODUCTS`), however it is spelled."""
    return bool(precision_names(precision) & FP32_PRODUCTS)


def stated_algorithm(precision: jax.lax.PrecisionLike
                     ) -> jax.lax.DotAlgorithm | jax.lax.DotAlgorithmPreset | None:
    """The dot algorithm a product is declared with, `effective_precision(precision)`'s as JAX canonicalizes
    it (`programs.canonical_precision`): one the call states, else the run's, as an object a dot takes; None
    where the declaration is a precision level (an explicit level overriding a run's algorithm) or the
    default preset, which names no algorithm (`programs._preset_arithmetic`)."""
    effective = effective_precision(precision)
    canonical = canonical_precision(effective) if effective is not None else None
    if canonical == jax.lax.DotAlgorithmPreset.DEFAULT:
        return None
    return canonical if isinstance(canonical, jax.lax.DotAlgorithm | jax.lax.DotAlgorithmPreset) else None


def rounds_products() -> bool:
    """Whether the run's declaration lets a native route round an fp32 product's operands (TF32, or bf16
    parts): its fast forms (`Numerics.forms`) at a configured precision of no more than the default
    (`asks_default_precision`); a run at 'highest' or a dot algorithm keeps them whole whatever its forms."""
    from dew.nn.kernels.generation import numerics

    return not numerics().accurate and asks_default_precision(None, configured=True)


_LN2_HI, _LN2_LO = 0.693145751953125, 1.428606765330187e-06
"""ln 2 in two parts (Cody-Waite), the first's 16 bits times an exponent's at most 8 exact."""


def ln2_remainder(x: jax.Array, n: jax.Array) -> jax.Array:
    """`x - n ln 2` for an integral `n` within `2^16` (Cody-Waite, `_LN2_HI` and `_LN2_LO`): `n` split as
    `256 a + b` toward zero, so each product with the high part is exact (`256 _LN2_HI` a power of two's
    multiple, `a` and `b` of at most 8 bits), the low part's product rounding once; for `|n| < 256` the
    two-part reduction itself. The one owner of reducing by ln 2 (`_exp_value`'s)."""
    high = jnp.trunc(n * (1.0 / 256.0))
    low = n - high * 256.0
    return ((x - high * (256.0 * _LN2_HI)) - low * _LN2_HI) - n * _LN2_LO
_EXP_TERMS = (1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0)
"""`e^r`'s Taylor sum to `r^7` by Horner, its highest term first: at `|r| <= ln 2 / 2` the next is 5e-9."""


def _exp_value(base2: bool, x) -> jax.Array:
    """`e^x` (`2^x` where `base2`) of an fp32 `x`: `x = n ln 2 + r`, `n` integral and `|r| <= ln 2 / 2` (a
    base-2 `x` split exactly), `e^r` by its Taylor sum (`_EXP_TERMS`), times `2^n` as two powers of two each
    set in the exponent bits, so a result past fp32's largest is infinite and one below its least normal
    rounds into the subnormals; `x` held first where its power passes both (its tangent declared apart)."""
    if base2:
        x = jnp.clip(x, -150.0, 129.0)
        n = jnp.round(x)
        r = (x - n) * math.log(2.0)
    else:
        x = jnp.clip(x, -104.0, 90.0)
        n = jnp.round(x * (1.0 / math.log(2.0)))
        r = ln2_remainder(x, n)
    summed = functools.reduce(lambda p, term: p * r + term, _EXP_TERMS[1:], jnp.full_like(r, _EXP_TERMS[0]))
    return power2(summed, n, reach=150)


def power2(x: jax.typing.ArrayLike, k: jax.typing.ArrayLike, reach: float | None = None, *,
           integral: bool = False) -> jax.Array:
    """`x * 2^k` for an integral `k` of any size, exactly wherever `x` and the result are normal values of
    its format (`x`'s, at least float32's, `at_least_fp32`), by exact powers of two of `k`'s sign
    (`exact_power2`), `k` held within `reach` (by default the format's saturating bound, 279 in float32):
    the one owner of scaling by a power of two. A backend that
    flushes subnormals flushes a subnormal `x` first (`raised_exactly` raises one from its bits).

    Past `two_factor_reach`, `x` takes `2^o 2^(k - 2o) 2^o`, its own reverse: `o` zero where `k` is a normal
    exponent, else `k`'s half held within the normal exponents, at least half of `-minexp` (float32's 63),
    past `nmant`. So on a backend that keeps subnormals a result below the least normal rounds once, at the
    last factor (the product before it is normal wherever the result rounds to no zero), and so does its
    pullback, which applies the same factors in reverse before it sums a broadcast operand's cotangent.
    Within it, a caller stating its `reach` takes `k`'s two halves, each built as its product takes it, one
    integer tile live, not two (row 2519's register measurements), a subnormal result rounded at each half.
    One stating `k` `integral` too (a floor's, `recurrence_algebra.raised`) in float32 takes them as floats,
    `floor(k / 2)` and the rest, each set in its exponent bits by `whole_power2`, no integer conversion, the
    rest first: below zero it is the truncated half the conversions take first, above it no factor rounds
    short of an overflow either factor's order reaches, so the value is theirs bit for bit (a NaN `k`, no
    integer, aside); a non-integral `k` keeps the conversions' truncation. Traced once a form (`_power2`)."""
    # A Python integer held before it converts: one past float32's range raised in its host conversion.
    if isinstance(k, int):
        held = _power2_bound(at_least_fp32(jnp.asarray(x).dtype), reach)
        k = min(max(k, -held), held)
    return _power2(x, k, reach, integral=integral)


def _power2_bound(dtype: DTypeLike, reach: float | None) -> float:
    """`power2`'s bound on `k` in `dtype`: its saturating bound, within `reach` where given."""
    limits = jnp.finfo(dtype)
    bound = limits.maxexp - (limits.minexp - limits.nmant) + 2
    return bound if reach is None else min(reach, bound)


@functools.partial(nested, static_argnames=('reach', 'integral'))
def _power2(x: jax.typing.ArrayLike, k: jax.typing.ArrayLike, reach: float | None, *,
            integral: bool) -> jax.Array:
    """`power2` with a Python integer `k` held within its bound: a nested program (`nested`), traced once
    for each form of its arguments within an enclosing trace, its body reading no context."""
    # Held at least in float32: an 8-bit float promotes implicitly to nothing.
    dtype = at_least_fp32(jnp.asarray(x).dtype)
    x = jnp.asarray(x, dtype)
    least = jnp.finfo(dtype).minexp
    held = _power2_bound(dtype, reach)
    # An integral `k`'s float halves where its bound is an integer, so a clipped `k` stays one, in whatever
    # dtype the clip promotes to; a fractional bound's, which the integer halves truncate, theirs.
    halves = (held <= two_factor_reach(dtype) and integral and dtype == jnp.float32
              and float(held).is_integer())
    # Held as float32, which holds every exponent within the bound exactly: no narrow integer `k` wraps.
    k = jnp.clip(jnp.asarray(k, jnp.float32), -held, held)
    if halves:
        half = jnp.floor(k * np.float32(0.5))
        return x * whole_power2(k - half) * whole_power2(half)
    if held <= two_factor_reach(dtype):
        # The half truncated by its conversion, an integer only at each factor's bias: an int32 half or a
        # float `trunc` spilled the A100's recurrence and attention launches (row 2519).
        half = (k * np.float32(0.5)).astype(jnp.int32)
        return (x * exact_power2(half, dtype)
                * exact_power2((k - half.astype(jnp.float32)).astype(jnp.int32), dtype))
    # The middle `k - 2o` within `nmant + 4` of zero wherever `o` is held: `held` is at most three times
    # `-minexp`.
    outer = jnp.where(jnp.abs(k) <= -least, 0,
                      jnp.clip((k * np.float32(0.5)).astype(jnp.int32), least, -least))
    side = exact_power2(outer, dtype)
    return x * side * exact_power2(k.astype(jnp.int32) - 2 * outer, dtype) * side


_exp = contracted("test_accurate_exp_holds_every_order")(
    tangents.derived(_exp_value, lambda base2: "exp2" if base2 else "exp", nondiff_argnums=(0,)))
"""`_exp_value`, its derivative the engine's (`tools.algebra.tangent_cases`' `exp` and `exp2`)."""


def accurate_exp(x, *, base2: bool = False) -> jax.Array:
    """`e^x` (`2^x` where `base2`) to fp32's rounding in every form, not the run's (`Numerics.forms`): the
    recurrences' decays (a scan's, `A = -exp(A_log)`, the softplus's), where an fp32 default path must meet
    its upstream's bound. The backend's own where it is so (a GPU's and a CPU's default, a GH200's that of
    `jax.lax.AccuracyMode.HIGHEST` bit for bit); on a device whose exp is not
    (`GpuTarget.accurate_exp`, every TPU's) below float64, Dew's own on the vector unit's adds and
    multiplies (`_exp_value`): a TPU's default fp32 exp, of a reduced argument alike, held Mamba-2's layer
    cell farther from float64 than its CPU float32, and its HIGHEST mode slows the cell's training step in
    its scan's decays; Dew's own polynomial holds the precision at the default's pace."""
    from dew.nn.kernels.generation import gpu_target

    x = jnp.asarray(x)
    if gpu_target().accurate_exp or x.dtype == jnp.float64:
        return jnp.exp2(x) if base2 else jnp.exp(x)
    return _exp(base2, x.astype(jnp.float32)).astype(x.dtype)


def logistic_value(x) -> jax.Array:
    """`1 / (1 + e^-x)` in at least float32, its exp accurate (`accurate_exp`) and a true division: the one
    logistic's arithmetic, which `activations.logistic` declares its tangent over and a kernel's body, which
    differentiates nothing, calls as it is (`activation_and_slope`, the recurrence step's and conv's). JAX's
    derivative of it is no number where `e^-x` overflows (below x near -88 in fp32): what JAX differentiates
    takes `activations.logistic`."""
    work = widened(x)
    return 1.0 / (1.0 + accurate_exp(-work))


def logistic_and_slope(x) -> tuple[jax.Array, jax.Array]:
    """The one logistic's value `s(x)` and derivative (`logistic_value`), as a kernel's body differentiates it
    by hand, by the run's numerics as `activations.logistic`'s derived tangent is
    (`tools.algebra.tangent_cases`' `logistic`): the fast forms' `s (1 - s)`, JAX's own, which reads the
    rounded `s(x)`, one past x near 17 in fp32, its derivative then zero where float64's is 4.1e-8; the
    accurate forms' `s(x) s(-x)`, which keeps it."""
    from dew.nn.kernels import generation

    value = logistic_value(x)
    if generation.numerics().accurate:
        return value, value * logistic_value(-jnp.asarray(x))
    return value, value * (1 - value)


def softplus_series(x) -> jax.Array:
    """`jax.nn.softplus(x)`'s value, `log(1 + exp(x))`, with no `log1p`, which a Mosaic GPU kernel's body
    lowers none of: its larger part plus `log1p` of the smaller's exponential `y` in (0, 1], the `log1p` by
    its series in `s = y / (2 + y)`, at most a third, `2 (s + s^3 / 3 + s^5 / 5 + ...)` to its working
    dtype's rounding (`_series_terms`). Its leading term `2 s` formed as `y / (1 + y / 2)`,
    normal wherever `y` is, the series in `s^2` alone: `s` itself, half of `y` near fp32's least normal
    (`x` near -87), is subnormal, which a target flushing them (a TPU's, a GPU's) made zero, and the softplus
    with it, where `y` is the answer; `s^2` underflowing leaves the series its first term, one. Summed as `y`
    plus `2 s (s^2 / 3 + ...) - y^2 / (2 + y)`, its one large rounding the last, as exact as XLA's CPU `log1p`
    (jax 0.12.1). In at least float32, rounded once to `x`'s dtype; derivative `activations.logistic`."""
    given = jnp.asarray(x)
    x = widened(given)
    y = accurate_exp(-jnp.abs(x))
    leading = y / (1.0 + 0.5 * y)
    square = 0.25 * (leading * leading)
    tail = jnp.zeros_like(y)
    for odd in range(_series_terms(x.dtype), 1, -2):
        tail = (tail + 1.0 / odd) * square
    return (jnp.maximum(x, 0) + (y + (leading * tail - y * y / (2.0 + y)))).astype(given.dtype)


def _series_terms(dtype) -> int:
    """The last odd power `softplus`'s series keeps in `dtype`: past it the next term relative to the
    first, `s^(n + 1) / (n + 2)` at `s`'s most, a third, is under `dtype`'s rounding (15 terms to s^29 in
    float64, 7 to s^13 in float32)."""
    rounding, last = float(jnp.finfo(dtype).eps), 1
    while (1 / 3) ** (last + 1) / (last + 2) >= rounding:
        last += 2
    return last


def _softplus_value(x) -> jax.Array:
    """`softplus`'s value: on a GPU, JAX's own (`jax.nn.softplus`, the backend's `log1p`) in at least float32,
    rounded once to `x`'s dtype, as PyTorch's opmath and MaxText's take it; on any other platform, and under
    the accurate forms on a target whose `log1p` is not accurate (`GpuTarget.accurate_exp`), the series
    (`softplus_series`): a TPU's `log1p` is 1.4e-4 from float64 on a v5e, which held a Mamba-2 layer's output
    at 2.9e-5 from float64 where the series holds it at 1.4e-6 (row 7062), and a CPU's, vectorized on an
    AVX-512 host, served a delta net's slot readout 2.25 times as far from float64 placed after another body
    as alone."""
    from dew.nn.kernels.generation import gpu_target, numerics

    given = jnp.asarray(x)
    if numerics().accurate and not gpu_target().accurate_exp:
        return softplus_series(given)

    def native(value: jax.Array) -> jax.Array:
        return jax.nn.softplus(widened(value)).astype(value.dtype)

    return jax.lax.platform_dependent(given, **on_cuda(native), rocm=native, default=softplus_series)


softplus = contracted("test_softplus_holds_every_order")(tangents.derived(_softplus_value, "softplus"))
"""Dew's one softplus (`_softplus_value`, its derivative the engine's, `tools.algebra.tangent_cases`'
`softplus`), which every softplus of `src/dew` calls (tools/lint_slop.py's SLOP030); a kernel's body, which
differentiates nothing and whose Mosaic GPU lowering has no `log1p`, calls `softplus_series`."""


def iteration_dtype() -> jnp.dtype:
    """The dtype an optimizer's matrix iteration (Muon's and M3's Newton-Schulz, `dew.newton_schulz`)
    multiplies in under the run's numerics: in its fast forms, bfloat16 for any 16-bit compute dtype (the
    measured default under bf16-mixed, faster than TF32 and IEEE float32) and its compute dtype otherwise;
    at least float32 of it in its accurate ones; a float64 run iterates in float64. Never float16, whose
    range holds neither the iteration's Frobenius norm past 256 nor optax's 1e-8 under it, which rounds to
    zero there, so a zero update (a zero-initialized output projection's upstream matrices at the first
    step) divides zero by zero."""
    from dew.nn.kernels.generation import numerics

    held = numerics()
    compute = jnp.dtype(held.dtypes.compute)
    if held.accurate:
        return jnp.promote_types(compute, jnp.float32)
    return jnp.dtype(jnp.bfloat16) if compute.itemsize == 2 else compute


def exact_products(precision: jax.lax.PrecisionLike, dtype: DTypeLike) -> bool:
    """Whether a route that multiplies `dtype` operands whole with float32 sums (an fp32 FMA, a 16-bit
    operand's exact product, fp32 operands in bf16 parts that hold their 24 bits) computes the declaration
    `effective_precision(precision)`: a precision level, each a floor (DEFAULT, HIGH, HIGHEST), or a dot
    algorithm whose products are whole for these operands (F32_F32_F32, and a 16-bit operand's own
    BF16_BF16_F32 or F16_F16_F32); not an algorithm that narrows them (TF32's, bf16 parts of an fp32
    product) or widens them (F64), which a route hands to XLA, which computes it."""
    whole = {"DEFAULT", "HIGH", "HIGHEST", "F32_F32_F32"}
    if (own := own_preset(dtype)) is not None:
        whole.add(own.name)
    return precision_names(effective_precision(precision)) <= whole


def products_dtype(*operands) -> jnp.dtype | None:
    """The dtype `operands` multiply in, by jax's implicit promotion of the dtypes they hold: a JAX value's
    own (a float64 formed under x64 keeps it where x64 is off, as JAX keeps it) and a host array's as JAX
    reads an array (`jax.dtypes.canonicalize_dtype`: its float64 is float32 there). Operands of one dtype
    multiply in it, and JAX is asked to promote differing ones alone: asked of float64 dtype objects where
    x64 is off, it reads a request for a dtype it does not grant there and warns, though the operands hold
    it. None where an 8-bit float takes part, which jax promotes with nothing and whose product has no
    precision to resolve."""
    dtypes = [jnp.dtype(operand.dtype) if isinstance(operand, jax.Array)
              else jax.dtypes.canonicalize_dtype(operand.dtype) for operand in operands]
    if any(jnp.issubdtype(dtype, jnp.floating) and jnp.finfo(dtype).bits < 16 for dtype in dtypes):
        return None
    return dtypes[0] if len(set(dtypes)) == 1 else jnp.result_type(*dtypes)


def _intercepted() -> bool:
    """Whether this thread traces a quantized model's method (`dew._cache.QUANTIZED_TRACE`, which jit's
    cache keys on), whose sums are Qwix's products' fp32 ones throughout: Dew's wide CPU test arithmetic
    takes none of them in float64 (`sums_in_float64`, `compensates_loops`), so the quantized model compares
    bitwise with the unquantized one under `FP32_SUMS`."""
    from dew._cache import QUANTIZED_TRACE

    return QUANTIZED_TRACE.value is not None


_OWN_DERIVATIVES = (core.primitives.custom_vjp_call_p, core.primitives.custom_jvp_call_p)
"""JAX's primitives for a function that states its own derivative (`jax.custom_vjp`, `jax.custom_jvp`)."""


def _own_backward(jaxpr) -> bool:
    """Whether a product's trace states a derivative of its own (a `jax.custom_vjp`, as Qwix's
    quantized products are when Qwix quantizes a model directly, or a `jax.custom_jvp`), in it or any
    program inside it (`dew.nn.programs.equations`): a product its library owns, which `accumulated`
    neither widens nor transposes, since a transpose would differentiate its primal instead."""
    return any(eqn.primitive in _OWN_DERIVATIVES for eqn in equations(jaxpr))


FP32_SUMS = "F32_F32_F32"
"""JAX's dot algorithm of fp32 operands summed in fp32: as a process's or a scope's default matmul
precision, the statement that its fp32 products sum as an accelerator sums them, which `accumulated`
honors on a CPU."""


WIDE_CPU_ARITHMETIC = "DEW_WIDE_CPU_ARITHMETIC"
"""The environment variable that, set to 1, has a process's CPU programs take the arithmetic Dew's
tests hold a CPU to: float32 products summed in float64 and rounded once (`accumulated`, `spread`), a
loop's running sum of them compensated so it rounds once too (`compensates_loops`), and a float32
reduction taken in float64 and rounded once (`widened_reduction`). Read as each program is traced;
set by the tests' environment (tests/lane_environment.py), never by the library, which without it
takes none of these forms on any platform. Each such site chooses the wide form by the platform the
program is lowered for (`platform_dependent`, or for a loop's carry the platform its code is chosen
for), so a test that lowers for an accelerator keeps the target's."""


@_facts.traced_fact
def wide_cpu_arithmetic() -> bool:
    """Whether this process runs wide CPU arithmetic (`WIDE_CPU_ARITHMETIC`): a fact each trace reading it
    records, so a value held from one (a rewritten body, a marked span) is made again under the other."""
    return _environment.read(WIDE_CPU_ARITHMETIC) == "1"


def _float32_products(*operands) -> bool:
    """Whether these operands multiply in float32 as Dew's own products: float32 arrays, outside a quantized
    model's trace (`_intercepted`)."""
    return (not _intercepted() and all(isinstance(operand, jax.Array | np.ndarray) for operand in operands)
            and products_dtype(*operands) == jnp.dtype(jnp.float32))


def sums_in_float64(*operands) -> bool:
    """Whether a CPU takes these operands' product as one sum in float64, rounded once (`accumulated`):
    Dew's wide CPU arithmetic's float32 products, in no scope that states fp32 sums (`FP32_SUMS`). A product
    that sums them otherwise in fp32 (any other process or scope) reads this to choose its own order."""
    return wide_cpu_arithmetic() and _float32_products(*operands) and _facts.matmul_precision() != FP32_SUMS


def float64_sum(product: Callable[..., jax.Array], *operands, dtype: DTypeLike, counts: int = 0) -> jax.Array:
    """`product(*operands)`, a sum of products, taken in float64 from its operands widened exactly and
    rounded once to `dtype`, under `jax.enable_x64` for its own trace: the sum `accumulated` takes on a
    CPU under Dew's wide arithmetic (`WIDE_CPU_ARITHMETIC`), with no platform of its own to choose.
    Its products run at HIGHEST precision, whatever fp32 algorithm the caller bound, which would
    narrow float64 operands back to float32. Its last `counts` operands (a ragged dot's group sizes) multiply
    nothing and pass through as they are."""
    with jax.enable_x64(new_val=True):
        wide = product(*_widened(operands, counts), precision=jax.lax.Precision.HIGHEST,
                       preferred_element_type=None)
        return wide.astype(dtype)


def _widened(operands, counts: int = 0) -> list[jax.Array]:
    """`operands` as the float64 operands of their float32 product: each converted to the dtype they
    multiply in (`products_dtype`), as the product converts them, then widened exactly, a subnormal from
    its bits where XLA:CPU's cast flushes it (`widened_exactly`, rows 8966, 9780)."""
    multiplied = operands[:len(operands) - counts]
    dtype = products_dtype(*multiplied)
    widened = [widened_exactly(operand.astype(dtype), jnp.float64) for operand in multiplied]
    return widened + list(operands[len(multiplied):])


def widened_reduction(reduction: Callable[..., Sequence[jax.Array]],
                      *operands: jax.Array) -> tuple[jax.Array, ...]:
    """`reduction(*operands)`, a reduction returning arrays: the plain one, but in a process running wide
    CPU arithmetic (`WIDE_CPU_ARITHMETIC`, Dew's tests) a CPU takes it over the float32 operands widened
    exactly to float64, each float64 result rounded once back to float32, as `accumulated` takes a
    product's sums: XLA's CPU compiler runs a reduction with a combine of its own as one loop over the
    row, rounding at each step. A process without the setting, or operands not float32, take the plain
    reduction on every platform, chosen by the platform a program is lowered for (`platform_dependent`).
    The widened path is a protected span of its own (`_protected`), whatever span its caller is in: a
    rewrite that moved its casts or reordered its sum would undo the widening. The plain reduction is the
    caller's math, rewritten as any other."""
    if (_cache.INLINE_DEFAULT.value or not wide_cpu_arithmetic()
            or not any(operand.dtype == jnp.float32 for operand in operands)):
        return tuple(reduction(*operands))

    @_protected
    def wide(*operands):
        with jax.enable_x64(new_val=True):
            # Widened from its bits, where XLA:CPU's cast flushes a subnormal (`widened_exactly`).
            reduced = reduction(*(widened_exactly(operand, jnp.float64) if operand.dtype == jnp.float32
                                  else operand for operand in operands))
            return tuple(term.astype(jnp.float32) if term.dtype == jnp.float64 else term for term in reduced)

    return tuple(jax.lax.platform_dependent(*operands, cpu=wide, default=lambda *operands: tuple(
        reduction(*operands))))


def float64_summed(product: Callable[..., jax.Array], *operands) -> jax.Array:
    """Sum float32 products in float64 on CPUs, including derivatives and in user processes.
    Accelerators, wider operands and custom pullbacks keep their own arithmetic. The portable
    recurrence uses this for sums sensitive to the order of CPU instructions."""
    if not _float32_products(*operands):
        return product(*operands, preferred_element_type=None)
    return _wide(product, None, *operands)


def accumulated(product: Callable[..., jax.Array], *operands,
                preferred_element_type: DTypeLike | None = None, parameter: int | None = None) -> jax.Array:
    """Run the product at its requested precision. Under `WIDE_CPU_ARITHMETIC`, a test
    process sums float32 products on the CPU in float64, rounding once to the output dtype.
    The same rule applies to tangents and cotangents. Leave custom derivatives, quantized
    products and explicit `FP32_SUMS` scopes to the caller.

    Otherwise a CPU sums the gradient of a layer's `parameter` (the operand at that index, its kernel)
    over the product's positions in Dew's blocks (`_parameter_blocked`), not in the blocks XLA:CPU's
    library sizes by the host's cache: its forward and its other operands' cotangents are the product's
    own.

    The lowering platform chooses the sum. A CPU compiling for an accelerator must still
    emit its native contraction. A declaration being inlined needs only that default arm.
    """
    if _ragged(product):
        return ragged(product, *operands, preferred_element_type=preferred_element_type, summed_wide=True)
    if not sums_in_float64(*operands):
        if parameter is not None and (blocked := _parameter_blocked(
                product, preferred_element_type, operands, parameter)) is not None:
            return blocked
        return product(*operands, preferred_element_type=preferred_element_type)
    return _wide(product, preferred_element_type, *operands)


def _parameter_blocked(product: Callable[..., jax.Array], preferred_element_type, operands: tuple,
                       parameter: int) -> jax.Array | None:
    """`accumulated`'s product of a layer's float32 `parameter` (`jax.lax.dot_general`'s right operand, a
    kernel) whose cotangent a CPU sums over the input's positions (its axes the product neither contracts
    nor batches) in Dew's blocks (`positions_dot_p`): about `N / B + B` float32 roundings, every host alike.
    XLA:CPU's library splits the positions' sum into blocks it sizes by the host's L1 data cache at run time
    (a 320-position sum two of 160 on a 32 KB cache, one of 320 on a 48 KB one), so a layer's gradient over
    one layout of a call's positions moved against another's with the host (rows 19046, 16770, 16924: a
    Mamba layer over forks, 1.83 times its own rows' error on a 48 KB host). The forward and the input's
    cotangent are the product's own, the product placed where it states (`out_sharding`: a contraction
    Explicit axes split on both sides, `contracted_alike`'s, row 19758). The kernel's cotangent is JAX's
    transpose of the product for it (`lax._dot_general_transpose_rhs`), its contraction bound as
    `positions_dot_p`, placed where the kernel is (a tensor mesh's columns or features kept, rows 19736,
    19758); positions an Explicit axis splits are each device's own blocks, summed over the devices
    (`shard_map`, `psum`), but over an axis the kernel is `reduced` on (a gathered weight's,
    `Loop(gathered='sharded')`): there each device's sum is left its partial, typed `unreduced` as JAX types
    a reduced operand's cotangent, which the gather's transpose sums (row 19781). A CPU's trace, which may
    lower for another platform (`TRACED_MARKED`), chooses by the platform a program lowers for, an
    accelerator's the plain product, its program a `dot_general` to every reader of it (flops, the fuser,
    GEMM routing), its blocks traced by a CPU's lowering alone (row 19735: a context of no tokens). None where
    the call's code is chosen for an accelerator (`generation.backend`), whose trace then stages no CPU arm
    of a layer's product nor its derivative (row 19737: an accelerator's fit staged both arms of each
    projection), or where the product is no such kernel's: another contraction, a parameter on the left, an
    operand of partial sums (`holds_partial`)."""
    from dew.nn.kernels.generation import backend

    if (parameter != 1 or _cache.INLINE_DEFAULT.value or backend() != "cpu"
            or not _float32_products(*operands)):
        return None
    if (key := _contraction(product, preferred_element_type)) is None or key[0] is not jax.lax.dot_general:
        return None
    lhs, rhs = operands
    keywords = product.keywords if isinstance(product, functools.partial) else {}
    numbers = keywords.get("dimension_numbers")
    if numbers is None or holds_partial(lhs) or holds_partial(rhs):
        return None
    written = functools.partial(product, preferred_element_type=preferred_element_type)
    # The kernel cotangent's parameters as JAX's dot wrapper canonicalizes the product's at its call: a named
    # precision as JAX's enum, an omitted one the run's configured, its result's dtype JAX's.
    stated = canonical_precision(keywords.get("precision"))
    result_dtype = (None if preferred_element_type is None
                    else jax.dtypes.canonicalize_dtype(preferred_element_type))
    (contracted, against), (lhs_batch, rhs_batch) = numbers
    # JAX's transpose of the product for its right operand: the cotangent `[batch, positions, columns]`
    # contracted with the input over the positions, `[batch, columns, rows]` laid back as the kernel is.
    positions = [axis for axis in range(lhs.ndim) if axis not in contracted and axis not in lhs_batch]
    columns = [axis for axis in range(rhs.ndim) if axis not in against and axis not in rhs_batch]
    held = range(len(lhs_batch), len(lhs_batch) + len(positions))
    summed = ((tuple(held), tuple(positions)), (tuple(range(len(lhs_batch))), tuple(lhs_batch)))
    laid = [*rhs_batch, *columns, *np.take(against, np.argsort(contracted))]
    restored = tuple(int(axis) for axis in np.argsort(laid))
    placed = explicit_placement(jax.typeof(rhs))
    whole = frozenset() if placed is None else placed.spec.reduced
    # The mesh axes an Explicit placement splits the positions over, in the mesh's order, and the batches' and
    # positions' placement the output's cotangent is read at: the input's.
    split = explicit_placement(jax.typeof(lhs))
    mesh, across, read = None, (), ()
    if split is not None:
        entries = spec_partitions(split.spec, lhs.ndim)
        over = {name for position in positions for name in mesh_axes(entries[position])}
        mesh, across = split.mesh, tuple(axis for axis in split.mesh.axis_names if axis in over)
        read = tuple(entries[axis] for axis in (*lhs_batch, *positions))
    # The axes the kernel is reduced on that split the positions: each device's sum over its own is left a
    # partial (`unreduced`), the others summed.
    partial = frozenset(axis for axis in across if axis in whole)
    summing = tuple(axis for axis in across if axis not in whole)
    landed = None if placed is None else jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(
        *(spec_partitions(placed.spec, rhs.ndim)[axis] for axis in laid), unreduced=partial))

    def kernel_cotangent(lhs: jax.Array, rhs: jax.Array, cotangent: jax.Array) -> jax.Array:
        def local(cotangent, lhs, out_sharding):
            return positions_dot_p.bind(cotangent, lhs, dimension_numbers=summed, precision=stated,
                                        preferred_element_type=result_dtype, out_sharding=out_sharding)

        with contextlib.nullcontext() if mesh is None else jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
            cotangent = _read_as_placed(cotangent, read)
            if mesh is None or not across:
                part = local(cotangent, lhs, landed)
            else:
                # Each operand's placement over the mapped axes, the sums it carries over them alone: a sum
                # over another axis is no mapped axis's, which the map refuses.
                specs = tuple(
                    (kept := kept_axes(jax.typeof(x).sharding.spec, lambda axis: axis in across)).update(
                        reduced=kept.reduced & set(across), unreduced=kept.unreduced & set(across))
                    for x in (cotangent, lhs))

                def partials(cotangent, lhs):
                    part = local(cotangent, lhs, None)
                    return jax.lax.psum(part, summing) if summing else part

                part = jax.shard_map(partials, mesh=mesh, in_specs=specs,
                                     out_specs=jax.sharding.PartitionSpec(unreduced=partial),
                                     axis_names=frozenset(across), check_vma=False)(cotangent, lhs)
                part = part if landed is None else jax.sharding.reshard(part, landed)
        return summed_to(jnp.transpose(part, restored).astype(rhs.dtype), rhs)

    def pulled(saved, operands, cotangent, live):
        del saved
        lhs, rhs = operands

        def transposed(index: int) -> jax.Array:
            if index == 1:
                return kernel_cotangent(lhs, rhs, cotangent)
            (part,) = jax.linear_transpose(lambda operand: written(operand, rhs), lhs)(cotangent)
            return part

        return tuple(transposed(index) for index in live)

    blocked = bind(Statement("test_a_cpu_sum_of_products_holds_every_order", meaning=written),
                   Realization(written, pulled=pulled))
    return jax.lax.platform_dependent(lhs, rhs, cpu=blocked, default=written)


def _read_as_placed(cotangent: jax.Array, read: tuple) -> jax.Array:
    """A product's output `cotangent` placed as its input places its batches and positions (`read`, their
    entries), its columns on the axes those leave it (`_parameter_blocked`'s kernel cotangent): a stated
    output's otherwise (`out_sharding`, row 19758: a replicated one beside positions an Explicit axis splits),
    which the contraction over the positions could not read."""
    given = explicit_placement(jax.typeof(cotangent))
    if given is None:
        return cotangent
    taken = {name for entry in read for name in mesh_axes(entry)}
    left = kept_axes(given.spec, lambda name: name not in taken)
    columns = spec_partitions(left, cotangent.ndim)[len(read):]
    return resharded_as(given.spec.update(partitions=(*read, *columns)), cotangent)


def _wide(product: Callable[..., jax.Array], preferred_element_type, *operands) -> jax.Array:
    """`_summed_wide` of `product`, a contraction of JAX's traced once for its operands' types
    (`_traced_once`), any other product traced here: `accumulated`'s and `float64_summed`'s wide sum."""
    if _cache.INLINE_DEFAULT.value:
        return product(*operands, preferred_element_type=preferred_element_type)
    if (key := _contraction(product, preferred_element_type)) is not None:
        return _traced_once(key)(*operands)
    return _summed_wide(product, preferred_element_type, *operands)


def ragged(product: Callable[..., jax.Array], *operands, preferred_element_type: DTypeLike | None = None,
           summed_wide: bool = False, narrow: Callable[..., jax.Array] | None = None) -> jax.Array:
    """`product(*operands, preferred_element_type=...)`, a ragged dot (`jax.lax.ragged_dot_general` bound,
    `_ragged`; its last operand its group sizes, which count its rows and multiply nothing): where its groups
    are statically none (the sizes' last axis empty) and count its rows (`_counts_groups`) its zeros
    (`_no_groups`), as it multiplies no row; else, `summed_wide` (`accumulated`'s), its products summed as a
    wide CPU process sums them (`_summed_wide`, over the program traced here, none traced twice), or as
    written: `narrow`, where given, the product as written, called as `product` is, its derivatives its own (a
    transposed read's, `xla_products.xla_ragged_dot`), a wide CPU sum's still the float64 sum's of `product`.
    XLA's CUDA backend refuses a ragged dot of no
    groups (row 14112: a forward's legalization left its result unmaterialized, a kernel gradient's
    contraction aborted the process; a bank of no experts on a GH200). Every ragged product Dew forms passes
    here (`accumulated`'s, `xla_products.placed_ragged_dot`'s, the fuser's dot as written)."""
    *multiplied, sizes = operands
    traced = None
    if not jnp.shape(sizes)[-1]:
        traced = jax.make_jaxpr(functools.partial(product, preferred_element_type=preferred_element_type))(
            *operands)
        if _counts_groups(traced, product):
            return _no_groups(traced, operands)
    if summed_wide and not _cache.INLINE_DEFAULT.value and sums_in_float64(*multiplied):
        return _summed_wide(product, preferred_element_type, *operands, counts=1, traced=traced,
                            narrow=narrow)
    return (narrow or product)(*operands, preferred_element_type=preferred_element_type)


def _counts_groups(traced: core.Jaxpr, product: Callable) -> bool:
    """Whether the ragged dot `traced` (`product`'s program) has its group sizes count its rows: its rows'
    ragged axis one it keeps or contracts (JAX's ragged non-contracting and contracting modes), not a batch
    axis (its ragged-batch mode, a batched dot whatever its sizes, which it reads not at all:
    `jax.lax.ragged_dot_general`; row 14112: two [2, 1, 1] operands of 2s and 3s
    batched on their ragged axis are two 6s at sizes of no groups, not zeros). Its dimension numbers read
    at any depth of the program (`programs.equations`: a product jitted or wrapped); a product that binds
    no ragged dot is refused."""
    numbers = next((equation.params["ragged_dot_dimension_numbers"] for equation in equations(traced)
                    if "ragged_dot_dimension_numbers" in equation.params), None)
    if numbers is None:
        raise ValueError(f"precision.ragged multiplies a ragged dot, and {product!r} binds none")
    (ragged_axis,) = numbers.lhs_ragged_dimensions
    _, (batch_axes, _) = numbers.dot_dimension_numbers
    return ragged_axis not in batch_axes


def _no_groups(traced: core.Jaxpr, operands: tuple) -> jax.Array:
    """A ragged dot of no groups' zeros (`traced`, its program), typed as the product is: its traced aval's
    dtype (a float64 one's outside x64 too), weakness and Explicit placement, made where a product of its
    operands would be (`sharding.placed_zeros`: traced, at that placement; eagerly, on its operands' mesh of
    devices or the one device they are committed to), varying as its operands vary. A constant, its derivative
    zero at every order (row 14112: a mesh entered while a jit traced a closure's concrete bank)."""
    from dew.nn.sharding import placed_zeros, varying_like

    # The one array a ragged dot returns.
    typed = next(aval for aval in traced.out_avals if isinstance(aval, ShapedArray))
    placement = typed.sharding if isinstance(typed.sharding, jax.sharding.NamedSharding) else None
    zeros = placed_zeros(typed.shape, typed.dtype, placement, *operands, weak_type=typed.weak_type)
    return varying_like(zeros, *operands)


def _ragged(product: Callable) -> bool:
    """Whether `product` is `jax.lax.ragged_dot_general` (bound through `functools.partial`s), whose last
    operand is its group sizes."""
    while isinstance(product, functools.partial) and type(product) is functools.partial:
        product = product.func
    return product is jax.lax.ragged_dot_general


CONTRACTIONS = (jnp.einsum, jnp.matmul, jnp.dot, jnp.tensordot, jnp.vdot, jnp.inner, jax.lax.dot_general)
"""The contractions `accumulated` traces once a call (`_contraction`): JAX's own, whose trace states no
derivative of its own (`_own_backward`) and depends on its operands' types and its arguments alone."""

_REACHED = {jnp.einsum: ("einsum", "dot_general"), jnp.dot: ("dot", "dot_general")}
"""The ops of JAX's a contraction reaches, as Qwix names the ops it intercepts, where more than
`dot_general` (which every other contraction calls through)."""


_RULED = ("dot_general", "einsum", "dot")
"""Every op of JAX's a quantized site reads Qwix's rule of (`qwix_rule`, `_REACHED`)."""


def interception_token():
    """The providers of Qwix's whose interception this thread is within (`qwix.active_interception_token`:
    one per provider entered, whatever rules they answer, a provider intercepting Qwix's rule queries alone
    among them), None where none is; none where no code imported Qwix, which no provider enters unimported."""
    qwix = sys.modules.get("qwix")
    return None if qwix is None else qwix.active_interception_token()


@dataclasses.dataclass(frozen=True)
class HeldRules:
    """Qwix's rule of each op a quantized site reads, as a declared call held them (`held_rules`), none
    among them as authoritative as the rest: equal, and hashed, by their statement (`dew._facts.stated`: a
    rule's lists and mappings stated canonically), so a trace's key holds them; the rules themselves beside
    it."""

    statement: Hashable
    rules: tuple = dataclasses.field(compare=False)


def _rules_held(token) -> HeldRules | None:
    """The rules a declared derivative's call held (`dew._cache.QWIX_RULES`) within its rule where no
    provider entered or left since it began (`token` the one it began within, `QWIX_AROUND`); else None."""
    from dew._cache import QWIX_AROUND, QWIX_RULES

    held = QWIX_RULES.value
    return held if held is not None and token == QWIX_AROUND.value else None


def _path(token) -> tuple | None:
    """The calling module's path as Qwix's providers match their rules against it
    (`qwix.pallas.current_module_path`) where they intercept (`token`) and no declared call's rules answer
    (`_rules_held`); else None."""
    if token is None or _rules_held(token) is not None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.current_module_path()


def _answered(op: str, token, path: tuple | None):
    """Qwix's rule for `op` within `token`'s providers at the module `path` names: a declared call's held
    one where it answers (`_rules_held`), else the providers' own, read only (`qwix.pallas.get_rule_at`), None
    where none intercepts."""
    held = _rules_held(token)
    if held is not None:
        return next(rule for name, rule in held.rules if name == op)
    if path is None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.get_rule_at(op, path)


def held_rules() -> HeldRules:
    """Each op's rule a quantized site reads (`_RULED`) as Qwix's rule answers here (`qwix_rule`): what a
    declared derivative's call holds for its rule, which JAX may trace past Qwix's interception or within
    another provider's module (`dew._cache.QWIX_RULES`)."""
    token = interception_token()
    path = _path(token)
    rules = tuple((op, _answered(op, token, path)) for op in _RULED)
    return HeldRules(_facts.stated(rules), rules)


def _scope() -> tuple:
    """The scope Qwix's rule answers in: this thread's providers (`interception_token`) and the rules a
    declared call held where they answer (`_rules_held`)."""
    token = interception_token()
    return token, _rules_held(token)


def qwix_rule(op: str = "dot_general"):
    """Qwix's rule for `op` at the calling module where Qwix intercepts this thread's products, or as a
    declared derivative's call held it for its reverse (`held_rules`), None elsewhere and where none matches:
    every quantized site's one read of its rule (`dew.nn.attention_quantized.owner`, `dew.nn.dense`'s
    layers, `_quantized`), alike under Dew's quantization and a model Qwix quantizes directly, unmatched and
    unintercepted as matched. A fact (`_rule_here`) whose answers hold within the scope they are read in
    (`_scope`), each recording asking it again at the module it was read at as placed from where that
    recording began (`_from_begin`): a held span taken in a sibling module asks at the sibling's, a
    restarted program at the child root it applies wherever it is called; two providers' entries two scopes,
    a program holding where it began (`qwix_entry`); a value made outside Qwix's interception holds on its
    None, asked again where one opens; a trace around a quantized model's call (a `dew.jit` step) holds on
    what it reads itself, never on the rules the call's provider answers."""
    token = interception_token()
    rule = _rule_here(op, None if (path := _path(token)) is None else ("here", path))
    if token is None or _rules_held(token) is not None:
        return rule
    from qwix import pallas as qwix_pallas

    # The providers' own selection, counted as Qwix's ops count theirs (`get_unused_rules`): the rule read.
    return qwix_pallas.get_current_rule(op)


def _placed_path(token, place: tuple | None) -> tuple | None:
    """The module path `place` names (`_rule_here`'s): `("here", path)` the calling module's own, as read,
    and `("at", path)` that path, `("within", suffix)` the calling module's path and `suffix` beneath it,
    None the calling module's (`_path`), as a read where no path answers (outside Qwix's interception, a
    declared call's held rules) is asked again."""
    here = _path(token)
    if place is None or place[0] != "within":
        return here if place is None else place[1]
    return None if here is None else (*here, *place[1])


@_facts.noted
def _root():
    """The root of the calling module's tree where Qwix intercepts (`qwix.pallas.current_module_root`), None
    elsewhere: an identity each recording notes as it opens, which tells a path read in its own tree from
    one read in a model applied afresh within it (`_from_begin`), both paths counting from ()."""
    if interception_token() is None:
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.current_module_root()


def _from_begin(question: tuple, opened) -> tuple:
    """`_rule_here`'s question as a recording that opened as `opened` holds it (`dew._facts.Located`): a
    path read in the tree the recording began in (`_root`) beneath the module it began at (`_entry`'s
    path) as `("within", suffix)`, asked again beneath wherever its value is taken (a held span's
    sibling); any other, read in a model applied afresh (its own root) or outside where it began, `("at",
    path)`, asked there wherever it is taken. A question placed `at` stays so."""
    op, place = question
    path = _placed_path(interception_token(), place)
    if place is None or path is None or place[0] == "at":
        return question
    begun = opened.get(_entry)
    start = None if begun is None else begun[1]
    if (start is None or _root() is not opened.get(_root)
            or tuple(path[:len(start)]) != tuple(start)):
        return op, ("at", tuple(path))
    return op, ("within", tuple(path[len(start):]))


@_facts.scoped_fact(_scope, located=_from_begin)
def _rule_here(op: str, place: tuple | None):
    """Qwix's rule for `op` as it answers at the module `place` names (`_placed_path`, `_answered`), read
    only: what a recording holds and asks again (`qwix_rule`'s fact), placed from where it began
    (`_from_begin`)."""
    token = interception_token()
    return _answered(op, token, _placed_path(token, place))


_UNSTATED = "unstated"
"""The providers' stack as `_entry` answers it where one of them states none of what decides its ops: what
a program made under it is made under is held for no later call (`dew._facts.unreused`)."""


def _entry() -> tuple:
    """Where a program begins as Qwix decides its products: the active providers' dispatch keys (their kinds,
    rules and own options) in the order their dispatch falls through them (`qwix.pallas.active_rules`), the
    calling module's path (`_path`), and a declared call's held rules (`_rules_held`), each stated, none where
    there is none."""
    token = interception_token()
    held = _rules_held(token)
    statement = None if held is None else held.statement
    if token is None:
        return (), None, statement
    from qwix import pallas as qwix_pallas

    stack = qwix_pallas.active_rules()
    # A provider stating none of what decides its ops (`dispatch_key`: routines injected, arrays held).
    stated = _UNSTATED if any(key is None for key in stack) else _facts.stated(stack)
    return stated, _path(token), statement


@_facts.entry_fact
@_facts.scoped_fact(_entry)
def qwix_entry() -> tuple:
    """Where a program begins as Qwix decides its products (`_entry`): a fact each program's trace reads as
    it begins (`dew._facts.entry_fact`), so a program made under one provider stack, at one module, holds
    there alone, though its rule reads within a child's or another provider's scope never reach it; held by
    the recordings opened where it answers alike (its own scope), never by one enclosing it elsewhere. Under
    a provider stating none of what decides its ops, what the trace makes is held for no later call."""
    entry = _entry()
    if entry[0] == _UNSTATED:
        _facts.unreused()
    return entry


def _quantized(function: Callable) -> bool:
    """Whether Qwix quantizes the contraction `function` at the module calling it: a rule of its matching an
    op the contraction reaches where it intercepts (`qwix_rule`). Qwix owns the products it quantizes; a
    contraction no rule matches stays float, and Dew's sums govern it, so a quantized model's kept-in-float
    parts compute as the unquantized model's."""
    return any(qwix_rule(op) is not None for op in _REACHED.get(function, ("dot_general",)))


def _contraction(product: Callable, preferred_element_type) -> tuple | None:
    """`product` as a key of one of JAX's contractions (`CONTRACTIONS`, each as JAX defines it), bound through
    plain `functools.partial`s around it (a subclass may call it otherwise) to arguments with no array among
    them, with the dtype it is asked for: the contraction, the arguments' tree and their leaves; None for any
    other product, and for one Qwix quantizes (`_quantized`), whose product is its own."""
    function, arguments, keywords = product, (), {}
    while isinstance(function, functools.partial) and type(function) is functools.partial:
        arguments, keywords = function.args + arguments, {**function.keywords, **keywords}
        function = function.func
    if not any(function is contraction for contraction in CONTRACTIONS) or _quantized(function):
        return None
    leaves, tree = jax.tree.flatten((arguments, keywords, preferred_element_type))
    if not all(isinstance(leaf, Hashable) and not isinstance(leaf, jax.Array | np.ndarray)
               for leaf in leaves):
        return None
    return function, tree, tuple(leaves)


@functools.lru_cache(maxsize=1024)
def _traced_once(key: tuple) -> Callable:
    """Cache a contraction's wide and narrow sums and their derivatives by operand types."""
    function, tree, leaves = key
    arguments, keywords, preferred_element_type = jax.tree.unflatten(tree, leaves)
    product = functools.partial(function, *arguments, **keywords)
    return nested(functools.partial(_summed_wide, product, preferred_element_type))


def _summed_wide(product: Callable, preferred_element_type, *operands, counts: int = 0,
                 traced: core.Jaxpr | None = None, narrow: Callable | None = None) -> jax.Array:
    """`accumulated`'s product under Dew's wide CPU arithmetic: its float64 sum where it takes the
    platform's choice (`platform_dependent`), the plain product where its result is wider than float32 or
    its library states its derivative; its last `counts` operands multiply nothing (`float64_sum`).
    `traced`, the product's program where its caller traced it (`ragged`'s), else traced here. `narrow`, the
    plain product where it is not `product` as written (`ragged`'s)."""

    written = functools.partial(product, preferred_element_type=preferred_element_type)
    narrow = functools.partial(narrow or product, preferred_element_type=preferred_element_type)
    traced = jax.make_jaxpr(written)(*operands) if traced is None else traced
    dtype = next(aval for aval in traced.out_avals if isinstance(aval, ShapedArray)).dtype
    if jnp.promote_types(dtype, jnp.float32) != jnp.float32 or _own_backward(traced.jaxpr):
        # A wider result converts the operands to it, so the products are not float32's; a product
        # with a backward of its own is its library's.
        return narrow(*operands)

    def summed(*operands):
        return float64_sum(product, *operands, dtype=dtype, counts=counts)

    def pulled(saved, operands, cotangent, live):
        """The cotangents of the operands at `live`, each the float64 sum of its products rounded
        once: JAX transposes a product after its trace, outside the scope that widened it, so the
        pullback is formed in that scope here, for the operands a reverse pass differentiates alone."""
        with jax.enable_x64(new_val=True):
            wide = _widened(operands, counts)
            wide_cotangent = widened_exactly(cotangent, jnp.float64)

            def transposed(index):
                # The product is linear in each operand alone, so its transpose there forms the
                # cotangent's products and nothing of the forward.
                def alone(operand):
                    return product(*wide[:index], operand, *wide[index + 1:],
                                   precision=jax.lax.Precision.HIGHEST, preferred_element_type=None)

                (gradient,) = jax.linear_transpose(alone, wide[index])(wide_cotangent)
                return gradient.astype(operands[index].dtype)

            # No barrier here: which operand is a parameter is the caller's to know, and a projection's
            # own reverse mode, over this product, ties its kernel's gradient (`projections.dot_general`).
            return tuple(transposed(index) for index in live)

    # Forward mode differentiates `summed` as it traces, inside its scope; reverse mode runs `pulled`.
    wide = bind(Statement("test_a_cpu_sum_of_products_holds_every_order", meaning=summed),
                Realization(summed, pulled=pulled))

    def scoped(*operands):
        # Named (`WIDE_SUM_SCOPE`), every equation of it and of its derivatives, so a check of each
        # operation's own arithmetic knows this sum by its name, its arithmetic held by its contract above.
        with jax.named_scope(WIDE_SUM_SCOPE):
            return wide(*operands)
    return jax.lax.platform_dependent(*operands, cpu=scoped, default=narrow)


WIDE_SUM_SCOPE = "dew_float64_sum"
"""The name scope a CPU's float64 sum of float32 products (`_summed_wide`) traces under: every equation of it
and of its derivatives carries it in its name stack, which check 2 (tests/certified.py) reads it by."""


L2NORM_EPS = 1e-6
"""The epsilon `l2norm` adds under its square root: FLA's, and Dory's `justnorm`'s."""

ROUNDING_STREAM = 0x726F756E
"""The stream stochastic rounding draws from: what a training step folds its key with
(`dew.objectives.base.training_rngs`), and what a served row's rounding key starts from
(`dew.sampling.text.rounding_keys`), apart from dropout's and sampling's."""


def span_means(values: jax.Array, spans: jax.Array) -> jax.Array:
    """The mean of `values` `[B, L, D]` over each `[..., 2]` (start, end) span of its row.

    `spans` is `[B, ...]`; an empty span, a padding slot's, gives zeros. A token no span of its row
    reads is selected away before the product, so padding's NaN or infinity never reaches a mean (the
    rule of `weighted_total`), and the sum is the product's `accumulated` one.
    """
    positions = jnp.arange(values.shape[1])
    inside = (positions >= spans[..., :1]) & (positions < spans[..., 1:])
    counts = jnp.maximum(jnp.sum(inside, axis=-1, keepdims=True), 1)
    flat = inside.reshape(inside.shape[0], -1, inside.shape[-1])
    read = jnp.where(jnp.any(flat, axis=1)[..., None], values, 0)
    summed = accumulated(functools.partial(jnp.einsum, "bnl,bld->bnd"), flat.astype(values.dtype), read)
    summed = summed.reshape(*inside.shape[:-1], values.shape[-1])
    return summed / counts.astype(values.dtype)


def l2norm(x: jax.Array, eps: float = L2NORM_EPS) -> jax.Array:
    """`x` over its L2 length along the last axis, `x * rsqrt(sum(x**2) + eps)` with `eps` added under
    the root, computed in at least fp32 (`at_least_fp32`, a float64 input's in float64) and rounded
    once to `x`'s dtype: the normalization of FLA's `l2norm` (the linear attentions' queries and
    keys, modeling_qwen3_next.py:368-371) and of nGPT's `justnorm` (its residual stream, queries, keys
    and weights), its derivative the unit norm's own (`l2_normed`, row 12771)."""
    return l2_normed(x, x.dtype, eps)


def l2_normed(x: jax.Array, dtype, eps: float = L2NORM_EPS) -> jax.Array:
    """`x`'s rows over their L2 lengths, `wide * rsqrt(sum(wide^2) + eps)` of their copy in at least fp32,
    rounded once to `dtype`: `l2norm`, its derivative the engine's (`tangent_cases.unit_rows`, through the
    unit norm's law, `tools.algebra.unit_norm`), every order reading the row's unit and inverse length, never
    `rsqrt`'s own derivative (nGPT's join and hidden norm, row 11940). `eps` is a static of the value alone,
    each a trace of its own: the law's form reads the unit row, its inverse length and the direction, never
    the eps, so one derivation holds at every eps."""
    return _unit_rows(float(eps), x)[0].astype(dtype)


def _unit_rows_value(eps: float, x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`x`'s rows in at least fp32 over their lengths along its last axis, and their inverse lengths
    `rsqrt(sum(wide^2) + eps)` (its reduced axis kept): `tangent_meanings.unit_rows`' value."""
    wide = widened(x)
    inverse = jax.lax.rsqrt(jnp.sum(jnp.square(wide), axis=-1, keepdims=True) + eps)
    return wide * inverse, inverse


_unit_rows = contracted("test_ngpts_join_and_normed_hidden_hold_every_order")(
    tangents.derived(_unit_rows_value, "unit_rows", layout="rows", axes=lambda eps: -1, nondiff_argnums=(0,)))
"""`_unit_rows_value` with the unit norm's derived tangent (`l2_normed`), its eps a static."""


def float32_dot_general(lhs, rhs, dimension_numbers, precision: jax.lax.PrecisionLike = None,
                        preferred_element_type: DTypeLike | None = None, **kwargs) -> jax.Array:
    """`jax.lax.dot_general` at `precision`, accumulated as Dew accumulates a CPU's float32 products
    (`accumulated`): the product a flax layer forms (`nn.Dense(dot_general=...)`). Unstated, JAX's
    configured precision decides (`jax_default_matmul_precision`), as it does a flax layer's. At the
    `BF16_BF16_F32` algorithm it is `bf16_dot_general`'s product."""
    if _bf16_algorithm(precision):
        return _held(bf16_dot_general(lhs, rhs, dimension_numbers), preferred_element_type, lhs, rhs)
    from .sharding import contracted_alike

    if kwargs.get("out_sharding") is None:
        # A contraction Explicit axes split on both operands lands its sum where JAX asks to be told.
        lhs, rhs, placed = contracted_alike(lhs, rhs, dimension_numbers)
        kwargs = kwargs if placed is None else {**kwargs, "out_sharding": placed}
    return accumulated(functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers,
                                         precision=precision, **kwargs),
                       lhs, rhs, preferred_element_type=preferred_element_type, parameter=1)


def float32_einsum(subscripts: str, *operands, precision: jax.lax.PrecisionLike = None,
                   preferred_element_type: DTypeLike | None = None, **kwargs) -> jax.Array:
    """`jnp.einsum` at `precision`, JAX's configured one where unstated, as `float32_dot_general` is a
    layer's, accumulated alike, and `bf16_einsum`'s product at the `BF16_BF16_F32` algorithm."""
    if _bf16_algorithm(precision):
        return _held(bf16_einsum(subscripts, *operands, **kwargs), preferred_element_type, *operands)
    return accumulated(functools.partial(jnp.einsum, subscripts, precision=precision, **kwargs), *operands,
                       preferred_element_type=preferred_element_type)


def computed_einsum(subscripts: str, *operands, dtype: DTypeLike) -> jax.Array:
    """`jnp.einsum` of `operands` cast to `dtype`, the compute dtype the run computes the layer in, summed in
    at least fp32 at the precision the run's policy gives such operands (`operand_precision`: a bf16 run's
    Tensor Core product at the `BF16_BF16_F32` algorithm, `Numerics.matmul`'s configured level otherwise,
    `ACCURATE`'s exact float32): the product a model layer's small contractions take (a cross-pass merge's
    controller and its depth read, `dew.nn.cross_pass`; `DepthAttention`'s; a decision readout's), in the
    run's numerics and no level of their own (row 12918)."""
    compute = jnp.dtype(dtype)
    return float32_einsum(subscripts, *(operand.astype(compute) for operand in operands),
                          precision=operand_precision(compute), preferred_element_type=at_least_fp32(compute))


def computed_dot(x: jax.Array, kernel: jax.Array, *, dtype: DTypeLike) -> jax.Array:
    """`x`'s last axis contracted with `kernel`'s first, as `computed_einsum` contracts: a layer's projection
    in the run's numerics (a cross-pass merge's controller, `dew.nn.cross_pass`), a dot product as a dense
    layer's is, so a quantization rule over its products' ops reads it as one (row 12918)."""
    compute = jnp.dtype(dtype)
    contracted = (((x.ndim - 1,), (0,)), ((), ()))
    return float32_dot_general(x.astype(compute), kernel.astype(compute), contracted,
                               precision=operand_precision(compute),
                               preferred_element_type=at_least_fp32(compute))


def _bf16_algorithm(precision: jax.lax.PrecisionLike) -> bool:
    """Whether `precision` names XLA's `BF16_BF16_F32` dot algorithm, which Dew's products run as
    `bf16_dot_general`."""
    return precision_names(precision) == {jax.lax.DotAlgorithmPreset.BF16_BF16_F32.name}


def _held(product: jax.Array, preferred_element_type: DTypeLike | None, *operands) -> jax.Array:
    """A product the dot family formed in fp32 as the dtype it would have returned: the preferred
    one, else its operands' (`products_dtype`)."""
    held = products_dtype(*operands) if preferred_element_type is None else preferred_element_type
    return product.astype(held)


def float32_matmul(lhs, rhs, precision: jax.lax.PrecisionLike = None,
                   preferred_element_type: DTypeLike | None = None) -> jax.Array:
    """`lhs @ rhs` at `precision`, JAX's configured one where unstated, accumulated as
    `float32_dot_general` is, summed and returned in `preferred_element_type` where given."""
    return accumulated(functools.partial(jnp.matmul, precision=precision), lhs, rhs,
                       preferred_element_type=preferred_element_type)


EXACT_FLOAT32 = jax.lax.Precision.HIGHEST
"""The precision a genuinely exact boundary names, IEEE float32 whatever JAX's configured precision
(`exact_float32`'s where its call states none): each user names its reason where it reads it (row 12921)."""


def exact_float32[P](precision: P) -> P | jax.lax.Precision | str | None:
    """The precision a float32 product whose rounding decides what follows takes (a vocabulary head's, a
    router's, a codebook's distances, a rotation of a cache's keys), each stating its reason where it calls
    this: the one the call states; else, under the fast forms at the configured default precision
    (`rounds_products`), `Precision.HIGH`: TF32 on a GPU at the default's speed (never a SIMT float32 GEMM,
    as IEEE float32 is on an sm100's 12.5%-occupied CUDA cores), three bf16 passes on a TPU, whose
    default's one rounds a router's logits past the references' choice; else IEEE float32 under the
    accurate forms at the default precision, as the references' torch float32 matmul multiplies, and the
    configured precision where it is above the default (`ACCURATE`'s 'highest'), named, never None, so a
    caller reading which product a head took (`chunked.head_products`) reads it. A product that is a
    reference or an oracle whatever the run (the attention template's reference, the algebra's generation)
    names `EXACT_FLOAT32` itself."""
    if precision is not None:
        return precision
    if rounds_products():
        return jax.lax.Precision.HIGH
    return EXACT_FLOAT32 if asks_default_precision(None, configured=True) else _facts.matmul_precision()


def configurable_precision(precision: jax.lax.PrecisionLike) -> bool:
    """Whether `jax.default_matmul_precision` can name `precision`: one precision or dot algorithm
    preset, unset or default included; not a pair of precisions or a dot algorithm."""
    return len(precision_names(precision)) <= 1 and not isinstance(precision, jax.lax.DotAlgorithm)


def _configured_name(precision: jax.lax.PrecisionLike) -> str | None:
    """The name `jax.default_matmul_precision` takes `precision` by, the default's 'default' among them;
    None for an unset one. A precision no config names (`configurable_precision`) is refused."""
    if not configurable_precision(precision):
        raise ValueError(f"precision={precision} has no jax_default_matmul_precision name")
    names = precision_names(precision)
    if not names:
        return None
    (name,) = names
    # A level's lower-case name (DotAlgorithmPreset has a DEFAULT of its own, which no config names).
    return name.lower() if name in jax.lax.Precision.__members__ else name


def configured_precision(precision: jax.lax.PrecisionLike, *, exact: bool = False):
    """A context in which a product that takes no precision of its own (jax.nn's xla attention)
    multiplies at `precision`, through `jax.default_matmul_precision`; an unset precision changes nothing,
    and a default one nothing unless `exact`, where it overrides an outer higher one (splash's arms, each
    at exactly its own). A precision no config names (`configurable_precision`) is refused."""
    name = _configured_name(precision)
    kept = name is None or (name == 'default' and not exact)
    return contextlib.nullcontext() if kept else _facts.at_matmul_precision(name)


def operand_precision(dtype: Dtype | None, precision: jax.lax.PrecisionLike = None) -> jax.lax.PrecisionLike:
    """The precision a product of `dtype` operands takes: the one stated, JAX's configured one where
    none is, and for bf16 operands at no more than the default precision ('tensorfloat32' among it,
    `asks_default_precision`) the algorithm that keeps a bf16 dot bf16 in both directions. A caller
    that asked for more ('highest') keeps what it asked for, and so does a run whose configured level
    asks for more where the call states none (a run's `Numerics.matmul`, `generation.run_precision`),
    and a GPU older than sm80, which rejects the
    algorithm at run time (`dew.nn.kernels.generation.BF16_GPU`). A configured dot algorithm preset is
    no level a run picks but how dots that state none sum (check 1's arms state F32_F32_F32), which the
    algorithm's fp32 sums already are, so it keeps the algorithm."""
    asked = effective_precision(precision)
    presets = set(jax.lax.DotAlgorithmPreset.__members__)
    if not precision_names(precision) and precision_names(asked) & presets:
        asked = None
    if dtype is None or jnp.dtype(dtype) != jnp.bfloat16 or not asks_default_precision(asked, dtype=dtype):
        return precision
    # Imported here: dew.nn.kernels imports this module.
    from .kernels.generation import bf16_dot_runs
    if not bf16_dot_runs():
        return precision
    return own_preset(dtype)


def fp32_result_dot_general(precision: PrecisionLike = None):
    """Use the layer's promoted operand dtype, widening the accumulation and result to at least FP32."""
    requested = precision

    def dot_general(lhs, rhs, dimension_numbers, precision=None,
                    preferred_element_type=None):
        del precision, preferred_element_type  # this head's policy, not the layer's
        return float32_dot_general(lhs, rhs, dimension_numbers,
                                   precision=operand_precision(lhs.dtype, requested),
                                   preferred_element_type=at_least_fp32(lhs.dtype))

    return dot_general


def scaled(x: jax.Array, factor: float) -> jax.Array:
    """`x * factor` with the factor kept in fp32 and only the product rounded
    to `x`'s dtype, which is what torch's `bf16_tensor * python_float` does
    (fp32 opmath) and what Gemma's `embed_scale` here does. Rounding 0.22 to
    bf16 first would shrink every product by a systematic 0.12%."""
    if factor == 1.0:
        return x
    return (widened(x) * factor).astype(x.dtype)


def rounded_to(x: jax.Array, dtype: Dtype) -> jax.Array:
    """`x` rounded to `dtype`'s precision and held in `x`'s own dtype: where a
    torch computation stores a tensor of `dtype`. Under jit XLA's GPU default
    `xla_allow_excess_precision` deletes a narrowing cast a widening one
    follows; `reduce_precision` keeps the rounding but flushes float16
    subnormals, so float16 rounds by the cast behind an optimization barrier
    (`rounded_operand`). The derivative rounds where the value does, as a torch
    tensor of `dtype`'s gradient does."""
    if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
        return jax.lax.optimization_barrier(x.astype(dtype)).astype(x.dtype)
    bits = jnp.finfo(dtype)
    return jax.lax.reduce_precision(x, exponent_bits=bits.nexp, mantissa_bits=bits.nmant)


def _protected(transform: Callable) -> Callable:
    """`transform` as one span the algebra keeps as it is (`dew.nn.derivative_kinds.Protected`), as
    reassociation would cancel the residual an error-free transform keeps (`bound_span`: its arrays the span's
    operands, its constants bound in, so a constant still splits where it is known, `two_product`)."""
    return bound_span(Protected(), transform)


MARKED_BACKENDS = ("cpu", "cuda")
"""The platforms whose compiler rounds an operation the fork's no-contract attribute marks on its own, so a
marked transform's operands need no barrier there (`uncontracted`, chosen as the program lowers for its
platform): XLA:CPU's fusion compiler fences the mark (the fork's xla no_contract_mark patch); XLA:GPU's
native fusion emitters on CUDA contract no float add, subtract or multiply, marked or not, NVPTX fusing only
an operation flagged to contract, which no emitter but the CPU's sets (row 10135: a marked and a plain
`a * b + c` bitwise the separately rounded one on an A100 and a GH200 at post115;
`test_no_contract.a_marked_multiply_add_rounds_each_step` fails should a later XLA contract one). ROCm's and
a TPU's take the barrier."""

TRACED_MARKED = ("cpu",)
"""The platforms a call's code is chosen for (`dew.nn.kernels.generation.backend`) whose traces are marked
(`rounding_alone`): a CPU's, which may lower for a platform of `MARKED_BACKENDS` or another (`uncontracted`'s
platform choice). A GPU's trace keeps the barrier: a raw `pallas_call`'s body traced on a GPU outside Dew's
launches would meet the platform choice, which Pallas's Triton and Mosaic GPU lowerings refuse, and no public
JAX predicate states a Pallas trace yet (row 10138)."""

def _as_they_are(values: tuple) -> tuple:
    """`values` unbarriered: a platform choice's branch where its compiler fences the mark
    (`uncontracted`)."""
    return values


_UNBARRIERED = dict.fromkeys(MARKED_BACKENDS, _as_they_are)
"""`uncontracted`'s branches by the platform a program lowers for, each that fences the mark's."""

_MARKING = _cache.elided_at_default(contextvars.ContextVar("dew.nn.precision.marking", default=False))
"""Whether the arithmetic traced now is marked to round alone (`rounding_alone`), so the operands it reads
need no barrier (`uncontracted`); lifted within a block (`rounding_as_compiled`: a model a solver's step
calls), as one no block marks."""


def no_contract(platform: str) -> str | None:
    """The frontend attribute under which `platform`'s compiler (one of `MARKED_BACKENDS`) rounds a float add,
    subtract or multiply on its own, never contracted into a fused multiply-add (`jax.extend.backend
    .no_contract_attribute`, the fork's from post112, per platform from 0.12.2.post18); None for a platform
    whose compiler may contract a marked operation, or where the suite asks the barrier path
    (`dew._cache.BARRIERED`)."""
    from jax.extend.backend import no_contract_attribute

    return None if _cache.BARRIERED.value else no_contract_attribute(platform)


@contextlib.contextmanager
def rounding_alone():
    """Keep adds, subtracts and multiplies separate for error-free transforms. On a target supporting
    `no_contract`, mark the operations once instead of fencing each operand. Elsewhere, including
    inside a Pallas kernel, use barriers. Raw Pallas calls outside Dew's launches have no public
    JAX trace predicate and must avoid tracing the platform choice."""
    from dew.nn.kernels.generation import backend
    from dew.nn.kernels.launches import interpreting

    platform = backend()
    name = no_contract(platform) if platform in TRACED_MARKED and interpreting() is None else None
    if name is None:
        yield
        return
    from jax.experimental.xla_metadata import set_xla_metadata

    with scoped(_MARKING, value=True), set_xla_metadata(**{name: True}):
        yield


@contextlib.contextmanager
def rounding_as_compiled():
    """Inside a `rounding_alone` block, a block traced as outside any (`uncontracted`), unmarked: code the
    marked arithmetic calls that is not its own (a model a solver's step calls). Outside a marked block,
    nothing changes."""
    from dew.nn.kernels.generation import backend

    if not _MARKING.get() or (name := no_contract(backend())) is None:
        yield
        return
    from jax.experimental.xla_metadata import set_xla_metadata

    # A None value lifts the mark for the block.
    with scoped(_MARKING, value=False), set_xla_metadata(**{name: None}):
        yield


@_protected
def two_sum(left, right):
    """`left + right` rounded, and exactly what the rounding dropped (Knuth's TwoSum). Each operand is read as
    one value: a compiler that fused the multiply making an operand into the sum (an FMA, XLA's CPU and GPU
    contract one) would add its exact product where the steps after read its rounded one, counting that
    rounding twice; its additions are marked to round alone where the jaxlib marks (`rounding_alone`), its
    operands held behind a barrier elsewhere (`uncontracted`)."""
    with rounding_alone():
        return _two_sum(*uncontracted(left, right))


class _Summed(Protocol):
    """A value whose `+` and `-` with one of its own kind give its kind (an array, a native kernel's word,
    `templates.native.Word`): what an error-free transform's arithmetic reads (`renormalized_sum`)."""

    def __add__(self, other: Self, /) -> Self: ...

    def __sub__(self, other: Self, /) -> Self: ...


def _two_sum[V: _Summed](left: V, right: V) -> tuple[V, V]:
    """`two_sum`'s arithmetic over operands no multiply makes in the same fusion: a compensated pair's
    halves, made by additions alone, and values read as one value each (`uncontracted`)."""
    total = left + right
    part = total - left
    return total, (left - (total - part)) + (right - part)


def uncontracted(*values):
    """`values` each read as the one value it is, never fused into the arithmetic that reads it: an error-free
    transform reads each operand more than once and holds only where every read sees the same rounded value,
    which a compiler's contraction of a multiply into an add (an FMA, XLA's CPU and GPU, Triton's) breaks by
    reading the exact product at one place and the rounded one at another (a two_product's product added in a
    compensated sum, its residual then counted twice). An optimization barrier, which no fusion crosses, on
    the value where it is made, so every reader sees the one rounded value (`two_sum`'s operands,
    `two_product`'s product); a caller whose plain float32 arithmetic leaned on the contractions a barrier
    splits around it takes its sum compensated (`summed_once`, row 7979). Inside a transform whose own
    arithmetic is marked to round alone (`rounding_alone`), the values as they are where the platform the
    program lowers for fences the mark (`MARKED_BACKENDS`, `jax.lax.platform_dependent`): no step reading
    them contracts, and no barrier splits the fusions around them (row 8378); the barrier on any other.

    In a kernel's body (`launches.interpreting` not None), whose platform is its launch's, the barrier, as
    the body's lowering takes it: Mosaic GPU's and Triton's by their own rules, an interpreted body's as
    XLA's programs do. A compiled Pallas TPU kernel's body reads its operands as they are: Mosaic fences no
    value (JAX 0.12.2.post18 refuses a barrier on one, where post111 to post17 forwarded it unfenced), and
    whether Mosaic keeps a kernel's multiply and add apart is the TPU tier's to measure (row 7954)."""
    from dew.nn.kernels.generation import backend
    from dew.nn.kernels.launches import interpreting

    body = interpreting()
    if body is False and backend() == "tpu":
        return values
    if body is not None or not _MARKING.get():
        return jax.lax.optimization_barrier(values)
    from dew._cache import unrecorded

    # Its branches dispatch no kernel and route none: one trace under every receipt around it (row 10524).
    with unrecorded():
        return jax.lax.platform_dependent(values, default=jax.lax.optimization_barrier, **_UNBARRIERED)


def _odd(dtype) -> bool:
    """Whether a float's significand holds an odd count of bits (`split_bits`' rounded cut)."""
    return (jnp.finfo(dtype).nmant + 1) % 2 == 1


@_protected
def two_product(left, right, *, bit_split: bool = False, subtract: bool = False,
                rounding: Callable[[jax.Array], jax.Array] | None = None) -> tuple[jax.Array, jax.Array]:
    """Dekker's rounded product and its residual, with a Veltkamp significand split.

    Guidance keeps the multiply split. `bit_split` truncates the significands
    instead (`split_bits`: a float's low half of its bits masked, fp32's 12,
    float64's 27, a 16-bit float's), with no splitter to overflow: the multiply
    split's `2^(p/2) + 1` overflows past 2^115 in fp32 and 2^996 in float64;
    near underflow the splits differ.
    `subtract` keeps division's subtractive residual order and its signed zeros.
    Norm interpretation passes `optimization_barrier` as `rounding` to keep each
    product and residual step separate; the other callers allow fusion.
    With each arithmetic step rounded, the residual is exact where intermediates
    neither overflow nor underflow.
    """
    with rounding_alone():
        return _two_product(left, right, bit_split=bit_split, subtract=subtract, rounding=rounding)


def _two_product(left, right, *, bit_split: bool, subtract: bool,
                 rounding: Callable[[jax.Array], jax.Array] | None) -> tuple[jax.Array, jax.Array]:
    """`two_product`'s arithmetic, its steps' roundings each their own (`rounding_alone`, `uncontracted`)."""
    def rounded(value: jax.Array) -> jax.Array:
        return value if rounding is None else rounding(value)

    def masked(bits, dtype, unsigned, mask: int, low: int):
        if _odd(dtype):
            # Half the cut's last bit added to the magnitude: the cut rounds to nearest.
            bits = bits + unsigned(1 << (low - 1))
        return bits & unsigned(mask)

    def split(value) -> tuple[jax.Array, jax.Array]:
        if bit_split and isinstance(value, np.generic | np.ndarray):
            # A known factor still splits on the host, at the product's already promoted dtype.
            constant = np.asarray(value)
            unsigned, mask, low = split_bits(constant.dtype)
            kept = masked(constant.view(unsigned), constant.dtype, unsigned, mask, low)
            high = kept.view(constant.dtype)
            return jnp.asarray(high), jnp.asarray(constant - high)
        operand: jax.Array
        (operand,) = uncontracted(value)
        if bit_split:
            unsigned, mask, low = split_bits(operand.dtype)
            bits = jax.lax.bitcast_convert_type(operand, unsigned)
            high = jax.lax.bitcast_convert_type(
                masked(bits, operand.dtype, unsigned, mask, low), operand.dtype)
        else:
            splitter = (1 << 27) + 1 if operand.dtype == jnp.float64 else (1 << 12) + 1
            scaled = operand * splitter
            high = scaled - (scaled - operand)
        return high, rounded(operand - high)

    dtype = jnp.result_type(left, right)

    def promoted(value):
        stored = getattr(value, "dtype", None)
        if stored == dtype:
            return value
        if isinstance(value, np.generic | np.ndarray):
            return np.asarray(value, dtype)
        return value if stored is None and jax.typeof(value).dtype == dtype else jnp.asarray(value, dtype)

    # Split in the same format that rounds the product. Splitting a narrower operand at its top
    # binade can overflow even when the product (and its split in the wider format) fits.
    left, right = promoted(left), promoted(right)
    scale = None
    if bit_split and _odd(dtype):
        # A rounded cut of the top binade's last values carries past the largest float, and two cuts
        # rounded up carry a product in the top binade past it ((2 - 2^-52) 2^511 squared, the head inf):
        # such an operand, and the larger of such a product's, is halved first, its product and residual
        # doubled back after (each exact, a power of two).
        top = 2.0 ** (jnp.finfo(dtype).maxexp - 1)
        large = jnp.abs(left * right) >= top
        larger = jnp.abs(left) >= jnp.abs(right)
        halves = [(jnp.abs(left) >= top) | (large & larger), (jnp.abs(right) >= top) | (large & ~larger)]
        left, right = (jnp.where(half, operand * 0.5, operand)
                       for operand, half in zip((left, right), halves, strict=True))
        scale = jnp.where(halves[0], 2.0, 1.0) * jnp.where(halves[1], 2.0, 1.0)
    lh, ll = split(left)
    rh, rl = split(right)
    # The product read as one value (`uncontracted`) by the residual's steps and by its caller alike: a
    # compiler that took its multiply into the step reading it (`product - head`, a caller's `n - product`)
    # would read the exact product there and the rounded one elsewhere, the residual then the product's
    # rounding where a caller adds it to the rounded product.
    (product,) = uncontracted(rounded(jnp.asarray(left * right)))
    head = rounded(lh * rh)
    lost = rounded(product - head if subtract else head - product)
    cross = ((ll, rh), (lh, rl)) if subtract else ((lh, rl), (ll, rh))
    for first, second in cross:
        term = rounded(first * second)
        lost = rounded(lost - term if subtract else lost + term)
    tail = rounded(ll * rl)
    residual = rounded(tail - lost if subtract else lost + tail)
    return (product, residual) if scale is None else (product * scale, residual * scale)


def vanishing(dtype, base2: bool = False) -> float:
    """The exponent at and below which a decay (`exp`, or `exp2` with `base2`) is zero in `dtype`, whatever
    exponents join it (each at most zero): below the base's logarithm of its least subnormal (`exp(-105)` and
    `exp2(-151)` are zero in fp32). A prefix summing one with the others loses them (two of -2**127 are
    -inf; one of -2**70 loses a later -1 to its rounding), so a chunk's decays restart past it
    (`dew.algebra.scan`'s decays)."""
    least = math.log(float(jnp.finfo(dtype).smallest_subnormal))
    return math.floor(least / (math.log(2.0) if base2 else 1.0)) - 1


def twice_scaled(product: jax.Array, first: jax.Array, second: jax.Array) -> jax.Array:
    """Multiply by both scales in an order that keeps the intermediate in range."""
    left, right = twice_scaled_operands(product, first, second)
    return left * right


def twice_scaled_operands(product: jax.Array, first: jax.Array,
                          second: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Prepare the factors for the final multiply. Prefer the original order, but avoid
    underflow as well as overflow. A subnormal intermediate can lose bits that the other
    scale would restore. Pick operands before multiplying so the unused order contributes
    no infinite intermediate to the pullback. Comparisons also lower in Mosaic epilogues."""
    tiny = jnp.finfo(product.dtype).tiny

    def normal(value):
        magnitude = jnp.abs(value)
        return (magnitude < np.inf) & (magnitude >= tiny)

    # The selection predicates follow the product. Give both cases the same placement even
    # when the tensor scales are replicated and only the matrix columns are split.
    if (placed := explicit_spec(product)) is not None:
        first, second = (jax.sharding.reshard(jnp.broadcast_to(scale, product.shape), placed)
                         for scale in (first, second))
    keep = normal(product * first) | (product == 0)
    once = product * jnp.where(keep, first, second)
    scales = first * second
    # Two unsuccessful orders can still have a normal product of the scales. A zero
    # scale also belongs here when the reversed order would multiply infinity by zero.
    join = ~normal(once) & (product != 0) & (normal(scales) | (first == 0))
    return jnp.where(join, product, once), jnp.where(join, scales, jnp.where(keep, second, first))


@_protected
def compensated_add(left, right):
    """Add two double-float values, `(hi, lo)` pairs whose sum is the value:
    `hi` is the sum rounded and `lo` what the rounding dropped (the his'
    TwoSum, the los added to its remainder, then the pair's own TwoSum), so a
    running sum keeps fp32's precision squared and its `hi` is the running
    value rounded once, where a pair left unrenormalised keeps the plain
    running sum in `hi`, every addition's rounding in it.
    XLA reassociates no float arithmetic unless fast math is on; with it,
    `lo` cancels to zero and the sum is the plain one."""
    (left_hi, left_lo), (right_hi, right_lo) = left, right
    with rounding_alone():
        return renormalized_add((*uncontracted(left_hi), left_lo), (*uncontracted(right_hi), right_lo))


@_protected
def renormalized_add(left, right):
    """`compensated_add`'s arithmetic over pairs whose his no multiply makes in the same fusion (each read as
    one value, `uncontracted`, or a compensated reduction's or scan's accumulator, made by additions alone):
    `renormalized_sum`, as one span the algebra keeps (`_protected`). The combine of a compensated
    reduction (`summed_pairs`) and a compensated scan (`dew.algebra.scan.compensated`)."""
    return renormalized_sum(left, right)


def renormalized_sum[V: _Summed](left: tuple[V, V], right: tuple[V, V]) -> tuple[V, V]:
    """Two `(hi, lo)` pairs' renormalized sum, over any values `+` and `-` add and subtract (arrays, or a
    Mosaic GPU kernel's words, `templates.native.Word`, `templates.scan.compensated_columns`'): the his'
    TwoSum, then the pair's own over the dropped part and the los in that order, whose operands are
    additions' (`_two_sum`, no barrier of its own: one in a reduction's computation splits the fusions around
    the program, row 7953). A lo is read once, so a multiply contracted into its addition reads it once too.
    Its caller supplies his each rounded alone, no multiply contracted into them (a native kernel's words, or
    pairs made by additions alone); a JAX program whose his a multiply may make takes them as one span the
    algebra pass keeps, through `renormalized_add`, or read as one value each, `compensated_add`."""
    (left_hi, left_lo), (right_hi, right_lo) = left, right
    total, dropped = _two_sum(left_hi, right_hi)
    return _two_sum(total, dropped + left_lo + right_lo)


@_protected
def compensated_difference(later, earlier):
    """`later - earlier` of two double-float values, rounded once: the halves'
    differences summed, so the difference of two near values (a range of a
    running sum) keeps its own precision, where the his' difference alone
    carries their whole magnitude's rounding: a one-token range of a decay's
    running sum near -78 off by 4e-6. Broadcasts as the halves do."""
    return (later[0] - earlier[0]) + (later[1] - earlier[1])


def fp32_sum(values: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """The sum of `values` over `axes` taken in at least float32 and rounded to their dtype: the backend's
    reduction, as PyTorch's and JAX's sums are (a loss's totals, a softmax's denominator, a bias's
    gradient); a CPU's in float64, rounded once, in a process running Dew's wide CPU arithmetic
    (`widened_reduction`, the tests'), as its products' sums are. Integers sum as `jnp.sum`."""
    if not jnp.issubdtype(values.dtype, jnp.floating):
        return jnp.sum(values, axes)
    wide = widened(values)
    (total,) = widened_reduction(lambda held: (jnp.sum(held, axes),), wide)
    return total.astype(values.dtype)


def compensated_sum(values: jax.Array, axes: tuple[int, ...], *,
                    residual: jax.Array | None = None) -> jax.Array:
    """One compensated reduction rounded once (`summed_total`), with an optional low word of the same shape
    and type: the algebra's compensated forms' sum (`tools.algebra.printed`), never a default path's, which
    sums plainly (`fp32_sum`). The tangent sums both words. Narrow floats add in float32; integers use
    `jnp.sum`."""
    if not jnp.issubdtype(values.dtype, jnp.floating):
        value = jnp.sum(values, axes)
        return value if residual is None else value + jnp.sum(residual, axes)
    if residual is None:
        return _compensated_alone(tuple(axes), values)
    # The residual in the high word's working dtype, as the sum reads it.
    return _compensated_pair(tuple(axes), values, residual.astype(at_least_fp32(values.dtype)))


def _compensated(axes: tuple[int, ...], values: jax.Array, residual: jax.Array) -> jax.Array:
    """The pair's rounded sum, protected (`dew.nn.derivatives.declared_tangent`) so the algebra cannot
    cancel its residual."""
    wide = widened(values)
    return summed_total((wide, residual.astype(wide.dtype)), axes).astype(values.dtype)


def _compensated_one(axes: tuple[int, ...], values: jax.Array) -> jax.Array:
    """`_compensated` of one word, its residual zero."""
    wide = widened(values)
    return summed_total((wide, jnp.zeros_like(wide)), axes).astype(values.dtype)


def summed_pairs(pair: tuple[jax.Array, jax.Array], axes: Sequence[int]) -> tuple[jax.Array, jax.Array]:
    """Double-float `(hi, lo)` pairs summed over `axes` in one XLA reduction, `(hi, lo)`: each `hi` read as
    one value where it is made (`uncontracted`), or the reduction's additions marked to round alone
    (`rounding_alone`), and the pairs combined by `compensated_add`'s arithmetic with no barrier of its own
    (`renormalized_add`: one in a reduction's computation splits the fusions around the program, row 7953).
    The compensated pair reduction alone: a guidance projection's dot products' (row 8498); a compensated
    sum's (`compensated_sum`) and a kernel's programs' parts' (`norm_swiglu`) carry their plain sum beside it
    in the same reduction (`summed_total`). An axis of one element is no sum and
    is taken out before the reduction: XLA:GPU's simplifier (post117) rewrote a pair reduction over such an
    axis into one bitcast of a single array's shape and refused its own program (a RET_CHECK of
    `ShapeUtil::Compatible`, row 10674)."""
    return _summed(pair, axes, plain=False)


def summed_total(pair: tuple[jax.Array, jax.Array], axes: Sequence[int]) -> jax.Array:
    """Double-float `(hi, lo)` pairs summed over `axes` and read as every compensated sum is
    (`compensated_total`): the pairs (`summed_pairs`) and the plain sum of their `hi`, the total's inf or
    NaN where it reaches one, carried in one XLA reduction, the input read once. A plain sum beside the
    pairs' reduction read it again: XLA fused it into its consumer, a second pass over Nemotron-H 30B's
    SSD scores' gradient (`f32[4096, 4096]`), a measurable share of an A100's training step."""
    return compensated_total(*_summed(pair, axes, plain=True))


def _summed(pair: tuple[jax.Array, jax.Array], axes: Sequence[int], *, plain: bool) -> tuple:
    """`summed_pairs`' `(hi, lo)`, and where `plain` the plain sum of the pairs' `hi` beside them in the
    same reduction, `((hi, lo), plain)`: the pairs combined by `renormalized_add`, the plain sums
    added."""
    hi, lo = pair
    if hi.shape != lo.shape or hi.dtype != lo.dtype:
        raise ValueError(f"a pair's limbs share one shape and dtype, not {hi.dtype}{list(hi.shape)} and "
                         f"{lo.dtype}{list(lo.shape)}")
    # An axis out of range or named twice refused as numpy refuses it (an AxisError, a ValueError).
    axes = normalize_axis_tuple(tuple(axes), hi.ndim)
    ones = tuple(axis for axis in axes if hi.shape[axis] == 1)
    if ones:
        hi, lo = jnp.squeeze(hi, ones), jnp.squeeze(lo, ones)
    kept = tuple(axis - sum(one < axis for one in ones) for axis in axes if axis not in ones)
    with rounding_alone():
        (hi,) = uncontracted(hi)
        limbs = (hi, lo, hi) if plain else (hi, lo)
        combine = _paired_and_plain if plain else renormalized_add
        if kept:
            summed = jax.lax.reduce(limbs, (jnp.zeros((), hi.dtype),) * len(limbs), combine, kept)
        else:
            # Each accumulator combined once with the zero, as a reduction over its one element is.
            summed = combine(tuple(jnp.zeros_like(limb) for limb in limbs), limbs)
    return ((summed[0], summed[1]), summed[2]) if plain else (summed[0], summed[1])


def _paired_and_plain(left, right):
    """`summed_total`'s combine: two `(hi, lo, plain)` accumulators' pairs by `renormalized_add`, their plain
    sums added."""
    return (*renormalized_add(left[:2], right[:2]), left[2] + right[2])


COMPENSATED_COMBINES: dict[Callable, tuple[str, ...]] = {
    compensated_add: ("pair", "pair"), renormalized_add: ("pair", "pair"),
    _paired_and_plain: ("pair", "pair", "plain")}
"""Each combine Dew's compensated sums hand `jax.lax.reduce`, as a reduction equation holds it (its
`computation`), with its results' parts: a double-float pair's halves (`compensated_add`, and
`renormalized_add`, `summed_pairs`'), and a one-pass sum's pair and the plain sum carried beside it
(`_paired_and_plain`, `summed_total`'s): the one list the gate's rounding bound and its check 2 read them by
(row 11880)."""


def compensates_loops() -> bool:
    """Whether a running sum of float32 products carried across a loop keeps what each addition
    drops (`compensated_add`), so the loop's sum rounds once as one product's does: where a CPU sums
    each product in float64 (`accumulated`), in a process running Dew's wide CPU arithmetic
    (`WIDE_CPU_ARITHMETIC`). A carry's shape is fixed when its loop traces, so this
    reads the platform a call's code is chosen for (`dew.nn.kernels.generation.backend`), as a CPU's
    attention routing does; an accelerator's running sum is the plain one, as its products' sums are
    float32's."""
    from dew.nn.kernels.generation import backend

    return (wide_cpu_arithmetic() and backend() == "cpu"
            and _facts.matmul_precision() != FP32_SUMS and not _intercepted())


def running_sum(shape: tuple[int, ...], dtype: DTypeLike) -> jax.Array:
    """An empty running sum of `shape` (`added_to`, `running_total`): `[3, *shape]`, a double-float
    pair and the plain sum beside it, where loops compensate (`compensates_loops`), else `[1, *shape]`,
    the plain sum alone. Its leading axis is the form's, so a loop slices and updates the sum's own
    axes one past theirs."""
    return paired_sum(shape, dtype) if compensates_loops() else jnp.zeros((1, *shape), dtype)


def paired_sum(shape: tuple[int, ...], dtype: DTypeLike) -> jax.Array:
    """An empty running sum of `shape` that is a double-float pair on every backend, the plain sum
    beside it (`added_to`, `running_total`): for partials of a product Dew splits where its reference
    takes the product whole, so the sum's error is the partials' own, whether XLA takes the addition
    into a GEMM's epilogue or cuBLAS splits a product's sum by its shape (row 1725)."""
    return jnp.zeros((3, *shape), dtype)


type Running = jax.Array | tuple[jax.Array, ...]
"""A running sum (`running_sum`), stacked along its leading axis or held as that axis's parts."""


@overload
def added_to(running: jax.Array, term: jax.Array) -> jax.Array: ...


@overload
def added_to(running: tuple[jax.Array, ...], term: jax.Array) -> tuple[jax.Array, ...]: ...


def added_to(running: Running, term: jax.Array) -> Running:
    """`running` (`running_sum`) with `term` added: through `compensated_add` where it is a pair. A running
    sum held as its leading axis's parts (a tuple) stays one, as a kernel whose layouts hold no unit axis
    carries it."""
    held = running if isinstance(running, tuple) else tuple(running)
    term = term.astype(held[0].dtype)
    if len(held) == 1:
        added = (held[0] + term,)
    else:
        added = (*compensated_add((held[0], held[1]), (term, jnp.zeros_like(term))), held[2] + term)
    return added if isinstance(running, tuple) else jnp.stack(added)


def running_total(running: Running) -> jax.Array:
    """A running sum's value (`running_sum`, or its leading axis's parts): a pair's rounded once
    (`compensated_total`), else the sum."""
    held = running if isinstance(running, tuple) else tuple(running)
    if len(held) == 1:
        return held[0]
    return compensated_total((held[0], held[1]), held[2])


def compensated_total(pair: tuple[jax.Array, jax.Array], plain: jax.Array) -> jax.Array:
    """A compensated sum's value, its `(hi, lo)` pair rounded once, or the `plain` sum of the same
    values where that reaches an infinity: +-inf or NaN as `jnp.sum`'s is, where every residual past
    the infinity is inf - inf. `compensated_add` itself stays arithmetic alone, so a tangent's scan
    through it stays linear; a running sum that can overflow keeps its plain sum beside the pair
    and reads its value here."""
    return jnp.where(jnp.isfinite(plain), pair[0] + pair[1], plain)


_compensated_alone = contracted("test_the_precision_seams_hold_every_order")(
    tangents.derived(_compensated_one, "compensated_sum", layout="rows", axes=lambda axes: axes,
                     nondiff_argnums=(0,)))
"""A compensated sum of one word, its derivative the engine's (`tools.algebra.tangent_cases`'
`compensated_sum`): the plain sum's."""

_compensated_pair = contracted("test_the_precision_seams_hold_every_order")(
    tangents.derived(_compensated, "compensated_pair_sum", layout="rows", axes=lambda axes: axes,
                     nondiff_argnums=(0,)))
"""A compensated sum of a pair of words, its derivative the engine's (`compensated_pair_sum`): the plain sum
of both."""


def summed_once(values: Sequence[jax.Array], products: Sequence[tuple[jax.Array, jax.Array]] = ()
                ) -> jax.Array:
    """The sum of `values` and of `products` (each a `(left, right)` pair, broadcasting as `*` does), every
    product's rounding (`two_product`) and every addition's (`two_sum`) carried apart in one plain sum and
    added back once at the end (Ogita, Rump and Oishi's Dot2), its value read as a compensated sum's is
    (`compensated_total`): the sum as one rounding of its twice-precise value leaves it, whatever a compiler
    fuses or keeps apart, so no contraction of a multiply into an add (an FMA) it takes or leaves rounds it
    more (row 7953: a barrier in a step's arithmetic split its fusion and lost the contractions its plain
    float32 sum leaned on, row 7979), and a sum reaching an infinity is the plain sum's, as `jnp.sum`'s is
    (row 8453). Its residuals are carried apart, not renormalized into the running pair as `compensated_add`
    renormalizes it: added back as they come, `M + 2^102 + 2^102 - M` (`M` float32's largest) rounded the
    running value past `M` to an infinity, and a residual a later one cancels was rounded away first. Its
    tangent is the plain sum's."""
    return _summed_once(tuple(values), tuple(products))


def ordered_two_sum(left: jax.Array, right: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`left + right` rounded and exactly what it dropped, the larger operand first (Dekker's FastTwoSum):
    where the sum is finite, `total - big` never passes the range, where TwoSum's `total - left` may
    (-3 2^103 + FLT_MAX: the residual kept, not dropped as NaN or zero)."""
    with rounding_alone():
        left, right = uncontracted(left, right)
        if jnp.iscomplexobj(left) or jnp.iscomplexobj(right):
            # A complex sum's parts each ordered on its own: the modulus orders neither.
            real, real_dropped = ordered_two_sum(jnp.real(left), jnp.real(right))
            imaginary, imaginary_dropped = ordered_two_sum(jnp.imag(left), jnp.imag(right))
            return jax.lax.complex(real, imaginary), jax.lax.complex(real_dropped, imaginary_dropped)
        larger = jnp.abs(left) >= jnp.abs(right)
        big, small = jnp.where(larger, left, right), jnp.where(larger, right, left)
        total = left + right
        return total, small - (total - big)


def _summed_once_value(values, products):
    total, carried = values[0], jnp.zeros_like(values[0])
    for left, right in products:
        product, lost = two_product(left, right, bit_split=True)
        total, dropped = ordered_two_sum(total, product)
        # A product's rounding carried, none where its split passed the float's range: the plain sum's then.
        carried = carried + (jnp.where(jnp.isfinite(lost), lost, jnp.zeros_like(lost)) + dropped)
    for value in values[1:]:
        total, dropped = ordered_two_sum(total, value)
        carried = carried + dropped
    # Each sum's rounded half the plain running sum, which reads an infinity as `jnp.sum` does.
    return compensated_total((total, carried), total)


def _summed_once_meaning(values, products):
    """The sum `_summed_once_value` rounds once, as written: each value, then each product, added in turn."""
    terms = [*values, *(left * right for left, right in products)]
    return sum(terms[1:], terms[0])


_summed_once = bind(Statement("test_the_precision_seams_hold_every_order", meaning=_summed_once_meaning),
                    Realization(_summed_once_value, intercepted=False))
"""The sum of `values` and `products` rounded once (`_summed_once_value`), its derivatives JAX's of the sum
as written (`_summed_once_meaning`)."""


def _rounded(x: jax.Array, dtype: Dtype) -> jax.Array:
    """The value `x` takes in `dtype`, held in `x`'s own dtype (`rounded_operand`'s value).

    The rounding is the cast itself, subnormals included. The barrier keeps
    `xla_allow_excess_precision` from deleting the round trip under jit, and
    stays where `dtype` is `x`'s own so XLA cannot carry an operand wider into
    the fusion that reads it. Formats are compared, not widths: float16 and
    bfloat16 each lose bits in the other.
    """
    if jnp.dtype(dtype) == jnp.dtype(x.dtype):
        return jax.lax.optimization_barrier(x)
    return jax.lax.optimization_barrier(x.astype(dtype)).astype(x.dtype)


def _rounded_tangent(dtype, primals, tangents, value):
    return tangents[0]


rounded_operand = contracted("test_the_precision_seams_hold_every_order")(
    surrogate(_rounded, _rounded_tangent, nondiff_argnums=(1,)))
"""The value `x` takes in `dtype`, held in `x`'s own dtype (`_rounded`), with a straight-through
derivative (`dew.nn.derivatives.surrogate`): its tangent is `x`'s, never rounded a second time."""


def rounds_to_bf16(dtype: Dtype | None, precision: PrecisionLike = None) -> bool:
    """Whether an fp32-result product under this compute dtype and precision
    multiplies bf16 operands (`operand_precision`)."""
    return operand_precision(dtype, precision) is jax.lax.DotAlgorithmPreset.BF16_BF16_F32


def bf16_logits(logits: jax.Array) -> jax.Array:
    """fp32 `logits` rounded to bf16 and held in fp32, as `rounded_to` rounds
    them, written as bf16 under CUDA.

    There the cast joins the product's epilogue and each reader widens in its
    own fusion, behind a barrier `xla_allow_excess_precision` cannot see
    through. `reduce_precision` instead stayed a kernel of its own after the
    Triton head, writing and reading the fp32 logits in full when a serving
    step's draw read them three times: 0.16 ms of a step at 128 rows of
    Qwen3-0.6B on an RTX 4080, the same bits (docs/performance.md)."""
    return jax.lax.platform_dependent(
        logits, **on_cuda(lambda x: jax.lax.optimization_barrier(x.astype(jnp.bfloat16)).astype(x.dtype)),
        default=lambda x: rounded_to(x, jnp.bfloat16))


def head_dot_general(dtype: Dtype | None, precision: PrecisionLike = None):
    """Flax adapter for `head_product`. Use the model's compute dtype to decide bf16 rounding
    before the layer promotes operands. Otherwise use the layer's dtype at the requested precision,
    IEEE float32 by default, so the sampler and loss read the same logits."""
    resolved = operand_precision(dtype, precision)
    rounds = rounds_to_bf16(dtype, precision)

    def dot_general(lhs, rhs, dimension_numbers, precision=None,
                    preferred_element_type=None):
        del precision, preferred_element_type  # this head's policy, not the layer's
        if rounds:
            # The bf16 product, exact in fp32 (`bf16_product`).
            return bf16_logits(bf16_dot_general(lhs, rhs, dimension_numbers))
        return accumulated(functools.partial(
            jax.lax.dot_general, dimension_numbers=dimension_numbers,
            precision=exact_float32(resolved)),
            lhs, rhs, preferred_element_type=at_least_fp32(lhs.dtype))

    return dot_general


def scaled_logits(logits: jax.Array, scale: jax.Array | None, bias: jax.Array | None) -> jax.Array:
    """A vocabulary head's per-column terms after its product's rounding, in fp32 or wider: each
    column times its `scale` (nGPT's per-token logit gain), then plus its `bias`."""
    if scale is not None:
        logits = logits * jnp.asarray(scale, logits.dtype)
    return logits if bias is None else logits + jnp.asarray(bias, logits.dtype)


def capped_logits(logits: jax.Array, softcap, temperature: float = 1.0) -> jax.Array:
    """Softcapped logits over a sampling temperature, which an engine applies
    to what the model's head returns."""
    if softcap is not None:
        cap = jnp.asarray(softcap, logits.dtype)
        logits = cap * jnp.tanh(logits / cap)
    return logits / temperature


def head_product(subscripts: str, hidden: jax.Array, head: jax.Array,
                 precision: PrecisionLike = None, *, compute: DTypeLike | None = None) -> jax.Array:
    """Compute vocabulary logits with at least fp32 accumulation. With bf16 states at the default
    precision or 'tensorfloat32' (`rounds_to_bf16`) both operands, logits and the logit cotangent round
    to bf16. Otherwise multiply fp32 or wider
    states by the head as stored. Set `compute` if states arrived in a different dtype, and
    `matmul_precision='highest'` for fp32 logits across layouts or a mesh change."""
    if rounds_to_bf16(hidden.dtype if compute is None else compute, precision):
        return bf16_product(subscripts, hidden, head)
    wide = at_least_fp32(hidden.dtype)
    # The logits feed the loss's logsumexp and the sampler (`exact_float32`, as `head_dot_general`'s).
    return float32_einsum(subscripts, hidden.astype(wide), head, precision=exact_float32(precision),
                          preferred_element_type=wide)


def bf16_product(subscripts: str, hidden: jax.Array, head: jax.Array) -> jax.Array:
    """`jnp.einsum(subscripts, hidden, head)` multiplied as bf16 and its result rounded to bf16, held
    in fp32: the one product a bf16 head computes (`head_product`) and a tiled head computes over
    each tile, so the two round each logit alike."""
    return bf16_logits(bf16_einsum(subscripts, hidden, head))


def bf16_held_product(lhs: jax.Array, rhs: jax.Array, dimension_numbers, *, whole: bool) -> jax.Array:
    """`bf16_product`'s values over `jax.lax.dot_general(lhs, rhs, dimension_numbers)`, held as bf16: a
    product its readers widen where they read it, so its fp32 sums are never held beside their rounding (a
    whole vocabulary head's logits, `dew.objectives.lm.chunked`). Where `whole`, no device splitting its
    contraction, a GPU's product writes them as bf16 from its fp32 sums, behind a barrier as `bf16_logits`
    holds its rounding (XLA's excess precision would otherwise widen a bf16 result its readers widen); a
    split contraction, and any other platform, rounds `bf16_dot_general`'s fp32 product once, as the
    partitioner sums the shards' partials in the product's own type. One rounding either way."""
    def rounded(lhs, rhs):
        return bf16_logits(bf16_dot_general(lhs, rhs, dimension_numbers)).astype(jnp.bfloat16)

    if not whole:
        return rounded(lhs, rhs)

    def written(lhs, rhs):
        return jax.lax.optimization_barrier(jax.lax.dot_general(
            lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16), dimension_numbers,
            precision=jax.lax.Precision.DEFAULT, preferred_element_type=jnp.bfloat16))

    return jax.lax.platform_dependent(lhs, rhs, **on_cuda(written), default=rounded)


def bf16_dot_general(lhs: jax.Array, rhs: jax.Array, dimension_numbers) -> jax.Array:
    """Multiply bf16 values and accumulate in fp32. Both transposes round the cotangent to bf16 once
    and return gradients in the original operand dtype. On CPUs use an fp32 dot over the already
    rounded inputs. Use explicit casts on accelerators too. An algorithm hint alone can miss ties
    for vector operands and small GEMMs, including one-token decode and the last vocabulary tile."""

    (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
    numbers = ((tuple(lhs_contracting), tuple(rhs_contracting)), (tuple(lhs_batch), tuple(rhs_batch)))

    def typed(lhs, rhs, numbers):
        from .sharding import contracted_alike

        # A contraction Explicit axes split on both operands, forward and in either transpose, lands its sum
        # where JAX asks to be told (`contracted_alike`, row 12225).
        lhs, rhs, placed = contracted_alike(lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16), numbers)

        def native(lhs, rhs):
            return jax.lax.dot_general(lhs, rhs, numbers, precision=jax.lax.Precision.DEFAULT,
                                       preferred_element_type=jnp.float32, out_sharding=placed)

        def widened(lhs, rhs):
            # XLA:CPU has no bf16 x bf16 = fp32 dot at every layout ("Unsupported element type for
            # DotThunk"); bf16 values multiply exactly in fp32, so the fp32 dot is the same arithmetic.
            return jax.lax.dot_general(lhs.astype(jnp.float32), rhs.astype(jnp.float32), numbers,
                                       precision=jax.lax.Precision.HIGHEST,
                                       preferred_element_type=jnp.float32, out_sharding=placed)

        return jax.lax.platform_dependent(lhs, rhs, cpu=widened, default=native)

    def pulled(saved, operands, cotangent, live):
        """The cotangents of the operands at `live`, those a reverse pass differentiates (a frozen
        operand's never formed): the product's transpose to each over the cotangent rounded to bf16. No
        barrier: which operand is a parameter is its caller's to know, a projection's own reverse mode over
        it tying its kernel's gradient (`projections.dot_general`). A vocabulary head's (`head_product`,
        `head_dot_general`) takes none: XLA forms its table's gradient beside the states' with nothing put
        off, where a launch's portable reverse mode (`bind`'s launch arm) would recompute the rounded logits
        through their rounding's barrier."""
        del saved
        rounded = cotangent.astype(jnp.bfloat16)

        def transposed(side: int) -> jax.Array:
            if not holds_sum(operands[side]):
                return _transposed(rounded, operands, numbers, side, typed).astype(operands[side].dtype)
            # An operand holding a sum still to take has a cotangent of its own type (unreduced over the
            # sum's axes), which JAX's own transpose of the product forms.
            def along(operand):
                lhs, rhs = (operand, operands[1]) if side == 0 else (operands[0], operand)
                return typed(lhs, rhs, numbers)

            return jax.vjp(along, operands[side])[1](rounded.astype(cotangent.dtype))[0]

        # Each operand's cotangent placed as the operand is (a transpose formed against the other operand's
        # own placement lands on it, row 12225's bilateral split).
        # An operand holding a sum still to take keeps the cotangent JAX's rules place (`holds_sum`).
        return tuple(part if holds_sum(operands[side]) or (placed := explicit_spec(operands[side])) is None
                     else jax.sharding.reshard(part, placed)
                     for side, part in ((side, transposed(side)) for side in live))

    def forward(lhs, rhs):
        return typed(lhs, rhs, numbers)

    return bind(Statement("test_a_bf16_dot_holds_every_order", meaning=forward),
                Realization(forward, pulled=pulled))(lhs, rhs)


def _transposed(cotangent, operands, numbers, side: int, product) -> jax.Array:
    """The transpose of a dot to its operand at `side` (0 the left, 1 the right) over the dot's
    `cotangent`: `product` of the cotangent and the other operand, contracting the other's free axes
    and batching the batch axes, its axes then put in the operand's order. The dot's result holds
    its batch axes, then the left operand's free axes, then the right's, each in axis order."""
    (contracting, batch) = numbers
    mine_contracting, other_contracting = contracting[side], contracting[1 - side]
    mine_batch, other_batch = batch[side], batch[1 - side]
    mine, other = operands[side], operands[1 - side]
    mine_free = [axis for axis in range(mine.ndim) if axis not in (*mine_contracting, *mine_batch)]
    other_free = [axis for axis in range(other.ndim) if axis not in (*other_contracting, *other_batch)]
    first_free = len(mine_batch) + (len(mine_free) if side == 0 else 0)
    other_axes = tuple(range(first_free, first_free + len(other_free)))
    formed = product(cotangent, other, ((other_axes, tuple(other_free)),
                                        (tuple(range(len(mine_batch))), tuple(other_batch))))
    # `formed` holds the batch axes, the cotangent's other free axes (this operand's own) and the other
    # operand's contracting axes in axis order, each the axis of this operand it contracted with.
    order = [*mine_batch, *mine_free,
             *(mine_contracting[other_contracting.index(axis)] for axis in sorted(other_contracting))]
    return jnp.transpose(formed, tuple(int(axis) for axis in np.argsort(order)))


def bf16_einsum(subscripts: str, *operands, **kwargs) -> jax.Array:
    """`jnp.einsum(subscripts, *operands)` in fp32, its every product `bf16_dot_general`'s: einsum plans
    the contraction (its path, broadcasts, and each operand's own sums, diagonals and transposes, which
    form no product and run in fp32) and hands each pairwise product to `bf16_dot_general` as its
    `_dot_general`. `kwargs` are einsum's own (`optimize`, `out_sharding`)."""
    return jnp.einsum(subscripts, *operands, preferred_element_type=jnp.float32, _dot_general=_bf16_product,
                      **kwargs)


def _bf16_product(lhs: jax.Array, rhs: jax.Array, dimension_numbers, precision=None,
                  preferred_element_type: DTypeLike | None = None,
                  out_sharding: jax.sharding.Sharding | None = None) -> jax.Array:
    """One of `jnp.einsum`'s pairwise products (its `_dot_general`) as `bf16_dot_general` forms it, in the
    fp32 `bf16_einsum` asks of every product, placed where einsum asks."""
    product = bf16_dot_general(lhs, rhs, dimension_numbers)
    return product if out_sharding is None else jax.sharding.reshard(product, out_sharding)


def at_precision[Output](precision: jax.lax.PrecisionLike, parameters: tuple[int, ...] = ()
                         ) -> Callable[[Callable[..., Output]], Callable[..., Output]]:
    """`fn` traced, forward and backward, at `precision`, the default included: a product that takes no
    precision of its own (a Pallas dot, jax.nn's xla attention) reads it from the configuration at trace
    time (`jax.default_matmul_precision`), and a custom derivative's backward is traced after the forward
    returns, so it is held under the same setting by hand. An unset precision is the configured one, which
    forward and backward read alike: `fn` itself. A precision no config names (`configurable_precision`)
    is refused.

    A fused attention route under a call's stated precision (`attention._attention_kernel`), and Mosaic's
    TPU kernels at the default: they refuse a 16-bit matmul at HIGHEST ("Bad lhs type"); 16-bit dots are
    exact at any precision, and an fp32 dot takes one bf16 pass on a TPU, so splash's P·V rounds P to
    bf16 as every default-precision run does (`attention_tpu`). The arguments at `parameters` are the
    call's parameters (an attention's bias and sinks), whose gradients its backward forms with the others'
    cotangents (`derivatives.with_gradients_formed_at`)."""
    name = _configured_name(precision)

    def held(fn: Callable[..., Output]) -> Callable[..., Output]:
        if name is None:
            return fn

        def forward(*args):
            with _facts.at_matmul_precision(name):
                return jax.vjp(fn, *args)

        def backward(pullback, cotangent):
            with _facts.at_matmul_precision(name):
                return with_gradients_formed_at(tuple(pullback(cotangent)), parameters)

        def run(*args):
            with _facts.at_matmul_precision(name):
                return fn(*args)

        # A protected span: the precision it holds is the kernels' own, which no rewrite may change; its
        # reverse mode a law of its own, the call's pullback run under that precision.
        return bind(Statement("test_a_default_precision_call_holds_every_order_it_takes",
                              law=Reverse(forward, backward)), Realization(run, kind=Protected()))
    return held


def sqrt_or_zero(square):
    """`sqrt(square)`, and zero with a zero gradient where `square` is zero:
    sqrt's infinite derivative there would turn a masked row's zero upstream
    gradient into NaN for every parameter it touches."""
    positive = square > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)
