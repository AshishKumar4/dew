"""Thin JAX primitive/dtype pricing bridge over Rust `rime-facts` (`dew._rime.facts`).

Replaces both `dew.nn.kernels.templates.operation_work` and `dew.nn.kernels.templates.product_modes`
with one shared Rust-backed rule owner for equation work, special-function/conversion/division
tables, and XLA dot product modes.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import ad_util, core as jax_core, pjit
from jax._src.pallas import primitives as pallas
from jax._src.pallas.mosaic import primitives as tpu
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.state import primitives as state
from jax.experimental.mosaic.gpu import fragmented_array as fragments

import _rime
from dew._rime.facts import (
    IEEE_DIVISION,
    MOSAIC_DIVISION,
    SOFTWARE_DIVISION,
    TPU_PASSES,
    Work,
    multiplied,
    repeated,
)
from dew.nn import programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import targets
from dew.nn.precision_values import asks_default_precision, effective_precision, half, precision_names


def _floating_bits(dtype) -> int | None:
    dtype = jnp.dtype(dtype)
    return jnp.finfo(dtype).bits if jnp.issubdtype(dtype, jnp.floating) else None


def eight(dtype) -> bool:
    """Whether `dtype` is an 8-bit floating-point format (FP8 operand)."""
    return _floating_bits(dtype) == 8


TPU_ALGORITHMS = {
    preset: precision_name
    for preset in (
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
        jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6,
    )
    if (precision_name := _rime.facts_tpu_algorithm_precision(preset.name)) is not None
}

TPU_UNTAKEN = frozenset({
    jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
    jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
})


def product_mode(
    precision: jax.lax.PrecisionLike,
    lhs_dtype,
    rhs_dtype,
    target: targets.GpuTarget,
) -> tuple[str, int]:
    """Returns `(work_field, passes)` for a `dot_general` on `target` using Rust mode rules."""
    arithmetic = programs.dot_arithmetic(precision, lhs_dtype, rhs_dtype)
    if arithmetic is not None and targets.tpu(target):
        named = programs.canonical_precision(precision)
        taken = TPU_ALGORITHMS.get(named) if isinstance(named, jax.lax.DotAlgorithmPreset) else None
        if taken is not None:
            return _rime.facts_mode_work_field("16bit"), TPU_PASSES[taken]
        return _rime.facts_mode_work_field("unrun"), 1
    if arithmetic is not None:
        bits = set(arithmetic.operand_bits)
        mode = "tf32" if arithmetic.tf32 else "16bit" if bits == {16} else "8bit" if bits == {8} else "fp32"
        return _rime.facts_mode_work_field(mode), arithmetic.operations
    dtypes = {jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)}
    if all(half(dtype) for dtype in dtypes):
        return _rime.facts_mode_work_field("16bit"), 1
    if all(eight(dtype) for dtype in dtypes):
        return _rime.facts_mode_work_field("8bit"), 1
    if dtypes == {jnp.dtype(jnp.float32)} and targets.tpu(target):
        named = precision_names(effective_precision(precision)) or {"DEFAULT"}
        return _rime.facts_mode_work_field("16bit"), max(TPU_PASSES[name] for name in named)
    tf32 = precision_names(effective_precision(precision)) == {"HIGH"}
    if dtypes == {jnp.dtype(jnp.float32)} and (tf32 or asks_default_precision(precision, configured=True)):
        return _rime.facts_mode_work_field("tf32"), 1
    return _rime.facts_mode_work_field("fp32"), 1


OPERATIONS = frozenset({
    lax.abs_p, lax.add_p, lax.and_p, lax.ceil_p, lax.clamp_p, lax.div_p, lax.eq_p, lax.floor_p, lax.ge_p,
    lax.gt_p, lax.le_p, lax.lt_p, lax.max_p, lax.min_p, lax.mul_p, lax.ne_p, lax.neg_p, lax.not_p, lax.or_p,
    lax.rem_p, lax.select_n_p, lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p,
    lax.sign_p, lax.sub_p, lax.xor_p, lax.integer_pow_p, lax.square_p, lax.round_p,
    lax.one_minus_square_p, ad_util.add_jaxvals_p, lax.clz_p, lax.is_finite_p, lax.erf_p, lax.expm1_p,
    lax.nextafter_p, correctly_rounded_divide_p,
})

REDUCTIONS = frozenset({
    lax.reduce_max_p, lax.reduce_min_p, lax.reduce_sum_p, lax.reduce_prod_p,
    lax.reduce_and_p, lax.reduce_or_p, lax.reduce_xor_p,
})

APPROXIMATED = frozenset({
    lax.exp_p, lax.exp2_p, lax.log_p, lax.log2_p, lax.log1p_p, lax.tanh_p,
    lax.logistic_p, lax.sin_p, lax.cos_p, lax.sqrt_p, lax.rsqrt_p, lax.pow_p,
})

SPECIAL_FUNCTIONS = APPROXIMATED

_FORM_PRIMITIVES = (
    ("exp", lax.exp_p),
    ("exp2", lax.exp2_p),
    ("log", lax.log_p),
    ("log2", lax.log2_p),
    ("log1p", lax.log1p_p),
    ("tanh", lax.tanh_p),
    ("sin", lax.sin_p),
    ("cos", lax.cos_p),
    ("sqrt", lax.sqrt_p),
    ("rsqrt", lax.rsqrt_p),
    ("logistic", lax.logistic_p),
    ("div", lax.div_p),
    ("erf", lax.erf_p),
    ("atan2", lax.atan2_p),
)

POLYNOMIAL_FORMS: Mapping = {
    prim: work
    for name, prim in (("erf", lax.erf_p), ("atan2", lax.atan2_p))
    if (work := _rime.facts_polynomial_form(name)) is not None
}

APPROXIMATE_FORMS: Mapping = {
    prim: work
    for name, prim in _FORM_PRIMITIVES
    if (work := _rime.facts_kernel_form("approximate", name)) is not None
}

ACCURATE_FORMS: Mapping = {
    prim: work
    for name, prim in _FORM_PRIMITIVES
    if (work := _rime.facts_kernel_form("accurate", name)) is not None
}

XLA_FORMS: Mapping = {
    prim: work
    for name, prim in _FORM_PRIMITIVES
    if (work := _rime.facts_xla_form(name)) is not None
}

_CONV_DTYPES = (
    ("float32", np.dtype(jnp.float32)),
    ("bfloat16", np.dtype(jnp.bfloat16)),
    ("float16", np.dtype(jnp.float16)),
    ("float8_e4m3fn", np.dtype(jnp.float8_e4m3fn)),
    ("int32", np.dtype(jnp.int32)),
)

CONVERSION_FORMS: Mapping = {
    (src_dt, dst_dt): work
    for src_name, src_dt in _CONV_DTYPES
    for dst_name, dst_dt in _CONV_DTYPES
    if (work := _rime.facts_conversion_form(src_name, dst_name)) is not None
}

KERNEL_FORMS: Mapping = {"approximate": APPROXIMATE_FORMS, "accurate": ACCURATE_FORMS}

ELEMENTWISE = (
    OPERATIONS | SPECIAL_FUNCTIONS
    | {lax.convert_element_type_p, lax.reduce_precision_p, lax.atan2_p, lax.erfc_p}
)

FREE = frozenset({
    lax.axis_index_p, gpu.barrier_arrive_p, gpu.barrier_wait_p, lax.bitcast_convert_type_p,
    lax.broadcast_in_dim_p, gpu.commit_smem_p, gpu.commit_tmem_p, gpu.griddepcontrol_launch_dependents_p,
    gpu.griddepcontrol_wait_p, lax.iota_p, gpu_core.layout_cast_p,
    lax.optimization_barrier_p, gpu.set_max_registers_p, lax.slice_p, lax.squeeze_p, lax.reshape_p,
    lax.transpose_p, gpu.tcgen05_commit_arrive_p, gpu.wgmma_wait_p, gpu.wait_smem_to_gmem_p,
    gpu.wait_load_tmem_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p, gpu.load_p,
    gpu.store_p, state.swap_p, gpu.async_load_tmem_p, gpu.async_store_tmem_p, state.get_p,
    pallas.program_id_p, tpu.dma_wait_p, gpu.wait_gmem_to_smem_p, pjit.reshard_p, lax.gather_p,
    lax.dynamic_slice_p, lax.dynamic_update_slice_p, lax.concatenate_p, lax.pad_p, lax.rev_p, lax.split_p,
    lax.copy_p, lax.stack_p, lax.tile_p, lax.unstack_p, gpu.commit_group_p, ad_util.stop_gradient_p,
    jax_core.pvary_p, jax_core.reduced_vary_cast_p, pallas.get_global_p, gpu.async_prefetch_p,
})


def elements_of(aval) -> int:
    if isinstance(aval, jax_core.AbstractToken):
        return 1
    return math.prod(aval.shape)


def _fp32(outputs: Sequence, fp32: bool | None = None) -> bool:
    return all(aval.dtype == jnp.float32 for aval in outputs) if fp32 is None else fp32


def _fp32_on_cuda(outputs: Sequence, target: targets.GpuTarget, fp32: bool | None = None) -> bool:
    return target.architecture.multiprocessor is not None and _fp32(outputs, fp32)


def _operated(primitive, inputs: Sequence, outputs: Sequence) -> Work:
    count = sum(elements_of(aval) for aval in outputs) * (2 if primitive is lax.clamp_p else 1)
    dtype = jnp.dtype(inputs[-1].dtype)
    if not (jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_):
        return Work(operations=count)
    if primitive is lax.mul_p:
        return Work(integer_multiply_adds=count)
    return Work(integer_operations=count)


def reduced_precision(x, *, exponent_bits: int, mantissa_bits: int):
    """GPU kernel form of `lax.reduce_precision`, matching XLA's `mhlo::reducePrecision`."""
    fmt = jnp.finfo(x.dtype)
    dropped = fmt.nmant - mantissa_bits
    if dropped <= 0 and exponent_bits >= fmt.nexp:
        return x
    word = np.dtype(f"uint{fmt.bits}").type
    sign = 1 << (fmt.bits - 1)
    infinity = word(((1 << fmt.nexp) - 1) << fmt.nmant)
    original = bits = lax.bitcast_convert_type(x, word)
    if dropped > 0:
        odd = lax.bitwise_and(lax.shift_right_logical(bits, word(dropped)), word(1))
        bias = lax.add(odd, word((1 << (dropped - 1)) - 1))
        bits = lax.bitwise_and(lax.add(bits, bias), ~word((1 << dropped) - 1))
    if exponent_bits < fmt.nexp:
        center = (1 << (fmt.nexp - 1)) - 1
        span = (1 << (exponent_bits - 1)) - 1
        exponent = lax.bitwise_and(bits, infinity)
        zero = lax.bitwise_and(bits, word(sign))
        bits = lax.select(
            lax.gt(exponent, word((center + span) << fmt.nmant)),
            lax.bitwise_or(zero, infinity),
            bits,
        )
        bits = lax.select(lax.le(exponent, word((center - span) << fmt.nmant)), zero, bits)
    nan = lax.gt(lax.bitwise_and(original, word(sign - 1)), infinity)
    return lax.bitcast_convert_type(lax.select(nan, original, bits), x.dtype)


@functools.cache
def _rounding(dtype, exponent_bits: int, mantissa_bits: int) -> Work:
    rounded = functools.partial(reduced_precision, exponent_bits=exponent_bits, mantissa_bits=mantissa_bits)
    body = jax.make_jaxpr(rounded)(jax.ShapeDtypeStruct((), dtype)).jaxpr
    return sum(
        (
            _operated(eqn.primitive, [atom.aval for atom in eqn.invars], [v.aval for v in eqn.outvars])
            for eqn in body.eqns
            if eqn.primitive not in FREE
        ),
        Work(),
    )


_DIVIDED_DTYPES = frozenset(np.dtype(name) for name in ("float32", "bfloat16", "float16"))


def _software_division(
    inputs: Sequence, outputs: Sequence, target: targets.GpuTarget, forms: Mapping | None
) -> Work:
    kind = (
        None
        if forms is None
        else next((name for name, table in KERNEL_FORMS.items() if forms == table), "unstated")
    )
    stated = SOFTWARE_DIVISION.get((target.architecture.multiprocessor is not None, kind))
    dtypes = {np.dtype(aval.dtype) for aval in inputs}
    if stated is None or not dtypes <= _DIVIDED_DTYPES:
        raise ValueError(
            f"no stated software division for forms {kind!r} on {target.generation} over "
            f"{sorted(str(dtype) for dtype in dtypes)}"
        )
    widened = sum(
        (
            operation_work(
                lax.convert_element_type_p,
                [aval],
                [jax.ShapeDtypeStruct(tuple(aval.shape), np.float32)],
                {"new_dtype": np.dtype(np.float32)},
                target,
                forms=forms,
            )
            for aval in inputs
            if np.dtype(aval.dtype) != np.float32
        ),
        Work(),
    )
    return repeated(stated, sum(elements_of(aval) for aval in outputs)) + widened


def operation_work(
    primitive,
    inputs: Sequence,
    outputs: Sequence,
    params: Mapping,
    target: targets.GpuTarget,
    *,
    forms: Mapping | None = None,
    fp32: bool | None = None,
) -> Work:
    """Prices one JAX equation in Rust `Work` on `target`."""
    if primitive is lax.reduce_precision_p:
        return repeated(_rounding(inputs[0].dtype, **params), elements_of(outputs[0]))
    if primitive is correctly_rounded_divide_p:
        if (native := (forms or {}).get(primitive)) is not None:
            return repeated(native, sum(elements_of(aval) for aval in outputs))
        return _software_division(inputs, outputs, target, forms)
    if (
        primitive is lax.div_p
        and _fp32_on_cuda(outputs, target, fp32)
        and ((form := IEEE_DIVISION if forms is None else forms.get(primitive)) is not None)
    ):
        return repeated(form, sum(elements_of(aval) for aval in outputs))
    if primitive is lax.integer_pow_p:
        power = abs(params["y"])
        squared = _operated(lax.mul_p, inputs, outputs)
        squarings = repeated(squared, max(power.bit_length() + power.bit_count() - 2, 0))
        if params["y"] >= 0:
            return squarings
        return squarings + operation_work(
            lax.div_p, [*inputs, *inputs], outputs, {}, target, forms=forms, fp32=fp32
        )
    if (
        primitive in POLYNOMIAL_FORMS
        and (form := (forms or {}).get(primitive)) is not None
        and _fp32(outputs, fp32)
    ):
        return repeated(form, sum(elements_of(aval) for aval in outputs))
    if primitive in OPERATIONS:
        return _operated(primitive, inputs, outputs)
    if primitive in REDUCTIONS:
        return Work(operations=elements_of(inputs[0]))
    if primitive in SPECIAL_FUNCTIONS:
        elements = sum(elements_of(aval) for aval in outputs)
        if forms is None:
            measured = XLA_FORMS.get(primitive) if _fp32_on_cuda(outputs, target, fp32) else None
            return Work(exponentials=elements) if measured is None else repeated(measured, elements)
        form = forms.get(primitive)
        return Work(unpriced_operations=elements) if form is None else repeated(form, elements)
    if primitive is lax.convert_element_type_p:
        elements = sum(elements_of(aval) for aval in outputs)
        source, made = np.dtype(inputs[0].dtype), np.dtype(params.get("new_dtype") or outputs[0].dtype)
        if source == made:
            return Work()
        if forms in KERNEL_FORMS.values():
            form = CONVERSION_FORMS.get((source, made))
            if form is not None:
                return repeated(form, elements)
        return Work(conversions=elements)
    if primitive is lax.dot_general_p:
        (contracted, _), _ = params["dimension_numbers"]
        lhs, rhs = inputs[:2]
        field, passes = product_mode(params.get("precision"), lhs.dtype, rhs.dtype, target)
        flops = 2 * elements_of(outputs[0]) * math.prod(lhs.shape[dimension] for dimension in contracted)
        return multiplied(field, flops * passes)
    if primitive in FREE:
        return Work()
    return Work(unpriced_operations=sum(elements_of(aval) for aval in outputs))


def _redux(primitive, dtype, capability: tuple[int, int] | None) -> bool:
    if np.dtype(dtype).itemsize == 4 and np.issubdtype(dtype, np.integer):
        return primitive in (lax.reduce_sum_p, lax.reduce_max_p, lax.reduce_min_p)
    blackwell = capability is not None and capability[0] == 10
    return blackwell and np.dtype(dtype) == np.float32 and primitive in (lax.reduce_max_p, lax.reduce_min_p)


def laid_reduction(
    layout: fragments.TiledLayout,
    value,
    axes: Sequence[int],
    threads: int,
    primitive,
    capability: tuple[int, int] | None,
) -> Work | None:
    """Prices a tiled FragmentedArray warp-shuffle reduction in Rust `Work`."""
    shape = tuple(value.shape)
    untiled = len(shape) - len(layout.base_tile_shape)
    kept = tuple(size for axis, size in enumerate(shape) if axis not in axes)
    if not kept or any(axis < untiled for axis in axes):
        return None
    reduced = layout.reduce(tuple(axis - untiled for axis in axes))

    def spread_reps(dims) -> int:
        return math.prod(dim.times for dim in dims if isinstance(dim, fragments.Replicated))

    if spread_reps(reduced.warp_dims) > spread_reps(layout.warp_dims):
        return None
    every_lane = all(
        isinstance(target, fragments.Replicated) and not isinstance(source, fragments.Replicated)
        for source, target in zip(layout.lane_dims, reduced.lane_dims, strict=True)
    )
    if every_lane and _redux(primitive, value.dtype, capability):
        return None
    rounds = int(math.log2(spread_reps(reduced.lane_dims) // spread_reps(layout.lane_dims)))
    given = math.prod(layout.registers_shape(shape)) * layout.vector_length
    kept_values = math.prod(reduced.registers_shape(kept)) * reduced.vector_length
    words = math.prod(reduced.registers_shape(kept)) * math.ceil(
        reduced.vector_length * np.dtype(value.dtype).itemsize / 4
    )
    return Work(
        operations=(given - kept_values + rounds * kept_values) * threads,
        shuffles=rounds * words * threads,
    )


__all__ = [
    "ACCURATE_FORMS",
    "APPROXIMATED",
    "APPROXIMATE_FORMS",
    "CONVERSION_FORMS",
    "ELEMENTWISE",
    "FREE",
    "IEEE_DIVISION",
    "KERNEL_FORMS",
    "MOSAIC_DIVISION",
    "OPERATIONS",
    "POLYNOMIAL_FORMS",
    "REDUCTIONS",
    "SOFTWARE_DIVISION",
    "SPECIAL_FUNCTIONS",
    "TPU_ALGORITHMS",
    "TPU_PASSES",
    "TPU_UNTAKEN",
    "XLA_FORMS",
    "eight",
    "elements_of",
    "laid_reduction",
    "operation_work",
    "product_mode",
    "reduced_precision",
]
