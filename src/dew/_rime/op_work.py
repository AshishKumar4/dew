"""Thin JAX primitive/dtype boundary over Rust `rime-facts` (`dew._rime.facts`).

Replaces both `dew.nn.kernels.templates.operation_work` and `dew.nn.kernels.templates.product_modes`
with one exclusive Rust pricing owner (`rime_facts::op_work`) for equation work, special-function/
conversion/division tables, XLA dot product modes, and tiled warp-shuffle reductions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import ad_util, core as jax_core
from jax.experimental.mosaic.gpu import fragmented_array as fragments

import _rime
from dew._rime.facts import (
    IEEE_DIVISION,
    MOSAIC_DIVISION,
    SOFTWARE_DIVISION,
    TPU_PASSES,
    Work,
)
from dew.nn import programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import targets
from dew.nn.precision_values import asks_default_precision, effective_precision, precision_names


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


def _dot_mode_inputs(
    precision: jax.lax.PrecisionLike, lhs_dtype, rhs_dtype
) -> tuple[tuple[bool, int, int, int] | None, str | None, list[str], bool]:
    arithmetic = programs.dot_arithmetic(precision, lhs_dtype, rhs_dtype)
    dot_arith = (
        None
        if arithmetic is None
        else (
            bool(arithmetic.tf32),
            int(arithmetic.operand_bits[0]),
            int(arithmetic.operand_bits[1]),
            int(arithmetic.operations),
        )
    )
    named = programs.canonical_precision(precision)
    tpu_preset = named.name if isinstance(named, jax.lax.DotAlgorithmPreset) else None
    prec_names = sorted(precision_names(effective_precision(precision)))
    asks_default = asks_default_precision(precision, configured=True)
    return dot_arith, tpu_preset, prec_names, asks_default


def product_mode(
    precision: jax.lax.PrecisionLike,
    lhs_dtype,
    rhs_dtype,
    target: targets.GpuTarget,
) -> tuple[str, int]:
    """Returns `(work_field, passes)` for a `dot_general` on `target` via Rust `rime-facts`."""
    dot_arith, tpu_preset, prec_names, asks_default = _dot_mode_inputs(precision, lhs_dtype, rhs_dtype)
    return _rime.facts_product_mode(
        target,
        dot_arith,
        tpu_preset,
        str(jnp.dtype(lhs_dtype)),
        str(jnp.dtype(rhs_dtype)),
        prec_names,
        asks_default,
    )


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

def is_free_primitive(primitive) -> bool:
    """Whether `primitive` is a zero-cost structural/sync/view op, owned exclusively by Rust."""
    return _rime.facts_is_free_primitive(str(primitive.name))


def elements_of(aval) -> int:
    if isinstance(aval, jax_core.AbstractToken):
        return 1
    return math.prod(aval.shape)


def _aval_dtype_name(aval) -> str:
    if isinstance(aval, jax_core.AbstractToken):
        return "token"
    return str(jnp.dtype(aval.dtype))


def reduced_precision(x, *, exponent_bits: int, mantissa_bits: int):
    """GPU kernel lowering of `lax.reduce_precision`, matching XLA's `mhlo::reducePrecision`."""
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


def _classify_forms(forms: Mapping | None, primitive) -> tuple[str | None, Work | None]:
    if forms is None:
        return None, None
    if forms is APPROXIMATE_FORMS or forms == APPROXIMATE_FORMS:
        return "approximate", None
    if forms is ACCURATE_FORMS or forms == ACCURATE_FORMS:
        return "accurate", None
    lookup_prim = lax.div_p if primitive is lax.integer_pow_p else primitive
    override = forms.get(lookup_prim)
    return "custom", override if isinstance(override, Work) else None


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
    """Prices one JAX equation exclusively in Rust `rime-facts` (`facts_operation_work`)."""
    prim_name = str(primitive.name)
    in_dtypes = [_aval_dtype_name(aval) for aval in inputs]
    in_elements = [float(elements_of(aval)) for aval in inputs]
    out_dtypes = [_aval_dtype_name(aval) for aval in outputs]
    out_elements = [float(elements_of(aval)) for aval in outputs]
    forms_kind, custom_override = _classify_forms(forms, primitive)

    reduce_precision_bits: tuple[int, int] | None = None
    int_pow_exponent: int | None = None
    convert_new_dtype: str | None = None
    dot_contracted_elements: float | None = None
    dot_arith: tuple[bool, int, int, int] | None = None
    dot_tpu_preset: str | None = None
    dot_precision_names: list[str] = []
    dot_asks_default = False

    if primitive is lax.reduce_precision_p:
        reduce_precision_bits = (int(params["exponent_bits"]), int(params["mantissa_bits"]))
    elif primitive is lax.integer_pow_p:
        int_pow_exponent = int(params["y"])
    elif primitive is lax.convert_element_type_p:
        new_dtype = params.get("new_dtype")
        if new_dtype is not None:
            convert_new_dtype = str(jnp.dtype(new_dtype))
    elif primitive is lax.dot_general_p:
        (contracted, _), _ = params["dimension_numbers"]
        lhs, rhs = inputs[:2]
        dot_contracted_elements = float(math.prod(lhs.shape[dim] for dim in contracted))
        dot_arith, dot_tpu_preset, dot_precision_names, dot_asks_default = _dot_mode_inputs(
            params.get("precision"), lhs.dtype, rhs.dtype
        )

    return _rime.facts_operation_work(
        prim_name,
        in_dtypes,
        in_elements,
        out_dtypes,
        out_elements,
        target,
        forms_kind=forms_kind,
        custom_form_override=custom_override,
        fp32_override=fp32,
        reduce_precision_bits=reduce_precision_bits,
        int_pow_exponent=int_pow_exponent,
        convert_new_dtype=convert_new_dtype,
        dot_contracted_elements=dot_contracted_elements,
        dot_arith=dot_arith,
        dot_tpu_preset=dot_tpu_preset,
        dot_precision_names=dot_precision_names,
        dot_asks_default=dot_asks_default,
    )


def laid_reduction(
    layout: fragments.TiledLayout,
    value,
    axes: Sequence[int],
    threads: int,
    primitive,
    capability: tuple[int, int] | None,
) -> Work | None:
    """Prices a tiled FragmentedArray warp-shuffle reduction exclusively in Rust `rime-facts`."""
    shape = tuple(value.shape)
    untiled = len(shape) - len(layout.base_tile_shape)
    kept = tuple(size for axis, size in enumerate(shape) if axis not in axes)
    if not kept or any(axis < untiled for axis in axes):
        return None
    reduced = layout.reduce(tuple(axis - untiled for axis in axes))

    def spread_reps(dims) -> int:
        return math.prod(dim.times for dim in dims if isinstance(dim, fragments.Replicated))

    every_lane = all(
        isinstance(target_dim, fragments.Replicated) and not isinstance(source_dim, fragments.Replicated)
        for source_dim, target_dim in zip(layout.lane_dims, reduced.lane_dims, strict=True)
    )
    kept_regs = math.prod(reduced.registers_shape(kept))
    given_elements = math.prod(layout.registers_shape(shape)) * layout.vector_length
    kept_elements = kept_regs * reduced.vector_length
    return _rime.facts_laid_reduction(
        str(primitive.name),
        str(jnp.dtype(value.dtype)),
        capability,
        spread_reps(layout.warp_dims),
        spread_reps(reduced.warp_dims),
        spread_reps(layout.lane_dims),
        spread_reps(reduced.lane_dims),
        every_lane,
        given_elements,
        kept_elements,
        kept_regs,
        reduced.vector_length,
        threads,
    )


__all__ = [
    "ACCURATE_FORMS",
    "APPROXIMATED",
    "APPROXIMATE_FORMS",
    "CONVERSION_FORMS",
    "ELEMENTWISE",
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
    "is_free_primitive",
    "laid_reduction",
    "operation_work",
    "product_mode",
    "reduced_precision",
]
