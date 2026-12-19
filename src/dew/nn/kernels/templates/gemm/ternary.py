"""BitNet b1.58 ternary weight product (`ternary_weight_product`, row 1464): 2-bit packed ternary weights
(`formats.TernaryWeights`, `{-1, 0, +1}`, 16 codes/uint32) decoded inline in the Mosaic GEMM mainloop
(`MosaicTernaryPackedGmm`) with optional per-token int8 absmax activation quantization and straight-through
estimator (STE) gradients (`fla/modules/fused_bitlinear.py`)."""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import precision
from dew.nn.derivatives import Realization, Statement, bind, contracted, surrogate
from dew.nn.kernels import gemm, gemm_words, grouped_quantized
from dew.nn.kernels.formats import TernaryWeights, scale_factor
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.kernels.templates.gemm.factored import factored

TERNARY_WEIGHT_ROW = "ledger 1464"


@dataclasses.dataclass(frozen=True)
class MosaicTernaryPackedGmm(grouped_quantized.MosaicWordPackedGmm):
    """`MosaicWordPackedGmm` of 2-bit BitNet b1.58 ternary weights (`formats.TernaryWeights`, rows 1464,
    5387), supporting both staged decode and direct in-register swapped decode at skinny rows."""
    DEFAULT_FMT: ClassVar[str] = "ternary"


TERNARY_WEIGHT = gemm_words.word_packed_op("Mosaic's ternary-decoding stages",
                                            "the decoded matrix's XLA product", TERNARY_WEIGHT_ROW)


def _quantize_activations_peak(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-token absmax int8 codes of `x` and each row's peak: `(x_q_bf16, peak)`, `peak` 0 on zero rows."""
    x_f32 = x.astype(jnp.float32)
    peak = jnp.max(jnp.abs(x_f32), axis=-1, initial=0.0)
    safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
    # IEEE quotients, as BitNet divides each row by its peak: a code on a rounding boundary is its own.
    normalized = precision.correctly_rounded_divide(x_f32, safe_peak[..., None])
    quantized = jnp.clip(jnp.round(normalized * jnp.float32(127.0)), jnp.float32(-128.0), jnp.float32(127.0))
    return quantized.astype(jnp.bfloat16), peak


def ternary_weight_product(lhs: jax.Array, weights: TernaryWeights, group_sizes: jax.Array | None = None, *,
                           quantize_activations: bool = True, out_dtype=None,
                           interpret_on_cpu: bool = False) -> jax.Array:
    """BitNet b1.58 `lhs @ weights` for 2-bit packed ternary `weights` (`formats.TernaryWeights`, row 1464):
    optionally quantizes `lhs` per token to int8 (`quantize_activations=True`, STE gradient w.r.t. `lhs`),
    decodes staged uint32 ternary words inline in the GEMM mainloop on sm80/sm90 into exact bf16
    `{-1, 0, +1}`, accumulates exact integer products in fp32, applies `(peak / 127) * weights.scale` via
    `precision.twice_scaled`, and rounds once to `out_dtype`."""
    # Whole as its launch reads its operands, the rows and the words: the scale multiplies its product
    # after it (`factored`), placed as it is. The words held as given across the product's derivative, grouped
    # in it (`gemm_words.word_packed_rules`): a scan over layers forwards them, where it stacked each step's
    # grouped copy (row 14220).
    launch = MosaicTernaryPackedGmm()
    dense, words, sizes, bank, mosaic = gemm_words.word_packed(
        TERNARY_WEIGHT, launch, weights, lhs, group_sizes,
        jax.ShapeDtypeStruct((), jnp.float32), lambda words, sizes: launched_whole(lhs, words, sizes),
        name="ternary_weight_product", interpret_on_cpu=interpret_on_cpu)
    if mosaic:
        # The scale the launch reads is a host constant, one: its rules close over no array a trace makes
        # (a closure's arrays key its bound spans, `derivatives.bind`).
        one = np.ones((), np.float32)
        value, pulled, portable = gemm_words.word_packed_rules(launch, lambda w: bank(w, one),
                                                               interpret_on_cpu, dense=dense)
        product = bind(Statement("test_a_ternary_weight_product_holds_every_order", meaning=portable),
                       Realization(value, launch=True, pulled=pulled))
        operands = (words, sizes)
    else:
        # The codes decoded in the product, its derivative's too: what it holds is the words (row 14220);
        # the codes alone, no scale, so a derivative rule closes over no differentiated value.
        product = functools.partial(gemm.decoded_product, interpret_on_cpu=interpret_on_cpu)
        operands = (dataclasses.replace(weights, scale=jnp.ones((), jnp.float32)), None if dense else sizes)
    run = functools.partial(gemm._interpreted, product, interpret_on_cpu)

    def factor_of(scale_arr: jax.Array) -> jax.Array:
        return scale_factor(jnp.asarray(scale_arr, jnp.float32), sizes, lhs.shape[0], weights.shape, dense)

    scale_f32 = jnp.asarray(weights.scale, jnp.float32)
    if not quantize_activations:
        scaled = factored(run, operands, factor_of(scale_f32), lhs)
        return scaled.astype(lhs.dtype if out_dtype is None else out_dtype)

    def ste_value(a: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
        x_q, peak = _quantize_activations_peak(a)
        # IEEE quotients by 127, as BitNet divides, where XLA multiplies by the constant's rounded reciprocal.
        prod = precision.correctly_rounded_divide(run(x_q, *operands), jnp.float32(127.0))
        factor = jnp.broadcast_to(factor_of(s), prod.shape)
        return precision.twice_scaled(prod, peak[:, None], factor), prod

    def ste_derivative(primals, tangents, value):
        a, s = primals
        d_a, d_s = tangents
        _, prod = value
        _, peak = _quantize_activations_peak(a)
        once = jax.lax.stop_gradient(prod) * jax.lax.stop_gradient(peak)[:, None]
        dy_a = factored(run, operands, factor_of(s), d_a)
        return dy_a + once * factor_of(d_s), jnp.zeros_like(prod)

    ste_scaled = contracted("test_a_ternary_weight_product_holds_every_order")(
        surrogate(ste_value, ste_derivative))
    return ste_scaled(lhs, scale_f32)[0].astype(lhs.dtype if out_dtype is None else out_dtype)
