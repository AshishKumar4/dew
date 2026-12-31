"""BitNet b1.58 ternary weight product (`ternary_weight_product`, row 1464): 2-bit packed ternary weights
(`formats.TernaryWeights`, `{-1, 0, +1}`, 16 codes/uint32) read where they lie by Rime's GEMM (`TERNARY_READ`)
with optional per-token int8 absmax activation quantization and straight-through estimator (STE) gradients
(`fla/modules/fused_bitlinear.py`)."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike

from dew._rime.composites.gemm import packing
from dew.nn import precision as arithmetic
from dew.nn.derivatives import Realization, Statement, bind, contracted, straight_through, surrogate
from dew.nn.kernels import gemm, gemm_words
from dew.nn.kernels._gemm.declared import declared_product
from dew.nn.kernels._gemm.factored import factored
from dew.nn.kernels.formats import TERNARY_GROUP, TernaryWeights, scale_factor, ternary_code_value
from dew.nn.kernels.product import packed_declared
from dew.nn.sharding import launched_whole

TERNARY_WEIGHT_ROW = "ledger 1464"

TERNARY_PACKING = packing(TERNARY_GROUP, TERNARY_GROUP // 16, (2, TERNARY_GROUP // 16, 0))
"""How a ternary matrix's words lie as Rime's GEMM reads them: a group's 2-bit codes in one block of 16 words,
word `w`'s code `c` the depth `16c + w` (`formats.ternary_staged_depth`)."""


@functools.cache
def _ternary_read(*, grouped: bool) -> str:
    """The program Rime's GEMM reads a ternary matrix's words through (`TERNARY_PACKING`): each depth's code
    its lane, its value `{-1, 0, +1}` (`formats.ternary_code_value`), unscaled, exact in bfloat16; a bank's
    no different (it reads no side)."""
    from dew._rime import hooks as rime_hooks

    del grouped
    return rime_hooks.program(ternary_code_value, 1, [], ('rows', 'depth'), jnp.float32, (jnp.bfloat16,),
                              unsigned=(0,)).text


TERNARY_READ = gemm_words.RimeRead(TERNARY_PACKING, _ternary_read)
"""How Rime's GEMM reads a ternary matrix where it lies, its scale its caller's (`factored`)."""

TERNARY_WEIGHT = gemm_words.word_packed_op("the decoded matrix's XLA product", TERNARY_WEIGHT_ROW)


def _quantize_activations_peak(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-token absmax int8 codes of `x` and each row's peak: `(x_q_bf16, peak)`, `peak` 0 on zero rows."""
    x_f32 = x.astype(jnp.float32)
    peak = jnp.max(jnp.abs(x_f32), axis=-1, initial=0.0)
    safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
    # IEEE quotients, as BitNet divides each row by its peak: a code on a rounding boundary is its own.
    normalized = arithmetic.correctly_rounded_divide(x_f32, safe_peak[..., None])
    quantized = jnp.clip(jnp.round(normalized * jnp.float32(127.0)), jnp.float32(-128.0), jnp.float32(127.0))
    return quantized.astype(jnp.bfloat16), peak


def ternary_weight_product(lhs: jax.Array, weights: TernaryWeights, group_sizes: jax.Array | None = None, *,
                           quantize_activations: bool = True, out_dtype=None, precision: PrecisionLike = None,
                           interpret_on_cpu: bool = False) -> jax.Array:
    """BitNet b1.58 `lhs @ weights` for 2-bit packed ternary `weights` (`formats.TernaryWeights`, row 1464):
    optionally quantizes `lhs` per token to int8 (`quantize_activations=True`, STE gradient w.r.t. `lhs`),
    reads the uint32 ternary words where they lie on Rime's GEMM into exact bf16 `{-1, 0, +1}` where it takes
    the call (`TERNARY_WEIGHT`), accumulates exact integer products in fp32, applies `(peak / 127) *
    weights.scale` via `dew.nn.precision.twice_scaled`, and rounds once to `out_dtype`. A `precision`
    declaring another arithmetic than the codes' (a dot algorithm stated, `product.packed_declared`)
    multiplies the operands' values under it (`_declared_product`), which Rime's read, named for it,
    refuses."""
    out_dtype = lhs.dtype if out_dtype is None else out_dtype
    declared = packed_declared(precision, out_dtype)
    # Whole as its launch reads its operands, the rows and the words: the scale multiplies its product
    # after it (`factored`), placed as it is. The words held as given across the product's derivative, grouped
    # in it (`gemm_words.word_packed_rules`): a scan over layers forwards them, where it stacked each step's
    # grouped copy (row 14220).
    dense, words, sizes, bank, rime = gemm_words.word_packed(
        TERNARY_WEIGHT, TERNARY_READ, weights, lhs, group_sizes,
        jax.ShapeDtypeStruct((), jnp.float32), lambda words, sizes: launched_whole(lhs, words, sizes),
        name="ternary_weight_product", interpret_on_cpu=interpret_on_cpu, declared=declared)
    if declared is not None:
        return _declared_product(lhs, weights, None if dense else sizes,
                                 quantize_activations=quantize_activations, out_dtype=out_dtype,
                                 precision=precision)
    if rime:
        # The bank's scale a host constant, one, its product unscaled: its rules close over no array a trace
        # makes (a closure's arrays key its bound spans, `derivatives.bind`).
        one = np.ones((), np.float32)
        value, pulled, portable = gemm_words.word_packed_rules(TERNARY_READ, lambda w: bank(w, one),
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
        return scaled.astype(out_dtype)

    def ste_value(a: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
        x_q, peak = _quantize_activations_peak(a)
        # IEEE quotients by 127, as BitNet divides, where XLA multiplies by the constant's rounded reciprocal.
        prod = arithmetic.correctly_rounded_divide(run(x_q, *operands), jnp.float32(127.0))
        factor = jnp.broadcast_to(factor_of(s), prod.shape)
        return arithmetic.twice_scaled(prod, peak[:, None], factor), prod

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
    return ste_scaled(lhs, scale_f32)[0].astype(out_dtype)


def _declared_product(lhs: jax.Array, weights: TernaryWeights, group_sizes: jax.Array | None, *,
                      quantize_activations: bool, out_dtype, precision: PrecisionLike) -> jax.Array:
    """`ternary_weight_product` under a declared arithmetic: the rows' values (each token's int8 codes times
    its peak over 127 where its activations are quantized, the rounding passed straight through) times the
    matrix's (`TernaryWeights.decoded`: each code times its scale), the ordinary product under the
    declaration, its transpose too, the values decoded inside it and its derivative, which reaches the scale
    (`declared.declared_product`, row 21626)."""
    rows = lhs.astype(jnp.float32)
    if quantize_activations:
        codes, peak = _quantize_activations_peak(lhs)
        rows = straight_through(rows, codes.astype(jnp.float32) * arithmetic.correctly_rounded_divide(
            peak, jnp.float32(127.0))[:, None])
    return declared_product(rows, weights, group_sizes, out_dtype=out_dtype, precision=precision,
                            frozen=False)
