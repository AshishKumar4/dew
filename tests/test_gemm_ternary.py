"""`gemm.ternary_weight_product` and `formats.TernaryWeights` (rows 1464, 3428): check-1 accuracy,
BitNet b1.58 activation quantization with its STE, decode, and sm80/sm90 and Mosaic compilation."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from low_precision_support import decoded_weight_dot
from reference_error import assert_as_exact

from dew.nn import precision
from dew.nn.dense import QUANTIZATION, Dense
from dew.nn.kernels import formats, gemm, generation


def test_ternary_weight_product_holds_check_1_on_both_routes():
    """`gemm.ternary_weight_product` holds check 1 on both the default XLA and the interpreted Mosaic route
    at a per-column scale (row 1464)."""
    def draw(seed):
        rng = np.random.default_rng(1464 + seed)
        x = jnp.asarray(rng.standard_normal((128, 256)) / np.sqrt(256), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((256, 64)), jnp.float32)
        scale = jnp.asarray(rng.uniform(0.5, 2.5, size=(64,)), jnp.float32)
        return x, formats.TernaryWeights.of(w, scale=scale)

    for interpret in (False, True):
        def dew_fn(x, weights, *, interpret=interpret):
            return gemm.ternary_weight_product(x, weights, quantize_activations=False,
                                               out_dtype=jnp.float32, interpret_on_cpu=interpret)

        assert_as_exact(jax.jit(dew_fn), jax.jit(decoded_weight_dot), draw,
                        f"ternary_weight interp={interpret}",
                        seeds=8, truth_fn=functools.partial(decoded_weight_dot, dtype=jnp.float64))
    # Unnamed on a GPU, its launch wherever its tile holds.
    with generation.assumed("sm90"), generation.routes() as found:
        jax.eval_shape(lambda x, weights: gemm.ternary_weight_product(
            x, weights, quantize_activations=False, out_dtype=jnp.float32), *draw(0))
    assert ("grouped_matmul", "rime") in {(route.choice, route.kernel) for route in found}, found


@pytest.mark.mesh(devices=2)
def test_a_column_split_ternary_pullback_over_an_odd_half_width_runs_on_an_explicit_mesh():
    """`gemm.ternary_weight_product`'s pullback; outside `jax.set_mesh` the placed arguments' types
    carry the mesh."""
    rng = np.random.default_rng(14261)
    values = rng.integers(-1, 2, (256, 6146)).astype(np.float32)
    scale = np.exp2(rng.integers(-2, 3, (6146,))).astype(np.float32)
    weights = formats.TernaryWeights.of(values * scale, scale=scale)
    rows = rng.integers(-3, 4, (8, 256)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 6146)).astype(np.float32)

    def pulled(rows, weights, cotangent, placed=False):
        out, pull = jax.vjp(lambda rows: gemm.ternary_weight_product(
            rows, weights, quantize_activations=False, out_dtype=jnp.float32), rows)
        return pull(jax.sharding.reshard(cotangent, jax.typeof(out).sharding) if placed else cotangent)[0]

    plain = pulled(jnp.asarray(rows), weights, jnp.asarray(cotangent))
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    placed = dataclasses.replace(weights, scale=jax.device_put(
        jnp.asarray(weights.scale), NamedSharding(mesh, PartitionSpec("tensor"))))
    for cotangent_placed, in_context in itertools.product((True, False), (True, False)):
        held = (jax.device_put(cotangent, NamedSharding(mesh, PartitionSpec())) if cotangent_placed
                else cotangent)
        with jax.set_mesh(mesh) if in_context else contextlib.nullcontext():
            grad = jax.jit(functools.partial(pulled, placed=cotangent_placed))(
                jax.device_put(rows, NamedSharding(mesh, PartitionSpec())), placed, held)
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain),
                                      err_msg=f"placed={cotangent_placed} in_context={in_context}")


def test_a_ternary_weight_product_quantizes_its_activations_as_bitnet_does():
    """BitNet b1.58's per-token int8 activation quantization, a zero row's product zero, and the unquantized
    straight-through gradient in the rows and the scale, on both routes (row 1464)."""
    rng = np.random.default_rng(1466)
    x_bit = jnp.asarray(rng.standard_normal((32, 256)), jnp.bfloat16).at[0].set(0.0)
    w_bit = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((256, 64)), jnp.float32))
    x_f32 = x_bit.astype(jnp.float32)
    peak = jnp.max(jnp.abs(x_f32), axis=-1)
    safe_peak = jnp.where(peak > 0, peak, jnp.float32(1.0))
    quotient = precision.correctly_rounded_divide(x_f32, safe_peak[:, None])
    x_q = jnp.clip(jnp.round(quotient * jnp.float32(127.0)), -128.0, 127.0)
    w_bf16 = w_bit.unscaled(jnp.bfloat16)
    dot_int = jax.lax.dot(x_q.astype(jnp.bfloat16), w_bf16, preferred_element_type=jnp.float32)
    ref_bit = precision.twice_scaled(precision.correctly_rounded_divide(dot_int, jnp.float32(127.0)),
                                     peak[:, None], w_bit.scale)
    max_col = int(jnp.argmax(jnp.abs(x_bit[1])))
    tan_x = jnp.zeros_like(x_bit).at[1, max_col].set(jnp.bfloat16(1.0))
    dx_exact = (jax.lax.dot(jnp.ones((32, 64), jnp.bfloat16), w_bf16.T,
                            preferred_element_type=jnp.float32) * w_bit.scale).astype(jnp.bfloat16)
    dscale_exact = jnp.sum(precision.twice_scaled(
        precision.correctly_rounded_divide(dot_int, jnp.float32(127.0)), peak[:, None], jnp.float32(1.0)))
    jvp_exact = jax.lax.dot(tan_x, w_bf16, preferred_element_type=jnp.float32) * w_bit.scale
    assert np.asarray(dx_exact[1, max_col]) != 0.0
    for interpret in (False, True):
        got_bit = gemm.ternary_weight_product(x_bit, w_bit, quantize_activations=True,
                                              out_dtype=jnp.float32, interpret_on_cpu=interpret)
        _, (dx, dscale) = jax.value_and_grad(
            lambda a, s, interpret=interpret: jnp.sum(gemm.ternary_weight_product(
                a, dataclasses.replace(w_bit, scale=s), quantize_activations=True,
                out_dtype=jnp.float32, interpret_on_cpu=interpret)),
            argnums=(0, 1))(x_bit, w_bit.scale)
        _, y_tan = jax.jvp(
            lambda a, interpret=interpret: gemm.ternary_weight_product(
                a, w_bit, quantize_activations=True, out_dtype=jnp.float32, interpret_on_cpu=interpret),
            (x_bit,), (tan_x,))
        np.testing.assert_array_equal(np.asarray(got_bit[0]), np.zeros((64,), np.float32))
        np.testing.assert_array_equal(np.asarray(got_bit), np.asarray(ref_bit))
        np.testing.assert_array_equal(np.asarray(dx), np.asarray(dx_exact))
        np.testing.assert_array_equal(np.asarray(dscale), np.asarray(dscale_exact))
        np.testing.assert_array_equal(np.asarray(y_tan[1]), np.asarray(jvp_exact[1]))


@pytest.mark.parametrize("use_bias", [False, True], ids=["no bias", "bias"])
def test_a_dense_layer_serves_a_packed_ternary_kernel_as_its_ternary_product(use_bias):
    """`formats.TernaryWeights` in `Dense`'s `quantization` collection: a checkpoint's weight served as
    its codes (row 1464), no kernel parameter; its inputs' gradient straight through."""
    rng = np.random.default_rng(1464)
    codes = rng.integers(-127, 128, size=(16, 256)).astype(np.float32)
    codes[:, 0] = 127
    values = codes * 2.0 ** -7
    # One entry off the int8 grid (2^-9 beside a peak of 127 * 2^-7): its code is zero, which an
    # unquantized product would not read.
    values[0, 1] = 2.0 ** -9
    codes[0, 1] = 0
    x = jnp.asarray(values.reshape(2, 8, 256), jnp.bfloat16)
    weights = formats.TernaryWeights.of(jnp.asarray(rng.standard_normal((256, 64)), jnp.float32), scale=0.5)
    bias = jnp.asarray(rng.standard_normal((64,)) * 4, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    layer = Dense(64, dtype=jnp.bfloat16, use_bias=use_bias)

    def run(x, weights):
        variables = {QUANTIZATION: {"kernel": weights}, **({"params": {"bias": bias}} if use_bias else {})}
        return layer.apply(variables, x)

    out = jax.jit(run)(x, weights)
    # BitNet's arithmetic written out (as `test_a_ternary_weight_product_quantizes_its_activations_as_...`):
    # each row's largest is 127 * 2^-7, so its int8 codes are `codes`; their exact products with the
    # unpacked codes, then the row's largest over 127 and the matrix's scale.
    exact = jax.lax.dot(jnp.asarray(codes, jnp.bfloat16), weights.unscaled(jnp.bfloat16),
                        preferred_element_type=jnp.float32)
    summed = precision.twice_scaled(precision.correctly_rounded_divide(exact, jnp.float32(127.0)),
                                    jnp.full((16, 1), 127 * 2.0 ** -7, jnp.float32), jnp.float32(0.5))
    expected = (summed + (bias if use_bias else 0)).astype(jnp.bfloat16).reshape(2, 8, 64)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))
    _, pull = jax.vjp(run, x, weights)
    d_x, d_weights = pull(jnp.ones((2, 8, 64), jnp.bfloat16))
    assert not np.any(np.asarray(d_weights.scale)) and np.any(np.asarray(d_x, np.float32))
