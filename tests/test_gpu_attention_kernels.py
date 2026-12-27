"""GPU-only attention kernel cells (`gpu_flow`): Rime's paged decode contract, a shared bias's deterministic
training step, decode derivatives and a sparse selection's launches, explicitly composed across the two
active parts."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_contracts_attention as contracts
import test_decode_attention as decode
import test_sparse_attention as sparse
from gpu_flow import Cell, repeats_bit_for_bit, run_cells

from dew.nn.attention import scaled_dot_product_attention

pytestmark = pytest.mark.gpu(reason="each kernel's GPU route: Rime's attention and decode, cuDNN and Mosaic")


def a_shared_bias_step_repeats_bit_for_bit() -> None:
    """Shared-bias bf16 causal training step repeats bit-for-bit under deterministic ops (row 6132)."""
    rng = np.random.default_rng(2620)
    shape = (4, 2048, 8, 64)

    def normal(scale: float = 1.0):
        return jnp.asarray(scale * rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)

    query, key, value, cotangent = normal(), normal(0.3), normal(), normal()
    bias = jnp.asarray(0.5 * rng.standard_normal((1, 8, 1, 2048), dtype=np.float32))

    @jax.jit
    def step(q, k, v, b, cot):
        _, pull = jax.vjp(lambda q_, k_, v_, b_: scaled_dot_product_attention(
            q_, k_, v_, bias=b_, causal=True, implementation="rime"), q, k, v, b)
        return pull(cot)

    repeats_bit_for_bit(step, query, key, value, bias, cotangent, runs=6,
                        names=[f"the {name}'s gradient" for name in ("query", "key", "value", "bias")])


def _cached_causal_pullback():
    """An asymmetric cached tile must visit every causal pair once in both sweeps."""
    import tokamax
    from tokamax._src.ops.attention import pallas_triton, pallas_triton_vjp

    from dew.nn.kernels.tuning import Timings

    q = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)
    k = q.at[:, 0, :, 0].set(1)
    dy = q.at[:, (31, 63), :, 0].set(1)
    launch = pallas_triton.PallasTritonFlashAttention()
    bound = launch.bind(q, k, k, is_causal=True, precision=None, logits_scale=1., return_residuals=True)
    reverse = pallas_triton_vjp.PallasTritonFlashAttentionVjp().bind(**bound.vjp_arg_spec)
    tile = pallas_triton_vjp.Config(block_m1=64, block_n1=32, block_m2=32, block_n2=64,
                                    num_stages=2, num_warps=4)
    measured = tokamax.BenchmarkData(1., 1., (1.,), {})
    picks = ((bound, Timings({bound.heuristics_config: measured})), (reverse, Timings({tile: measured})))

    def pullback(implementation):
        def call(x, y, z):
            return scaled_dot_product_attention(x, y, z, implementation=implementation, causal=True)
        return jax.jit(lambda x, y, z, cot: jax.vjp(call, x, y, z)[1](cot))(q, k, k, dy)

    device, = q.devices()
    with (tokamax.AutotuningResult(device.device_kind, picks),
          tokamax.config.autotuning_cache_miss_fallback("error")):
        actual = pullback("triton")
    jax.tree.map(np.testing.assert_array_equal, actual, pullback("reference"))


def test_the_attention_kernels_run_on_this_gpu_part3():
    run_cells([
        Cell("cached Triton pullback covers the causal diagonal", _cached_causal_pullback,
             at_run="exact gradient of two dyadic uniform rows under a device-local tuning result"),
        Cell("a step with a bias every row shares repeats bit for bit: a key bias",
             a_shared_bias_step_repeats_bit_for_bit,
             at_run="no check-1 site: six runs of one step its run computes and compares bit for bit"),
        Cell("a decode step's sinks take their gradient and tangent through the dispatch: plain",
             functools.partial(
                 decode.a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch, None)),
    ])


@pytest.mark.generations("sm90", beside=True)
def test_the_attention_kernels_run_on_this_gpu_part6():
    run_cells([
        Cell("Rime's paged decode holds every order",
             functools.partial(contracts.test_the_paged_decode_kernel_holds_every_order, bf16=True), "sm90"),
        Cell("a decode call naming cuDNN differentiates under deterministic ops",
             decode.a_decode_call_naming_cudnn_differentiates_under_deterministic_ops),
        Cell("a selection's top-k mask and its keys' bits by their launches are the sorted selection's",
             functools.partial(sparse.a_top_k_mask_is_its_selection_and_its_keys_bits_are_its_runs, "rime",
                               traced=False),
             at_run="no check-1 site: its run compares the masks bit for bit with the sorted selection's"),
    ])
