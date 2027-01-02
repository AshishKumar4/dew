"""`projections.chain` in a block-scaled recipe (row 12721): the up epilogue quantizes the hidden
activation (`gemm.mxfp8_finished`, `gemm.nvfp4_block_finished`, `quantized.QuantizedRows`), NVFP4's at its
delayed scale."""


import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blockwise_matrix import assert_bitwise_leaves
from generation_support import INTERPRETS
from reference_error import with_gradients

from dew.nn.dense import nvfp4_amax
from dew.nn.kernels import bits, generation, projections
from dew.nn.kernels._gemm.hooks import ColumnLocal


@ColumnLocal
def _swiglu(gate, up):
    """A gated MLP's SwiGLU of its rounded gate and up, in fp32, entrywise (declared column-local, as
    `activations.gated_hook` is)."""
    return jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)


def _operands(seed: int, rows: int, gated: bool):
    # Every contraction whole 256s, an E2M1 product's block-scaled step on tcgen05.
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.normal(size=(rows, 256)), jnp.bfloat16)
    matrices = [jnp.asarray(rng.normal(size=(256, 512)) / 16, jnp.bfloat16) for _ in range(1 + gated)]
    down = jnp.asarray(rng.normal(size=(512, 256)) / 16, jnp.bfloat16)
    cotangent = jnp.asarray(rng.normal(size=(rows, 256)), jnp.bfloat16)
    return x, matrices, down, cotangent


def _scales(x):
    """Delayed tensor scales a step's histories hold, not the step's own: the rows' at twice their largest
    magnitude, the hidden activation's at a scale that clips its largest blocks (delayed scaling's)."""
    return (bits.nvfp4_tensor_scale(2 * nvfp4_amax(x)), jnp.float32(2.0 ** -9))


def a_block_scaled_chain_is_its_projections_apart(recipe: str, gated: bool, *, interpret: bool) -> None:
    """`projections.chain`'s up epilogue in a block-scaled recipe: MXFP8's activation quantized to E4M3 codes
    and E8M0 scales, NVFP4's sums scaled by both delayed tensor scales and the activation quantized to E2M1
    two a byte (row 12743); the scales transposed as the down product reads them, in XLA on the up launch's
    fp32 sums, which no element program says (`rime_sums`, its route naming why). Apart: the recipe's
    projections, the activation between them in XLA (row 12721)."""
    x, matrices, down, cotangent = _operands(12731 + gated, 256, gated)
    matrices, down = [matrix[None] for matrix in matrices], down[None]
    scales = _scales(x) if recipe == "nvfp4" else (None, None)
    activation = _swiglu if gated else jax.nn.gelu
    group_blocks = jnp.asarray([2], jnp.int32)
    choice = projections.RECIPES[recipe].choice

    def chained(x, *matrices):
        *gate, up, down = matrices
        return projections.chain(recipe, x, up, down, activation, out_dtype=jnp.bfloat16,
                                 tensor_scales=scales if recipe == "nvfp4" else None,
                                 gate=gate[0] if gate else None, interpret_on_cpu=interpret)

    def apart(x, *matrices):
        *firsts, down = matrices

        def projected(rows, matrix, scale):
            given = {"tensor_scale": scale} if recipe == "nvfp4" else {}
            return projections.RECIPES[recipe].projection(rows, matrix, group_blocks, out_dtype=jnp.bfloat16,
                                                          interpret_on_cpu=interpret, **given)

        hidden = activation(*(projected(x, matrix, scales[0]) for matrix in firsts)).astype(jnp.bfloat16)
        return projected(hidden, down, scales[1])

    assumed = generation.assumed("sm100") if interpret else contextlib.nullcontext()
    with assumed, generation.chosen(**{choice: "rime"}), generation.routes() as routes:
        fused = jax.jit(with_gradients(chained))(x, *matrices, down, cotangent)
        separate = jax.jit(with_gradients(apart))(x, *matrices, down, cotangent)
    names = ("value", "d_x", *(f"d_{name}" for name in ("gate", "up")[2 - len(matrices):]), "d_down")
    assert_bitwise_leaves(names, fused, separate)
    taken = [route for route in routes if route.choice == choice]
    expected_kernels = {"rime", "rime_sums"} if recipe == "blockwise_fp8" else {"rime"}
    assert {route.kernel for route in taken} == expected_kernels, taken
    if "rime_sums" in expected_kernels:
        assert {route.refusal.code for route in taken if route.kernel == "rime_sums"} == {"program"}, taken


@INTERPRETS
# Each recipe once, gated and ungated each at least once.
@pytest.mark.parametrize("gated, recipe", [(False, "mxfp8"), (True, "nvfp4"), (True, "blockwise_fp8")],
                         ids=["ungated-mxfp8", "gated-nvfp4", "gated-blockwise_fp8"])
def test_a_block_scaled_chain_through_the_template_is_its_projections_apart(gated, recipe):
    """`a_block_scaled_chain_is_its_projections_apart`, as a B200's on this host (its native run a GPU tier
    cell, tests/test_gpu_gemm.py)."""
    a_block_scaled_chain_is_its_projections_apart(recipe, gated, interpret=True)
