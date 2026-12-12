"""MXFP8 projection arithmetic, device selection and epilogue identity."""

import jax
import jax.numpy as jnp
import mx_matrix
import pytest
from blockwise_matrix import step_operands
from reference_error import assert_as_exact, with_gradients

import dew
from dew.nn.kernels import gemm, generation, projections, selection
from dew.nn.numerics import DTYPE_PRESETS, MXFP8, NVFP4, LowPrecision, Numerics, projection_role


def test_a_b300_recipe_step_runs_every_planned_product_on_the_template():
    """The recipe's dense entry, its padding and per-device row count deciding its tiles: each product the
    template plans, every row count's, the template's unnamed, and a gated MLP's chain's alike."""
    def train(x, w, g):
        y, pull = jax.vjp(lambda x, w: projections.recipe_projection(x, w, out_dtype=x.dtype), x, w)
        return y, pull(g)

    mesh = jax.sharding.AbstractMesh((2,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,))
    with generation.assumed("sm103"), jax.sharding.use_abstract_mesh(mesh), projection_role("mlp"):
        for preset, choice in ((MXFP8, generation.Choice.MXFP8), (NVFP4, generation.Choice.NVFP4_BLOCK)):
            for rows in (12288, 8192, 4096):
                with generation.run_precision(preset), generation.routes() as routes:
                    operands = ((rows * 2, 2560), (2560, 9216), (rows * 2, 9216))
                    jax.eval_shape(train, *(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in operands))
                taken = [(r.kernel, r.forced) for r in routes if r.choice == choice]
                # The forward, its input gradient and the one-group kernel gradient (its product over the
                # tokens) each planned, so each the template's, unnamed.
                assert taken == [("mosaic", None)] * 3, (preset, rows, taken)
        # A gated MLP's chain: its products the template's, its up epilogue too; MXFP8's rows and matrices
        # quantized by the quantizing launch.
        shapes = ((24576, 2560), (2560, 9216), (2560, 9216), (9216, 2560))
        delayed = Numerics(DTYPE_PRESETS["bf16-mixed"],
                           low_precision=LowPrecision(recipe="nvfp4", tensor_scaling="delayed"))
        for preset, choice, scales in ((MXFP8, generation.Choice.MXFP8, None),
                                       (delayed, generation.Choice.NVFP4_BLOCK, (jnp.float32(1.0),) * 2)):
            with generation.run_precision(preset), generation.routes() as routes:
                jax.eval_shape(lambda x, gate, up, down, scales=scales: projections.recipe_chain(
                    x, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=x.dtype, gate=gate,
                    tensor_scales=scales), *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
            assert {r.kernel for r in routes if r.choice == choice} == {"mosaic"}, (choice, routes)
            quantized = [r.kernel for r in routes if r.choice == generation.Choice.MX_QUANTIZE]
            assert scales or (len(quantized) >= 4 and set(quantized) == {"pallas"}), routes


@pytest.mark.parametrize("blocks", [(1, 0, 2), (3,)], ids=["groups", "one group"])
def test_an_mxfp8_projections_training_step_is_on_par(blocks):
    """Check both gradients and the output against sums of decoded values; one group's kernel gradient is the
    recipe's own MX product over the tokens."""
    blocks = jnp.asarray(blocks, jnp.int32)

    def projection(x, w):
        with generation.chosen(mxfp8="xla"):
            return projections.mxfp8_projection(x, w, blocks, out_dtype=jnp.float32)

    def draw(seed):
        x, w, cotangent = step_operands(seed)
        return x, w[:len(blocks)], cotangent

    x, w, cotangent = draw(0)
    with jax.numpy_dtype_promotion("strict"):  # a strict run reaches the recipe's decodes, 16-bit and fp32
        jax.eval_shape(with_gradients(projection), x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), cotangent)
    plain = mx_matrix.recipe_truth(blocks, jnp.float32)
    assert_as_exact(jax.jit(with_gradients(projection)), jax.jit(with_gradients(plain)), draw,
                    "mxfp8 training step", seeds=8,
                    truth_fn=with_gradients(mx_matrix.recipe_truth(blocks)))


def test_a_block_scaled_product_runs_the_template_unnamed_wherever_it_plans_a_tile():
    """`gemm.MXFP8`'s and `NVFP4_BLOCK_OP`'s preference: on a Blackwell every call it plans a tile for the
    template's, one it plans none for XLA's. `dew.jit`'s algebra pass, rewriting a recipe's body, keeps the
    template's launch."""
    from dew.nn.kernels.templates.gemm import tiling
    tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")

    def kernel(op, gpu, planned):
        with generation.assumed(gpu):
            return selection.select(op, gemm.ScaledCase(lambda: planned)).kernel

    for op in (gemm.MXFP8, gemm.NVFP4_BLOCK_OP):
        assert [kernel(op, gpu, planned) for gpu in ("sm100", "sm103") for planned in (tile, None)] == [
            "mosaic", "xla"] * 2, op
    blocks, shapes = jnp.asarray([96], jnp.int32), ((12288, 2560), (2560, 1024))
    with generation.assumed("sm103"), generation.routes() as routes:
        dew.jit(lambda x, w: projections.mxfp8_projection(x, w, blocks, out_dtype=x.dtype)).trace(
            *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
    assert {(route.choice, route.kernel) for route in routes if route.choice in (
        gemm.MXFP8.choice, generation.Choice.GROUPED_MATMUL)} == {(gemm.MXFP8.choice, "mosaic")}, routes
