"""MXFP8 projection arithmetic, device selection and epilogue identity."""

import jax
import jax.numpy as jnp
import mx_matrix
import pytest
from blockwise_matrix import step_operands
from reference_error import assert_as_exact, with_gradients

import dew
from dew.nn.kernels import formats, gemm, generation, projections, selection
from dew.nn.numerics import DTYPE_PRESETS, MXFP8, NVFP4, LowPrecision, Numerics, projection_role


def test_mxfp8_training_selects_both_measured_orientations_on_blackwell_ultra():
    """Use the recipe's dense entry so both padding and the per-device row count affect dispatch."""
    def train(x, w, g):
        y, pull = jax.vjp(lambda x, w: projections.recipe_projection(x, w, out_dtype=x.dtype), x, w)
        return y, pull(g)

    mesh = jax.sharding.AbstractMesh((2,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,))
    with generation.assumed("sm103"), jax.sharding.use_abstract_mesh(mesh), projection_role("mlp"):
        for preset, choice in ((MXFP8, generation.Choice.MXFP8), (NVFP4, generation.Choice.NVFP4_BLOCK)):
            for rows, expected in ((12288, "mosaic"), (8192, "mosaic"), (4096, "xla")):
                with generation.run_precision(preset), generation.routes() as routes:
                    operands = ((rows * 2, 2560), (2560, 9216), (rows * 2, 9216))
                    jax.eval_shape(train, *(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in operands))
                taken = [(r.kernel, r.forced) for r in routes if r.choice == choice]
                # The forward's and input gradient's cells measured; the one-group kernel gradient, its
                # product over the tokens, at a cell no receipt timed: NVFP4's in XLA, MXFP8's apart, its
                # operands dequantized in one launch apiece and contracted by `gemm_t`.
                tail = [("xla", None)] if choice == generation.Choice.NVFP4_BLOCK else []
                assert taken == [(expected, None)] * 2 + tail, (preset, rows, taken)
        # A gated MLP's chain at a measured cell, whose up epilogue no receipt names: its three products on
        # their measured routes, as apart; MXFP8's hidden activation quantized by the measured launch.
        shapes = ((24576, 2560), (2560, 9216), (2560, 9216), (9216, 2560))
        delayed = Numerics(DTYPE_PRESETS["bf16-mixed"],
                           low_precision=LowPrecision(recipe="nvfp4", tensor_scaling="delayed"))
        for preset, choice, scales in ((MXFP8, generation.Choice.MXFP8, None),
                                       (delayed, generation.Choice.NVFP4_BLOCK, (jnp.float32(1.0),) * 2)):
            with generation.run_precision(preset), generation.routes() as routes:
                jax.eval_shape(lambda x, gate, up, down, scales=scales: projections.recipe_chain(
                    x, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=x.dtype, gate=gate,
                    tensor_scales=scales), *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
            assert [r.kernel for r in routes if r.choice == choice] == ["mosaic"] * 3, (choice, routes)
            # MXFP8's five quantizations (the rows, three matrices and the hidden activation) the launch's.
            quantized = [r.kernel for r in routes if r.choice == generation.Choice.MX_QUANTIZE]
            assert scales or (len(quantized) >= 5 and set(quantized) == {"pallas"}), routes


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


def test_a_block_scaled_products_receipt_cell_runs_the_template_unnamed():
    """`gemm.MXFP8`'s and `NVFP4_BLOCK_OP`'s cells (`grouped_cells`): a measured projection's two orientations
    the template's; other rows, groups or width, a gather, a dense walk or a finishing epilogue XLA's, which
    `dew.jit`'s algebra pass, rewriting a recipe's body, keeps XLA's (no grouped launch of its product)."""
    from dew.nn.kernels.grouped_cells import BlockScaled
    from dew.nn.kernels.templates.gemm import tiling
    timed, tile = BlockScaled(8192, 2560, 9216, 1), tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
    others = (timed._replace(rows=4096), timed._replace(width=4096), timed._replace(groups=2),
              timed._replace(gathered=True), timed._replace(dense=True), timed._replace(epilogue=("finish",)))

    def kernel(op, gpu, cell, planned=tile):
        with generation.assumed(gpu):
            return selection.select(op, gemm.ScaledCase(lambda: planned, cell)).kernel

    for op in (gemm.MXFP8, gemm.NVFP4_BLOCK_OP):
        assert kernel(op, "sm103", timed) == kernel(op, "sm103", BlockScaled(8192, 9216, 2560, 1)) == "mosaic"
        assert {kernel(op, "sm100", timed), kernel(op, "sm103", timed, None),
                *(kernel(op, "sm103", cell) for cell in others)} == {"xla"}, op
    blocks, shapes = jnp.asarray([96], jnp.int32), ((12288, 2560), (2560, 1024))
    with generation.assumed("sm103"), generation.routes() as routes:
        dew.jit(lambda x, w: projections.mxfp8_projection(x, w, blocks, out_dtype=x.dtype)).trace(
            *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes))
    assert {(route.choice, route.kernel) for route in routes if route.choice in (
        gemm.MXFP8.choice, generation.Choice.GROUPED_MATMUL)} == {(gemm.MXFP8.choice, "xla")}, routes


def test_a_block_scaled_products_cell_is_its_launch_walk_and_its_epilogues_program():
    """Match epilogues by computation, including nested constants and side shapes."""
    lhs = formats.NvFp4Block.quantized(jnp.ones((128, 256), jnp.float32))
    matrices = formats.NvFp4Block.quantized(jnp.ones((1, 128, 256), jnp.float32))

    def scale(transform=lambda values: values):
        return lambda acc, factors: transform(acc * factors[:, None]).astype(jnp.bfloat16)

    def cell(**options):
        return gemm.block_scaled_cell(lhs, matrices, sides=(jnp.ones((128,), jnp.float32),),
                                      dtypes=(jnp.dtype(jnp.bfloat16),), **options)

    def shifted(by):
        offset = jnp.full((128,), by, jnp.float32)
        return lambda acc, scale: (acc * scale[:, None] + offset[None, :]).astype(jnp.bfloat16)

    def nested(by):
        offset = jnp.full((128,), by, jnp.float32)

        @jax.jit
        def shift(acc):
            return acc + offset[None, :]
        return lambda acc, scale: (shift(acc) * scale[:, None]).astype(jnp.bfloat16)

    def row_summed(acc, side):
        return (acc + jnp.sum(side, axis=1)[:, None]).astype(jnp.bfloat16)

    def summed(columns):
        return gemm.block_scaled_cell(lhs, matrices, sides=(jnp.ones((128, columns), jnp.float32),),
                                      dtypes=(jnp.dtype(jnp.bfloat16),), dense=True, epilogue=row_summed)

    dense = cell(dense=True, epilogue=scale())
    assert cell(dense=True, epilogue=scale()) == dense
    assert cell(dense=True, epilogue=shifted(1.0)) == cell(dense=True, epilogue=shifted(1.0))
    assert cell(dense=True, epilogue=nested(1.0)) == cell(dense=True, epilogue=nested(1.0))
    assert cell(dense=True, epilogue=nested(1.0)) != cell(dense=True, epilogue=nested(2.0))
    assert summed(32) != summed(64)
    assert len({dense, cell(dense=False, epilogue=scale()), cell(dense=True, epilogue=scale(jax.nn.relu)),
                cell(dense=True, epilogue=scale(jnp.transpose)), cell(dense=True),
                cell(dense=True, epilogue=shifted(1.0)), cell(dense=True, epilogue=shifted(2.0))}) == 7

    cells = []

    def closing(outer):
        def doubled(acc, scale):
            return (acc * scale[:, None] * outer).astype(jnp.bfloat16)
        cells.append(cell(dense=True, epilogue=doubled))
        return outer

    jax.make_jaxpr(closing)(jnp.float32(2))
    assert cells == [None]
