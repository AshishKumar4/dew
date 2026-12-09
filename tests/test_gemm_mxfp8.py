"""The MXFP8 operand form (`formats.MxFp8`: E4M3 codes, an E8M0 power-of-two scale every 32 depths, OCP MX)
and its grouped product's portable arm (`gemm.mxfp8_product`, row 4519), on the CPU."""


import jax
import jax.numpy as jnp
import mx_matrix
from blockwise_matrix import step_operands
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import generation, projections

SEEDS = 8


def test_an_mxfp8_projections_training_step_is_on_par():
    """One training step through the MXFP8 recipe (`projections.mxfp8_projection`: its output and both
    gradients), the decoded arms in XLA, on par with the recipe in float64 (tests/mx_matrix.py's
    `recipe_truth`) over the draws (check 1), against the same step's float32 sums of the decoded operands."""
    blocks = jnp.asarray([1, 0, 2], jnp.int32)

    def projection(x, w):
        with generation.chosen(mxfp8="xla"):
            return projections.mxfp8_projection(x, w, blocks, out_dtype=jnp.float32)

    plain = mx_matrix.recipe_truth(blocks, jnp.float32)
    assert_as_exact(jax.jit(with_gradients(projection)), jax.jit(with_gradients(plain)), step_operands,
                    "mxfp8 training step", seeds=SEEDS,
                    truth_fn=with_gradients(mx_matrix.recipe_truth(blocks)))


def test_a_block_scaled_products_receipt_cell_runs_the_template_unnamed():
    """A block-scaled product's selector (`gemm._block_scaled_op`, `MXFP8`'s and `NVFP4_BLOCK_OP`'s) runs the
    template unnamed at a cell a receipt declares (`grouped_cells.MX_CELLS`), where it plans a tile; XLA's
    product at another product's cell (its extents, a gather's rows, a dense walk or a finishing epilogue
    another launch),
    at the declared cell where it plans none, and on another GPU."""
    from dew.nn.kernels import gemm, selection
    from dew.nn.kernels.grouped_cells import BlockScaled
    from dew.nn.kernels.templates.gemm import tiling

    timed = BlockScaled(8192, 2560, 9216, 1)
    others = (BlockScaled(8192, 9216, 2560, 1), timed._replace(gathered=True), timed._replace(dense=True),
              timed._replace(epilogue=("a finish",)))
    op = gemm._block_scaled_op(generation.Choice.MXFP8, "an MX product", {("sm100", timed): "a receipt"})
    tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
    with generation.assumed("sm100"):
        kernels = [selection.select(op, gemm.ScaledCase(planned, cell)).kernel
                   for planned, cell in ((tile, timed), *((tile, other) for other in others), (None, timed))]
    with generation.assumed("sm103"):
        kernels.append(selection.select(op, gemm.ScaledCase(tile, timed)).kernel)
    assert kernels == ["mosaic", "xla", "xla", "xla", "xla", "xla", "xla"]


def test_a_block_scaled_products_cell_is_its_launch_walk_and_its_epilogues_program():
    """The cell a block-scaled product reaches its selector with (`gemm.block_scaled_cell`, row 16025): its
    dense walk's apart from its grouped one's, an epilogue's by the program it lowers, two functions of one
    program one cell and another program (a transpose of the same arithmetic among them) or none another;
    an epilogue closing over a value of the trace around it no receipt's cell."""
    from dew.nn.kernels import formats, gemm

    lhs = formats.NvFp4Block.quantized(jnp.ones((128, 256), jnp.float32))
    matrices = formats.NvFp4Block.quantized(jnp.ones((1, 128, 256), jnp.float32))

    def scaled(acc, scale):
        return (acc * scale[:, None]).astype(jnp.bfloat16)

    def scaled_again(acc, scale):
        return (acc * scale[:, None]).astype(jnp.bfloat16)

    def activated(acc, scale):
        return jax.nn.relu(acc * scale[:, None]).astype(jnp.bfloat16)

    def transposed(acc, scale):
        return (acc * scale[:, None]).T.astype(jnp.bfloat16)

    def cell(**options):
        return gemm.block_scaled_cell(lhs, matrices, sides=(jnp.ones((128,), jnp.float32),),
                                      dtypes=(jnp.dtype(jnp.bfloat16),), **options)

    dense = cell(dense=True, epilogue=scaled)
    assert cell(dense=True, epilogue=scaled_again) == dense
    assert len({dense, cell(dense=False, epilogue=scaled), cell(dense=True, epilogue=activated),
                cell(dense=True, epilogue=transposed), cell(dense=True)}) == 5

    cells = []

    def closing(outer):
        def doubled(acc, scale):
            return (acc * scale[:, None] * outer).astype(jnp.bfloat16)
        cells.append(cell(dense=True, epilogue=doubled))
        return outer

    jax.make_jaxpr(closing)(jnp.float32(2))
    assert cells == [None]
