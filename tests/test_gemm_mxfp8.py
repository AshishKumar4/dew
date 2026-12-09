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
    product at another product's cell (its extents, a gather's rows or a finishing epilogue another launch),
    at the declared cell where it plans none, and on another GPU."""
    from dew.nn.kernels import gemm, selection
    from dew.nn.kernels.grouped_cells import BlockScaled
    from dew.nn.kernels.templates.gemm import tiling

    timed = BlockScaled(8192, 2560, 9216, 1)
    others = (BlockScaled(8192, 9216, 2560, 1), timed._replace(gathered=True), timed._replace(epilogued=True))
    op = gemm._block_scaled_op(generation.Choice.MXFP8, "an MX product", {("sm100", timed): "a receipt"})
    tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
    with generation.assumed("sm100"):
        kernels = [selection.select(op, gemm.ScaledCase(planned, cell)).kernel
                   for planned, cell in ((tile, timed), *((tile, other) for other in others), (None, timed))]
    with generation.assumed("sm103"):
        kernels.append(selection.select(op, gemm.ScaledCase(tile, timed)).kernel)
    assert kernels == ["mosaic", "xla", "xla", "xla", "xla", "xla"]
