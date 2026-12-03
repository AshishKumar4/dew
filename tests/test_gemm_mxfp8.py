"""The MXFP8 operand form (`formats.MxFp8`: E4M3 codes, an E8M0 power-of-two scale every 32 depths, OCP MX)
and its grouped product's portable arm (`gemm.mxfp8_product`, row 4519), on the CPU."""


import jax
import jax.numpy as jnp
import mx_matrix
from blockwise_matrix import step_operands
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import generation, projections

SEEDS = 8


GROUP_BLOCKS = (1, 0, 2, 1)
"""Each group's 128-row blocks: a one-block group, an empty one, two blocks, one."""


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


