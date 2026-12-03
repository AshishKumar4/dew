"""The NVFP4 operand as Blackwell's block-scaled tensor cores read it (`formats.NvFp4Block`: E2M1 codes, an
E4M3 scale every 16 depths under a tensor scale), its grouped product (`gemm.nvfp4_block_product`), the
inference projection quantizing its rows (`gemm.nvfp4_quantized_product`) and the NVFP4 recipe
(`projections.nvfp4_projection`), row 4519's NVFP4 arm, on the CPU."""


import jax.numpy as jnp
import numpy as np
from low_precision_support import spread

from dew.nn.kernels import formats, gemm
from dew.nn.kernels.templates import product
from dew.quantization import packed_values

SEEDS = 8


def test_an_nvfp4_operand_is_its_values_again_and_its_stored_matrix():
    """An NVFP4 operand's values quantize to themselves (`NvFp4Block.quantized`), its codes E2M1 values and
    its blocks' largest code at most 6, where its tensor scale is a power of two, so each value (a code
    times its block's scale and the tensor's) is exact in fp32; and a stored NVFP4 matrix (`formats.NvFp4`)
    read as the block-scaled products read it (`NvFp4Block.of`) holds its values, its depths in their own
    order. Values rounded to fp32 under another tensor scale need not: a block's largest over the tensor
    scale may round above its scale, which takes the next (row 5456)."""
    drawn = spread(0, (64, 256), product.NVFP4.depth)
    # Its largest magnitude 6 x 448 / 8, so its tensor scale is 1/8.
    operand = formats.NvFp4Block.quantized(drawn / jnp.max(jnp.abs(drawn)) * np.float32(6 * 448 / 8))
    assert float(operand.scale) == 1 / 8
    values = operand.decoded() * operand.scale
    again = formats.NvFp4Block.quantized(values)
    np.testing.assert_array_equal(np.asarray(again.decoded() * again.scale), np.asarray(values))
    assert float(jnp.max(jnp.abs(operand.codes.astype(jnp.float32)))) <= 6
    stored = formats.NvFp4.quantized(spread(1, (64, 256), product.NVFP4.depth).T)
    read = formats.NvFp4Block.of(stored)
    np.testing.assert_array_equal(np.asarray(read.decoded()[0].T * read.scale),
                                  np.asarray(packed_values(stored)))


def _operands(seed: int, shapes: tuple) -> tuple:
    """`low_precision_support.spread`'s draws of each of `shapes`, from `seed` on."""
    return tuple(spread(seed + index, shape, product.NVFP4.depth) for index, shape in enumerate(shapes))


GROUP_BLOCKS = (1, 0, 2, 1)
"""Each group's 128-row blocks: a one-block group, an empty one, two blocks, one."""


def test_an_nvfp4_quantized_projection_is_its_quantized_rows_product():
    """An inference projection of a stored NVFP4 matrix with its rows quantized as it runs
    (`gemm.nvfp4_quantized_product`), rows no whole 128s: bitwise the NVFP4 block product of its rows,
    padded, and the matrix as one group (XLA's arm on a CPU)."""
    x, w = spread(4, (200, 256), product.NVFP4.depth), spread(5, (256, 128), product.NVFP4.depth)
    matrix = formats.NvFp4.quantized(w)
    out = gemm.nvfp4_quantized_product(x, matrix, out_dtype=jnp.float32)
    padded = jnp.pad(x, ((0, 56), (0, 0)))
    expected = gemm.nvfp4_block_product(formats.NvFp4Block.quantized(padded), formats.NvFp4Block.of(matrix),
                                        jnp.asarray([2], jnp.int32), out_dtype=jnp.float32)[:200]
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))


