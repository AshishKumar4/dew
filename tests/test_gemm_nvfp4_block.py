"""The NVFP4 operand as Blackwell's block-scaled tensor cores read it (`formats.NvFp4Block`: E2M1 codes, an
E4M3 scale every 16 depths under a tensor scale), its grouped product (`gemm.nvfp4_block_product`), the
inference projection quantizing its rows (`gemm.nvfp4_quantized_product`) and the NVFP4 recipe
(`projections.nvfp4_projection`), row 4519's NVFP4 arm, on the CPU."""


from low_precision_support import spread

from dew.nn.kernels.templates import product

SEEDS = 8


def _operands(seed: int, shapes: tuple) -> tuple:
    """`low_precision_support.spread`'s draws of each of `shapes`, from `seed` on."""
    return tuple(spread(seed + index, shape, product.NVFP4.depth) for index, shape in enumerate(shapes))


GROUP_BLOCKS = (1, 0, 2, 1)
"""Each group's 128-row blocks: a one-block group, an empty one, two blocks, one."""


