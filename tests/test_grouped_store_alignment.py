"""A grouped GEMM's output stores from each group's first row, known only as it runs: a tensor copy's shared
source must start on a 128-byte unit (row 14182), which a share's rows of narrower staged rows meet only
from the tile's first row."""

import re

import fla_gdn_support as support
import jax
import jax.numpy as jnp
from generation_support import COMPILES_ON_CPU

from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import tiling


@COMPILES_ON_CPU
def test_a_grouped_tile_whose_staged_rows_start_off_a_tensor_copys_unit_stores_its_shares_by_its_threads():
    """A grouped forward's tile stores each group's rows from its group's first row, known only as it runs:
    on an RTX PRO 6000 a tensor copy of a bf16 output staged in 32-column chunks (64-byte rows: block_n 160
    and 224) faulted at an odd group start (CUDA_ERROR_MISALIGNED_ADDRESS), so such a share's rows are stored
    by the warpgroup's threads, a share of every row by one copy from its first (`stores._rows_share`):
    every width a candidate, as a depth split's, a scattered output's, an A100's and a dense call's are,
    and the grouped launch at 160 columns lowers through ptxas for a compile-only sm120."""
    from kernel_compile import PTX, compile_mosaic_kernels, mosaic_failures

    gmm = grouped_matmul.MosaicGmm()
    x = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((8, 4096, 13440), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32)
    forward = {"interpret": False, "out_dtype": "bfloat16", "trans_rhs": False}

    def tile(block_n: int, family: str = "mma.sync.fed", **stated) -> tiling.Tiles:
        return tiling.Tiles(128, block_n, 32, 3, 1, **{"warpgroups": 2, **stated}, family=family)

    with generation.assumed("sm120"):
        grouped = gmm.bind(x, w, sizes, **forward)
        assert all(gmm.candidate(grouped, tile(block_n), generation.gpu_target())
                   for block_n in (128, 160, 192, 224))

    def launched(x, w, sizes):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile(160)}):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16)

    found = compile_mosaic_kernels([support.KernelCase("grouped forward at 160 columns",
                                                       lambda: (launched, (x, w, sizes)))], "sm120")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    assert found and all(record.get("kernels") for record in found), found
    # Its tiles' shares copied whole by one tensor copy on some tiles and stored by the threads on others, so
    # a chunk's buffer waits for every TMA store before it, not a count of groups that one tile's threaded
    # share issued none of (row 17739: a full share's two groups, then a partial share's second chunk
    # waiting for one outstanding, wrote the buffer the first tile's last copy was still reading).
    waits = [int(count) for text in PTX.values() if tiling.GMM in text
             for count in re.findall(r"cp\.async\.bulk\.wait_group\.read\s+(\d+)", text)]
    assert waits and set(waits) == {0}, waits
