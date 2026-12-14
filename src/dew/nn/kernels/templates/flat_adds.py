"""A warpgroup's fp32 WGMMA accumulator added into a device buffer as FlashAttention 3 adds its dQ: each
thread's registers stored to shared memory four floats an instruction (a quad: its two registers of one
column group, rows `r` and `r + 8`), a quad's 128 threads contiguous, so no store is narrower than 128 bits
and none conflicts, and each buffer reduced into its span of the accumulator's block by one linear bulk
reduce (`cp.reduce.async.bulk ... .add.f32`), no tensor map. The block holds the tile permuted as its
threads hold it, quad-major (`unpermuted` puts its rows and columns back in XLA)."""

import dataclasses

import jax
from jax import numpy as jnp
from jax._src.lib.mlir.dialects import llvm, nvvm
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, vector

from dew.nn.kernels.templates import resources, swizzling

QUAD = 4
"""The floats of a quad: a thread's two WGMMA registers of one column group of 8 (two columns each)."""

ROWS = 64
"""A WGMMA fp32 accumulator tile's rows (its warpgroup's M)."""

STAGED = swizzling.SWIZZLE_BYTES
"""The swizzle a flat add's fp32 buffers are declared at: their bytes its stores address from their base
alone, every other reader of them (a launch's epilogue through its stage) at this swizzle."""

REDUCE = "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$0], [$1], $2;"
"""A linear bulk reduce of a shared-memory buffer's floats into device memory, a bulk group's copy."""


def quads(rows: int, columns: int) -> int:
    """A thread's quads of a WGMMA fp32 tile of `rows` (whole `ROWS`-row blocks) and `columns` columns: one a
    block's column group of 8."""
    return rows // ROWS * (columns // 8)


@dataclasses.dataclass(frozen=True, eq=False)
class FlatAdd:
    """`flat_added`'s body (`plgpu.inline_mgpu`'s): `value`, a `[M ROWS, N]` fp32 tile in the WGMMA layout
    (its registers a row block's column groups' in turn, each group's two row halves), stored a quad an
    instruction into its buffers in turn (`parts` quads each, quad-major, thread-minor),
    committed to the async proxy under the warpgroup's barrier, then each buffer reduced into its span of the
    blocks (the tile's `M` permuted blocks of the device accumulator, contiguous) by one thread's linear
    bulk reduce, a bulk
    group a buffer as a TMA store's is (`plgpu.wait_smem_to_gmem` counts them). Equal only to itself, as an
    inlined body's counted work is keyed by the body (`inline_work.body_work`)."""

    parts: tuple[int, ...]

    def __call__(self, ctx, value, *refs) -> None:
        del ctx
        *buffers, block = refs
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        word_type = ir.VectorType.get((QUAD,), f32)
        # Registers in the layout's order: a row block's column groups in turn, each its two row halves.
        registers = list(value.registers.flat)
        thread = arith.remui(mgpu_utils.thread_idx(), mgpu_utils.c(resources.THREADS, i32))
        first = 0
        for buffer, count in zip(buffers, self.parts, strict=True):
            base = mgpu_utils.memref_ptr(buffer)
            for quad in range(count):
                low, high = registers[2 * (first + quad)], registers[2 * (first + quad) + 1]
                word = vector.shuffle(low, high, [0, 1, 2, 3])
                at = arith.addi(mgpu_utils.c(quad * resources.THREADS, i32), thread)
                llvm.store(word, mgpu_utils.getelementptr(base, [at], word_type), alignment=16)
            first += count
        mgpu_utils.commit_shared()
        elected = mgpu_utils.single_thread_predicate(mgpu_utils.ThreadSubset.WARPGROUP)
        target = mgpu_utils.memref_ptr(block)
        first = 0
        for buffer, count in zip(buffers, self.parts, strict=True):
            offset = mgpu_utils.c(first * resources.THREADS * QUAD, i32)
            span = mgpu_utils.getelementptr(target, [offset], f32)
            size = mgpu_utils.c(count * resources.THREADS * QUAD * 4, i32)
            mgpu_utils.inline_ptx(REDUCE, span, mgpu_utils.memref_ptr(buffer), size, predicate=elected)
            nvvm.cp_async_bulk_commit_group()
            first += count


def flat_added(value: jax.Array, buffers: tuple, blocks, *, parts: tuple[int, ...]) -> None:
    """`value` (`[M ROWS, N]` fp32 in the WGMMA layout) added into `blocks`, its `M` permuted blocks of a
    device accumulator (contiguous), through `buffers` (fp32 shared memory at `STAGED`, `parts` quads each,
    every quad of the tile in one of them), each buffer's earlier readers retired by the caller
    (`FlatAdd`)."""
    if value.shape[0] % ROWS or sum(parts) != quads(*value.shape):
        raise ValueError(f"{parts} quads of buffers for a {value.shape} tile")
    staged = plgpu.RefType(swizzling.swizzle_transforms(jnp.float32, STAGED))
    arg_types = (plgpu.Layout.WGMMA, *(staged for _ in buffers), plgpu.RefType())
    plgpu.inline_mgpu(arg_types=arg_types)(FlatAdd(parts))(value, *buffers, blocks)


def permuted_shape(queries: int, columns: int) -> tuple[int, ...]:
    """A query head's accumulator blocks for `queries` rows (its steps' whole, those past its own rows
    unread) of `columns` columns: a block a `ROWS`-row tile, its floats as `FlatAdd` reduces them
    (`unpermuted`)."""
    return (-(-queries // ROWS), ROWS * columns)


def unpermuted(blocks: jax.Array, columns: int) -> jax.Array:
    """`blocks` (`[..., T, ROWS * columns]`, `FlatAdd`'s permuted tiles) as `[..., T * ROWS, columns]`: a
    block's float (quad k, warp w, lane `4 a + b`, row half h, column e) is row `16 w + 8 h + a` and column
    `8 k + 2 b + e` of its tile (the WGMMA layout's)."""
    *lead, tiles, _ = blocks.shape
    split = blocks.reshape(*lead, tiles, quads(ROWS, columns), 4, 8, 4, 2, 2)
    n = len(lead)
    k, w, a, b, h, e = (n + 1 + i for i in range(6))
    order = (*range(n), n, w, h, a, k, b, e)
    return jnp.transpose(split, order).reshape(*lead, tiles * ROWS, columns)
