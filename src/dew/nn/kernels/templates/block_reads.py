"""A Mosaic GPU program's grid coordinate read where it is used (`fresh_index`), a read the compiler neither
merges with another nor moves (`BlockRead`), so a late use holds no earlier read live."""

import dataclasses

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments, utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith

from dew.nn.kernels import launches


def fresh_index(name: str, grid_names: tuple[str, ...], cluster: tuple[int, ...] = ()) -> jax.Array:
    """`lax.axis_index(name)` on a Mosaic GPU grid of `grid_names` (three at most, each its own block
    coordinate) clustered by `cluster`, read where it is used (`BlockRead`); the interpreter's
    `lax.axis_index` where the launch is interpreted (`launches.interpreting`). Mosaic GPU pads a grid and
    its cluster to three axes at their front and reverses both (Pallas iterates row-major, CUDA column-major:
    `lower_jaxpr_to_module`), so a grid's last axis is its block's `x`."""
    if launches.interpreting():
        return lax.axis_index(name)
    if len(grid_names) > 3:
        raise ValueError(f"a grid of {len(grid_names)} axes squashes its first into one block coordinate")
    dimension = len(grid_names) - 1 - grid_names.index(name)
    extents = ((1,) * (3 - len(cluster)) + tuple(cluster))[::-1]
    scalar = plgpu.Layout.WG_SPLAT(())
    read = plgpu.inline_mgpu(return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar))
    return read(BlockRead(dimension, extents[dimension]))()


@dataclasses.dataclass(frozen=True)
class BlockRead:
    """`fresh_index`'s body (`plgpu.inline_mgpu`'s): the program's block coordinate along `dimension`
    (`%ctaid`), moved into a register by an instruction of side effects where it is used, so no read is
    merged with another or moved, divided by the cluster's `extent` along it as Mosaic GPU scales a
    clustered grid; no synchronization (the checker reads its type, tests/ring_protocol.py)."""

    dimension: int
    extent: int

    def __call__(self, ctx):
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        read = mgpu_utils.inline_ptx(f"mov.u32 $0, %ctaid.{'xyz'[self.dimension]};", result_types=i32,
                                     has_side_effects=True)
        if self.extent > 1:
            read = arith.divui(read, arith.constant(i32, self.extent))
        return mgpu_fragments.FragmentedArray.splat(read, (), is_signed=True)
