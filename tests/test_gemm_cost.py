"""A GEMM launch's work as its custom call states it to Dew's FLOP count (`lowered.kernel_launches`): the
hardware's read from what its kernel emits over the walk the launch states (`pricing.Walk.stated`,
kernel-templates.md section 6: a kernel's work never declared, row 14181), the model's declared apart
(`model_flops`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from dew.nn.kernels import generation
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

pytestmark = pytest.mark.kernel

TILE = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family="wgmma")
"""An H100's cooperative tile: two consumers, each 64 of its 128 rows."""

DEPTH, WIDTH = 256, 128
"""Every product's contraction and columns: four 64-deep steps, one column of tiles."""


def _launch(launch, *arrays):
    """The one Mosaic launch `launch` lowers for an H100 and its calls, as the lowered program's reader reads
    them (`lowered.kernel_launches`)."""
    from dew.nn.kernels.lowered import kernel_launches

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(launch).trace(*arrays).lower(lowering_platforms=("cuda",))
    ((call, times),) = [each for each in kernel_launches(lowered) if each[0].kind == "mosaic_gpu"]
    return call, times


def _counted(launch, *arrays) -> tuple[float, float]:
    """The model's and the hardware's FLOPs of the one Mosaic launch `launch` lowers for an H100, as its
    custom call states them (`_launch`)."""
    call, times = _launch(launch, *arrays)
    assert call.model_flops is not None and call.flops is not None, call
    return call.model_flops * times, call.flops * times


def _product(rows: int, sizes: tuple[int, ...] | None, prologue=None):
    def product(lhs, rhs):
        groups = jnp.asarray([rows] if sizes is None else sizes, jnp.int32)
        return mosaic_gpu.gmm(lhs, rhs, groups, tiles=TILE, transpose_rhs=False, out_dtype=jnp.bfloat16,
                              multiprocessors=132, dense=sizes is None, prologue=prologue)

    return product


