"""The GEMM template's kernel gradient (`mosaic_gpu.tgmm`, dW = x^T dy) on each instruction family,
interpreted on the CPU: a dense call's stages read as loaded, and an exactly summed gradient's depth split."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.sharding import Mesh

from dew.nn.kernels import generation, grouped_launch
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

pytestmark = pytest.mark.kernel


@INTERPRETS
@pytest.mark.parametrize("rows", [229, 256])
def test_a_dense_kernel_gradient_of_two_consumers_rotates_its_ring_and_sums_every_row(rows):
    """A dense kernel gradient on an A100 at two consumers over three slots, interpreted: its steps stated
    to its walk (`_tgmm_scheduled`'s `dense_steps`), so the walk rotates its ring (`_Walk.rotates`), and
    its product over small integers is exact at 229 rows (eight 32-row steps, not a rotation's multiple,
    the last step's 5 rows its group's alone: the stated bounds' zeroing past them) and at 256 (eight
    whole steps, nothing zeroed)."""
    draw = np.random.default_rng(2253)
    x = jnp.asarray(draw.integers(-3, 4, (rows, 128)), jnp.bfloat16)
    dy = jnp.asarray(draw.integers(-3, 4, (rows, 64)), jnp.bfloat16)
    tiles = tiling.Tiles(128, 64, 32, 3, 1, warpgroups=2, family="mma.sync")
    with generation.assumed("sm80"):
        dw = mosaic_gpu.tgmm(x, dy, jnp.asarray([rows], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                             multiprocessors=1, interpret=grouped_launch.INTERPRETED, dense=True)
    np.testing.assert_array_equal(np.asarray(dw)[0], np.asarray(x, np.float32).T @ np.asarray(dy, np.float32))


@pytest.mark.parametrize("rows", [229, 256])
def test_a_dense_kernel_gradient_with_a_prologue_lowers_for_an_a100(rows):
    """A dense kernel gradient on an A100 at two consumers over three slots whose prologue scales its rows'
    stage by a depth vector, lowered on any host at 229 rows (its last step partial, its rows past them
    zeroed) and 256 (every step whole, nothing zeroed): its stated rows a static of its launch, so its steps'
    bounds are constants of its kernel, not a captured scalar it reads as a buffer."""
    def scaled(stage, scale):
        return (stage * scale).astype(stage.dtype)

    tiles = tiling.Tiles(128, 128, 32, 3, 1, warpgroups=2, family="mma.sync")

    def dw(x, dy, scale):
        return mosaic_gpu.tgmm(x, dy, jnp.asarray([rows], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                               multiprocessors=1, interpret=False, dense=True, prologue=scaled,
                               prologue_operands=(scale,), prologue_axes=(("depth",),))

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    operands = bf16((rows, 128)), bf16((rows, 128)), jax.ShapeDtypeStruct((128,), jnp.float32)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(dw).trace(*operands).lower(lowering_platforms=("cuda",))
