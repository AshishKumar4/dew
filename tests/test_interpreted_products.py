"""An interpreted launch's products (`product.stepped_sum`): a register family's product sums its depth as a
tensor core's instructions do, whatever order XLA:CPU's dot would choose."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.experimental.pallas import mosaic_gpu as plgpu
from test_mosaic_toolkit import INTERPRETED, ISSUED, _bounded

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic_sm80, swizzling

CANCELLING = 2.0 ** 24
"""The integer past which fp32 holds no odd one: `1 + 2^24` rounds to `2^24` in an fp32 add."""


def _cancelling_steps():
    """Ones `a` and a `b` whose first two columns cancel along a product's depth, `1, 2^24, -2^24`: the first
    within one instruction's 16-deep step (depths 0 to 2), the second across three steps (depths 0, 16 and
    32), every other entry zero; and their product as an MMA's instructions sum it (`product.stepped_sum`):
    the step's exact sum, 1, in the first column, and in the second the steps added in order in fp32, where
    `1 + 2^24` rounds to `2^24` before `-2^24` cancels it, 0. An fp32 sum in order over the depth reads 0
    in both, and an exact sum of the whole depth 1 in both."""
    a = np.ones((ISSUED, ISSUED), np.float32)
    b = np.zeros((ISSUED, ISSUED), np.float32)
    b[[0, 1, 2], 0] = b[[0, 16, 32], 1] = (1.0, CANCELLING, -CANCELLING)
    expected = np.zeros((ISSUED, ISSUED), np.float32)
    expected[:, 0] = 1.0
    return a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), expected


def _wgmma_stepped(a, b):
    """`a @ b` by warpgroup MMA's products into a fresh accumulator (`Family.summed`), both operands shared
    tiles, interpreted."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = mosaic_sm90.FED  # one warpgroup, no producer

    def body(a_gmem, b_gmem, out_gmem):
        def scoped(a_smem, b_smem):
            a_smem[...], b_smem[...] = a_gmem[...], b_gmem[...]
            out_gmem[...] = family.summed((ISSUED, ISSUED), lambda acc: family.products(acc, a_smem, b_smem))

        swizzling.run_scoped(scoped, *(plgpu.SMEM((ISSUED, ISSUED), jnp.bfloat16) for _ in range(2)),
                             collective_axes="wg")

    out = jax.ShapeDtypeStruct((ISSUED, ISSUED), jnp.float32)
    return family.kernel(body, out_type=out, grid=(1,), grid_names=("programs",), consumers=1,
                         interpret=True, name="stepped")(a, b)


@INTERPRETS
@pytest.mark.parametrize("family", ["wgmma", "mma.sync"])
def test_an_interpreted_product_sums_as_its_instructions_do(family):
    """Interpreted, a register family's product sums its depth as a tensor core's instructions do
    (`product.stepped_sum`), whatever order XLA:CPU's dot would choose: a step's products exactly, then
    the steps in order in fp32, on warpgroup MMA's products into a fresh accumulator and on mma.sync's onto
    a zero one (`test_mosaic_toolkit._bounded`, no bound) at the depths that cancel (`_cancelling_steps`).
    The interpreted recurrence template's initial memory's gradient, summed by XLA's own dot, read 2.32 times
    the portable math's distance from float64 (scratch jsf10-probe3, JAX 0.12.1.post6's pin)."""
    a, b, expected = _cancelling_steps()
    if family == "wgmma":
        found = _wgmma_stepped(a, b)
    else:
        with generation.assumed("sm80"):
            found = _bounded(a, b, np.zeros((ISSUED, ISSUED), np.float32), np.zeros((0,), np.int32),
                             family=mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=1),
                             interpret=INTERPRETED)[0]
    np.testing.assert_array_equal(np.asarray(found), expected)
