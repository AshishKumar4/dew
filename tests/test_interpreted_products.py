"""An interpreted launch's products (`product.stepped_sum`): a register family's product sums its depth as a
tensor core's instructions do, whatever order XLA:CPU's dot would choose."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.experimental.pallas import mosaic_gpu as plgpu
from test_mosaic_toolkit import INTERPRETED, ISSUED, RELAYED, _bounded, _matrix, _one_program, _write_matrix

from dew.nn.kernels import generation
from dew.nn.kernels.templates import mosaic, mosaic_sm80, swizzling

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


def _wgmma_stepped(a, b, *, descending: bool = False):
    """`a @ b` by warpgroup MMA's products into a fresh accumulator (`Family.summed`), its depth's steps
    issued from the last where `descending` (`Issuer.descended`), both operands shared tiles, interpreted."""
    from dew.nn.kernels.templates import mosaic_sm90

    family = mosaic_sm90.FED  # one warpgroup, no producer
    issue = family.descended if descending else family.products

    def body(a_gmem, b_gmem, out_gmem):
        def scoped(a_smem, b_smem):
            a_smem[...], b_smem[...] = a_gmem[...], b_gmem[...]
            out_gmem[...] = family.summed((ISSUED, ISSUED), lambda acc: issue(acc, a_smem, b_smem))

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


def _mma_descended(a, b):
    """`a @ b` by mma.sync's products onto a zero accumulator, its depth's steps issued from the last
    (`Issuer.descended`), both operands shared tiles, interpreted."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=1)
    rows = a.shape[0]

    def body(a_gmem, b_gmem, zero_gmem, out_gmem):
        def scoped(a_smem, b_smem, out):
            swizzling.copied(a_gmem, a_smem)
            swizzling.copied(b_gmem, b_smem)
            mosaic.synced(INTERPRETED)
            acc = plgpu.load(zero_gmem, layout=family.layout, optimized=False)
            plgpu.store(out, family.descended(acc, a_smem, b_smem), optimized=False)
            mosaic.synced(INTERPRETED)
            _write_matrix(out, out_gmem)

        swizzling.run_scoped(scoped, _matrix(rows), _matrix(RELAYED),
                             swizzling.plain((rows, RELAYED), jnp.float32))

    out = jax.ShapeDtypeStruct((rows, RELAYED), jnp.float32)
    zero = np.zeros((rows, RELAYED), np.float32)
    return _one_program(family, "descended", body, out, INTERPRETED)(a, b, zero)


@INTERPRETS
@pytest.mark.parametrize("family", ["wgmma", "mma.sync"])
def test_a_descending_product_adds_its_instructions_steps_from_the_last(family):
    """A descending product (`product.Descending`, the keys' gradient's under the accurate forms, ledger
    17126) on warpgroup MMA (Hopper's, row 17280) and mma.sync adds its depth's 16-deep steps from the last:
    across the steps that cancel (`_cancelling_steps`), `-2^24 + 2^24` first, then the 1 the first step
    holds, so both columns read 1, where the steps added from the first lose the 1 in the second."""
    a, b, expected = _cancelling_steps()
    expected[:, 1] = 1.0
    if family == "wgmma":
        found = _wgmma_stepped(a, b, descending=True)
    else:
        with generation.assumed("sm80"):
            found = _mma_descended(a, b)
    np.testing.assert_array_equal(np.asarray(found), expected)
