"""A diffusion schedule's division of a state by a rate, and an array's by a constant
(`dew.nn.precision.divided`): under the accurate forms IEEE's correctly rounded quotient on every backend, as
the PyTorch sources divide, where XLA's division rounds twice on a CPU (a broadcast divisor's reciprocal,
openxla/xla#51148) and approximately on a GPU; under the fast forms, the default, the backend's own."""

import dataclasses
import math

import jax
import numpy as np
import pytest

from dew.nn.kernels import generation


@pytest.mark.parametrize("site", ["unit range", "magnitude-preserving SiLU", "magnitude-preserving sum"])
def test_a_division_by_a_constant_is_ieee_division_under_jit(site):
    """The library's divisions of an array by a constant are IEEE's under the accurate forms, bit for bit
    with NumPy's, under jit, where XLA takes `x / c` as `x * RN(1 / c)` (row 1402): pixels' `(p - 127.5) /
    127.5` (`dew.inputs.unit_range`) over every float32 the 0-255 range's halves give, and EDM2's
    `silu(x) / 0.596` (`dew.nn.mp.mp_silu`) over a normal draw, and its interpolation's
    `(a + t (b - a)) / sqrt((1 - t)**2 + t**2)` (`dew.nn.mp.mp_sum`) at t = 0.5, where a = b = 0.75
    showed it (train 208's review)."""
    from dew.inputs import unit_range
    from dew.nn.activations import silu
    from dew.nn.mp import mp_silu, mp_sum

    accurate = dataclasses.replace(generation.numerics(), forms="accurate")
    if site == "unit range":
        pixels = np.arange(0, 255.5, 0.5, dtype=np.float32)
        with generation.run_precision(accurate):
            got = np.asarray(jax.jit(unit_range)(pixels))
        expected = (pixels - np.float32(127.5)) / np.float32(127.5)
    elif site == "magnitude-preserving SiLU":
        values = np.random.default_rng(1402).standard_normal(1 << 16).astype(np.float32)
        with generation.run_precision(accurate):
            got = np.asarray(jax.jit(mp_silu)(values))
            expected = np.asarray(jax.jit(silu)(values)) / np.float32(0.596)
    else:
        values = np.concatenate([np.float32([0.75]), np.random.default_rng(1805).standard_normal(1 << 16)])
        values = values.astype(np.float32)
        with generation.run_precision(accurate):
            got = np.asarray(jax.jit(lambda a: mp_sum(a, a, 0.5))(values))
        expected = values / np.float32(math.sqrt(0.5))
    np.testing.assert_array_equal(got.view(np.uint32), expected.astype(np.float32).view(np.uint32))
