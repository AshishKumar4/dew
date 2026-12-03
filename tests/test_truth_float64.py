"""Check 1's truth is float64's (`reference_error._of_float64`): a null control of truths that are, and each
way a truth has been a second fp32 run, injected."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.parity import FEWEST_SEEDS, GateFailure

WEIGHT = np.random.default_rng(5430).normal(size=(64, 8)).astype(np.float32)
"""A parameter the arms close over, as a model's variables are."""


def held(seed):
    """Rows alone, the weight closed over."""
    return (jnp.asarray(np.random.default_rng([5430, seed]).normal(size=(16, 64)), jnp.float32),)


def drawn(seed):
    """Rows and the weight, both drawn."""
    return (*held(seed), jnp.asarray(WEIGHT))


def product(x, weight):
    return x @ weight


def closing(x):
    """The product over the closed-over float32 weight, at its rows' dtype where they are wider."""
    return x @ WEIGHT


def rounded(x, weight):
    """A product that states its rounding: stored bfloat16, read at its operands' dtype."""
    return (x @ weight).astype(jnp.bfloat16).astype(x.dtype)


def selected(x, weight):
    """The two largest sizes of a product stored bfloat16, negated: its rounding stated once, what is
    selected and negated of it exact."""
    stored = jnp.abs((x @ weight).astype(jnp.bfloat16))
    return (-jax.lax.top_k(stored, 2)[0]).astype(x.dtype)


def dequantized(x, weight):
    """A product over rows their format defines by a division in its own arithmetic."""
    return (x / jnp.asarray(3, x.dtype)) @ weight


def turned(seed):
    """Rows and the weight as complex numbers, each a float32 pair."""
    x, weight = drawn(seed)
    return x * jnp.complex64(1 + 2j), weight * jnp.complex64(3 - 1j)


"""Truths that are float64's: each site's arm (Dew's and the reference alike), its draw and its truth (None:
the reference on the inputs widened)."""

"""Truths that are a second fp32 run, each with the leaf its refusal names."""


def multiplied(x, weight):
    """Each row's first eight values times the weight's first row, elementwise: no product sums them."""
    return x[:, :8] * weight[0]


COMPLEX_ARMS = {"elementwise": multiplied, "a product": product}
"""Complex arms: a product of the values alone, and one that sums products, which check 1 runs on a CPU
under JAX's F32_F32_F32 preset (`summed_as_run`), whose casts kept only the real parts of a complex
product's operands until the fork's release that decomposes it (row 7191)."""


def off_in_its_imaginary_part(arm):
    """`arm` with each value's imaginary part a thousandth too large, its real part exact."""
    def off(x, weight):
        out = arm(x, weight)
        return out + jnp.complex64(1j) * (jnp.imag(out) * jnp.float32(1e-3))
    return off


@pytest.mark.parametrize("name", COMPLEX_ARMS)
def test_an_error_in_a_complex_values_imaginary_part_alone_fails(name):
    """A complex output is judged by its values' magnitudes: an arm whose real parts are the reference's
    and whose imaginary parts are a thousandth off fails, where reading the real parts alone passes it,
    elementwise and through a product's sums."""
    arm = COMPLEX_ARMS[name]
    with pytest.raises(GateFailure):
        assert_as_exact(off_in_its_imaginary_part(arm), arm, turned, f"off in its imaginary part, {name}",
                        seeds=8)


def hypotenuse(x, y):
    """Each pair's hypotenuse, scaled by the larger first, so no square passes float32's range."""
    larger = jnp.maximum(jnp.abs(x), jnp.abs(y))
    held = jnp.where(larger > 0, larger, 1)
    return larger * jnp.sqrt(jnp.square(x / held) + jnp.square(y / held))


def squared_out(x, y):
    """The hypotenuse as written, its squares near 1e50: float64's, past float32's range."""
    return jnp.sqrt(jnp.square(x) + jnp.square(y))


def far(seed):
    """Pairs of float32 values near 1e25, whose squares float32 cannot hold."""
    rng = np.random.default_rng(seed)
    return tuple(np.asarray(rng.uniform(0.5, 2.0, (64, 128)) * 1e25, np.float32) for _ in range(2))


@pytest.mark.tpu(reason="a TPU emulates float64 within float32's range; its truths compute on its host")
def test_a_tpus_truth_is_float64s_past_float32s_range():
    """A truth whose intermediates pass float32's range (squares near 1e50) on a TPU, whose float64 is pairs
    of float32s within float32's range: its truth is IEEE float64's, computed on the host
    (`arm_arithmetic.float64_host`), so a hypotenuse its arms scale on the TPU is on par; computed on the TPU
    its squares overflowed and every seed's truth was infinite (row 7226: a splash cell's dV, NaN on 40
    seeds)."""
    assert_as_exact(jax.jit(hypotenuse), jax.jit(hypotenuse), far, "a hypotenuse past float32's squares",
                    seeds=FEWEST_SEEDS, truth_fn=squared_out)


