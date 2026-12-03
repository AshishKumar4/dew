"""Dew's CPU policy for float32 products (`dew.nn.precision.accumulated`) in the suite's wide CPU
arithmetic (`dew.nn.precision.WIDE_CPU_ARITHMETIC`, which tests/lane_environment.py sets): a CPU sums
them in float64 and rounds once, through every product a layer forms, its gradient's and tangent's
included, and a bias's gradient (`dew.nn.precision.spread`), with x64 off; 16-bit products and other
backends keep their own arithmetic. A library process, without the setting, traces the plain
products."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import with_gradients

from dew.nn.precision import accumulated, float32_dot_general, float32_einsum, float32_matmul

pytestmark = pytest.mark.skipif(jax.default_backend() != "cpu", reason="the policy is the CPU's")

CANCELLING = np.asarray([2.0 ** 24, 1.0, -(2.0 ** 24)], np.float32)
"""Terms whose float32 sum, in the order given, loses the 1 (2^24 + 1 rounds to 2^24), and whose
float64 sum is 1 exactly."""


def products():
    """Each public product over `CANCELLING` against ones, as a [1, 3] by [3, 1] contraction."""
    lhs, rhs = CANCELLING[None], np.ones((3, 1), np.float32)
    return {
        "dot_general": lambda: float32_dot_general(lhs, rhs, (((1,), (0,)), ((), ()))),
        "einsum": lambda: float32_einsum("ik,kj->ij", lhs, rhs),
        "matmul": lambda: float32_matmul(lhs, rhs),
    }


def doubling(kind: str):
    """A dot stating its own derivative, twice the dot's: as a `jax.custom_jvp` or a `jax.custom_vjp`
    (Qwix's kind, when it quantizes a model directly)."""
    def dot(x, y, preferred_element_type=None):
        return jnp.dot(x, y, preferred_element_type=preferred_element_type)

    if kind == "custom_jvp":
        doubled = jax.custom_jvp(dot, nondiff_argnums=(2,))

        @doubled.defjvp
        def _(preferred_element_type, primals, tangents):
            (x, y), (dx, dy) = primals, tangents
            return dot(x, y), 2 * (jnp.dot(dx, y) + jnp.dot(x, dy))
        return doubled
    doubled = jax.custom_vjp(dot, nondiff_argnums=(2,))

    def forward(x, y, preferred_element_type):
        return dot(x, y), (x, y)

    def backward(preferred_element_type, saved, cotangent):
        x, y = saved
        return 2 * jnp.dot(cotangent, y.T), 2 * jnp.dot(x.T, cotangent)

    doubled.defvjp(forward, backward)
    return doubled


def test_a_contraction_bound_to_any_arguments_sums_as_it_is_called():
    """A float32 product's wide sum through each way a caller binds it (`accumulated`): dimension numbers
    given as lists, as JAX takes them, sum as the same numbers given as tuples; a `functools.partial`
    subclass that calls its product otherwise keeps its own call; a callable no hash holds sums as the
    contraction it calls, its value and gradients each equal to the plain binding's."""
    import dataclasses
    import functools

    lhs = jax.random.normal(jax.random.key(0), (6, 5))
    rhs = jax.random.normal(jax.random.key(1), (5, 4))
    numbers = (((1,), (0,)), ((), ()))
    plain = functools.partial(jax.lax.dot_general, dimension_numbers=numbers)

    class Doubled(functools.partial):
        def __call__(self, *operands, **options):
            return 2 * super().__call__(*operands, **options)

    @dataclasses.dataclass
    class Unhashed:
        def __call__(self, *operands, **options):
            return jax.lax.dot_general(*operands, numbers, **options)

    def run(product):
        return with_gradients(lambda a, b: accumulated(product, a, b))(lhs, rhs, jnp.ones((6, 4)))

    expected = run(plain)
    listed = functools.partial(jax.lax.dot_general, dimension_numbers=([[1], [0]], [[], []]))
    for product, factor in ((listed, 1), (Unhashed(), 1), (Doubled(jax.lax.dot_general,
                                                                    dimension_numbers=numbers), 2)):
        for found, wanted in zip(jax.tree.leaves(run(product)), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(np.asarray(found), factor * np.asarray(wanted))
