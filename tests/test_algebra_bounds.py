"""A real-valued magnitude bound requires proof that its inputs are finite."""

import jax
import jax.numpy as jnp
import pytest

from dew.algebra import terms


@pytest.mark.parametrize(("fn", "declared"), [
    (lambda x, t: jnp.tanh(x / t), {}),
    (lambda x, t: jnp.sign(x / t), {}),
    (lambda x, t: jnp.square(x * 256.0).astype(jnp.float16) * 2.0 ** -16, {0: (1.0, 1.0), 1: (1.0, 1.0)}),
], ids=["a tanh of a quotient by an undeclared value", "a sign of one", "a product of an overflowed value"])
def test_a_bound_over_the_reals_is_stated_of_operands_proven_finite_alone(fn, declared):
    """A bound over the reals is stated of a value its operands are proven finite numbers of alone (row 5780):
    a quotient by a value nothing holds away from zero may be a NaN, whose tanh and
    sign are NaNs, and a square that overflowed float16 times a small scale is an infinity whatever its real
    factors bound; and a declared interval away from zero proves the quotient finite, which bounds them."""
    operands = (jnp.ones((4,), jnp.float32), jnp.zeros((4,), jnp.float32))
    closed = jax.make_jaxpr(fn)(*operands)
    region = terms.region(closed, declared)
    assert region.magnitudes.get(terms.key(region.outputs[0])) is None
    if not declared:
        bounded = terms.region(closed, {0: (-1.0, 1.0), 1: (1.0, 2.0)})
        power = bounded.magnitudes[terms.key(bounded.outputs[0])]
        corners = fn(jnp.array([-1., -1., 1., 1.]), jnp.array([1., 2., 1., 2.]))
        assert power is not None and jnp.all(jnp.abs(corners) <= 2.0 ** power)
