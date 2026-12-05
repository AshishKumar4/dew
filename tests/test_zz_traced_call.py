"""Scratch probe: the fork patch's `Traced.call` body, against the fork test's assertions, and those
assertions against the public `Traced.__call__` (red expected)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels.options import _traced_call


def _check(call):
    x = jnp.arange(3, dtype=jnp.float32)

    def f(y, n, *, z):
        return y * x * n + z

    traced = jax.jit(f, static_argnums=1).trace(jnp.ones(3), 2, z=jnp.float32(1.))
    np.testing.assert_allclose(call(traced, jnp.ones(3), z=jnp.float32(1.)), np.array([1., 3., 5.], np.float32))
    outer = jax.make_jaxpr(lambda y: call(traced, y, z=jnp.float32(1.)))(jnp.ones(3))
    eqn, = (e for e in outer.eqns if e.primitive.name == "jit")
    assert eqn.params["jaxpr"] is traced.jaxpr
    assert eqn.params["name"] == "f"
    assert len(eqn.invars) == 1 + traced._num_consts + 1
    print("consts", traced._num_consts)


def test_patch_body():
    _check(_traced_call)


def test_public_call_fails_the_assertions():
    with pytest.raises(Exception) as caught:
        _check(lambda traced, *a, **k: traced(*a, **k))
    print("public __call__:", type(caught.value).__name__, str(caught.value)[:300])
