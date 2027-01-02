"""A program's structural keys (`rime.canonical_parameter_key`, `dew._stated`): a parameter's key, a body's
digest across processes, and identity of live captured arrays beside bit-exact host constants."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime as _rime

from dew import _keys, _stated

_DOMAIN = "dew.test.program_keys.v1"


def _same_program(first, other) -> bool:
    """Whether two closed programs share identical canonical digest and identical opaque object identities
    under `own=False` (live device arrays keyed by identity without D2H)."""
    d1, o1 = _rime.canonical_parameter_key(first, domain=_DOMAIN, own=False)
    d2, o2 = _rime.canonical_parameter_key(other, domain=_DOMAIN, own=False)
    return d1 == d2 and len(o1) == len(o2) and all(a is b for a, b in zip(o1, o2, strict=True))


def test_closed_programs_distinguish_captured_constant_bits_and_refuse_device_arrays_in_statements():
    """Two traces of a body whose nested program captures equal host constants key alike in Rime, and one
    capturing another constant's bits (a negative zero for a zero) keys apart; `_stated.stated` states host
    constants alike and refuses a nested program capturing a live device `jax.Array` without D2H."""
    x = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8)

    def nested(constant):
        return jax.make_jaxpr(lambda y: jax.jit(lambda z: z + constant)(y))(x)

    zeros = np.zeros((4, 8), np.float32)
    neg_zeros = np.full((4, 8), -0.0, np.float32)
    assert _same_program(nested(zeros), nested(np.zeros((4, 8), np.float32)))
    assert not _same_program(nested(zeros), nested(neg_zeros))
    assert _stated.stated(nested(zeros), "host zeros") == _stated.stated(
        nested(np.zeros((4, 8), np.float32)), "host zeros")
    assert _stated.stated(nested(zeros), "host zeros") != _stated.stated(nested(neg_zeros), "host -0.0")
    live = jnp.zeros((4, 8), jnp.float32)
    other_live = jnp.zeros((4, 8), jnp.float32)
    assert _same_program(nested(live), nested(live))
    assert not _same_program(nested(live), nested(other_live))
    # `_keys.parameters_key` also enforces `own=False`: equal-valued distinct device captures key apart.
    prim = nested(live).jaxpr.eqns[0].primitive
    assert _keys.parameters_key(prim, {"body": nested(live)}) == _keys.parameters_key(
        prim, {"body": nested(live)})
    assert _keys.parameters_key(prim, {"body": nested(live)}) != _keys.parameters_key(
        prim, {"body": nested(other_live)})
    with pytest.raises(_stated.Unestablished):
        _stated.stated(nested(live), "device array")
