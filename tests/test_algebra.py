"""A traced program's portable description (`dew._keys.opaque` of its parameters' key), one for one program
in any process, each body it shares stated once."""

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime


def test_a_programs_portable_description_resolves_each_shared_body_once():
    """A program calling one jitted program twice at each of six levels, its innermost a host callback (an
    identity-only parameter, which `rime.canonical_parameter_key` asks its resolver to name, as a hooked
    kernel's key does): its portable description asks for the callback once, every level sharing the body
    that holds it, where stating a body at each call of it asked 2^6 times; another callback gives another
    description."""
    def described(callback):
        level = jax.jit(lambda x: jax.pure_callback(callback, jax.ShapeDtypeStruct((), jnp.float32), x))
        for _ in range(6):
            level = jax.jit(lambda x, inner=level: inner(inner(x)))
        asked = []
        description, opaques = _rime.canonical_parameter_key(
            jax.make_jaxpr(level)(jnp.float32(1.0)),
            domain="dew.test.algebra.v1",
            resolve=lambda value: asked.append(value) or str(value),
        )
        assert not opaques
        return description, sum(value is callback for value in asked)

    (sine, asked), (cosine, _) = described(np.sin), described(np.cos)
    assert asked == 1, asked
    assert sine != cosine
