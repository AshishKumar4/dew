"""Dew's algebra (`dew.algebra`, docs/design/algebra.md): a jaxpr held as an e-graph, its rules applied, and
the cheapest form under the cost model extracted. Every rule is held to its own left side (check 1), and an
extraction to one output for one input in any process."""

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew import _keys, algebra


def test_each_rule_holds_its_right_side_to_its_left_side():
    """Every registered rule's right side is on par with its left side against the float64 truth (check 1),
    as its set states its instances (`algebra.rules.instances`): over its drawn operands, and over its
    adversarial families where its set is `exact` or `bounded`; a `reorders` right side is finite and zero
    there wherever its left side is."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        rounding = algebra.rules.qualified()[name.split(": ", 1)[0]].rounding
        written, made = jax.jit(left), jax.jit(right)
        for family, drawn in {"drawn": draw, **draw.adversarial()}.items():
            if family == "drawn" or rounding != "reorders":
                assert_as_exact(made, written, drawn, f"{name}, {family}", seeds=16)
                continue
            for seed in range(4):
                operands = drawn(seed)
                reference, value = np.asarray(written(*operands)), np.asarray(made(*operands))
                assert np.isfinite(value[np.isfinite(reference)]).all(), (name, family, seed)
                assert not value[reference == 0].any(), (name, family, seed)


def test_each_rewrites_right_side_holds_check_2():
    """Each registered rewrite's right side holds check 2 on its first draws, one operation at a time."""
    from certified import assert_certified

    for name, (_, right, draw) in algebra.rules.instances().items():
        def rows(seed, draw=draw):
            return tuple(operand[:8] if operand.ndim else operand for operand in draw(seed))
        assert_certified(right, rows, name, seeds=2)


def test_a_programs_portable_description_resolves_each_shared_body_once():
    """A program calling one jitted program twice at each of six levels, its innermost a host callback (an
    identity-only parameter, which `_keys.opaque` asks its resolver to name, as a hooked kernel's key does):
    its portable description asks for the callback once, every level sharing the body that holds it, where
    stating a body at each call of it asked 2^6 times; another callback gives another description."""
    def described(callback):
        level = jax.jit(lambda x: jax.pure_callback(callback, jax.ShapeDtypeStruct((), jnp.float32), x))
        for _ in range(6):
            level = jax.jit(lambda x, inner=level: inner(inner(x)))
        asked = []
        description = _keys.opaque(_keys.parameter_key(jax.make_jaxpr(level)(jnp.float32(1.0))),
                                   resolve=lambda value: asked.append(value) or str(value))
        return description, sum(value is callback for value in asked)

    (sine, asked), (cosine, _) = described(np.sin), described(np.cos)
    assert asked == 1, asked
    assert sine != cosine
