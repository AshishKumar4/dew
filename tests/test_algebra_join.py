"""The derivation joined to the engine (docs/design/algebra.md §6.9): attention's walk derived in one e-graph
with the engine's rule sets (`dew.algebra.derive`), and a recurrence's chunks through forms whose math the
engine rewrote before evaluating (`dew.algebra.forms.rewritten`), each held to the float64 truth (check 1) as
the derived forms are (tests/test_algebra_derive.py, tests/test_algebra_scan.py), in the fast class and the
accurate one."""

import jax
import jax.numpy as jnp
import test_algebra_derive as walks
from reference_error import assert_as_exact

from dew import algebra
from dew.algebra import derive
from dew.nn.kernels.templates import report


def row_scaled_attention(q, k, v, rows, keys):
    """Softmax of a contraction with a bounded scale along its kept query axis."""
    del keys
    scale = jnp.tanh(rows.astype(q.dtype)) * 0.125
    scores = (jnp.tanh(q) * scale[:, None]) @ jnp.tanh(k).T
    weights = jnp.exp(scores - jnp.max(scores, axis=-1, keepdims=True))
    return (weights @ v) / jnp.sum(weights, axis=-1)[:, None]


def test_the_engine_rewrites_a_derived_walk_and_it_computes_the_declared_function():
    """The bounded row-scaled contraction admits a linear rewrite inside the softmax walk.

    The numerical gate compares the actual derived walk with the written whole-operand function
    against independent wide arithmetic.
    """
    derived = derive.derive(walks.declared(row_scaled_attention), accurate=False,
                            saturation=algebra.SATURATION)
    q, k, v = walks.draw(0)
    with report.refusals():
        jax.make_jaxpr(walks.walked_whole(derived))(q, k, v)
        fired = [made.fired for made in report.rewrites()]
    assert any(counts.get("linear", 0) > 0 for counts in fired), fired
    assert_as_exact(jax.jit(walks.walked_whole(derived)), jax.jit(walks.whole(row_scaled_attention)),
                    walks.draw, "row-scaled contraction rewritten", seeds=8)
