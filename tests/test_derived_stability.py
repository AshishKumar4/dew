"""The derived forms' stability (docs/design/testing.md, a template's stability suite): the recurrence's
derived chunk at its decays' edges both ways (none, every token vanishing, a live decay then a vanishing one,
the reverse), each through its value, its gradient and its gradient's tangent (every order the derived forms
hold); the template suite's every site and regime is the portable route's own suite's
(`test_recurrence_stability`, the plain-JAX mainloop's). A drawn input's check 1 is each derived form's own
suite's (tests/test_recurrence_chunk.py, tests/test_recurrence_forms.py); the families here are adversarial,
where the fast class owes finiteness and exact zeros (docs/design/testing.md)."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_recurrence_stability as recurrence_suite
from reference_error import widened
from test_recurrence_chunk import chunk_on, token_by_token

from dew.nn.kernels import generation


@contextlib.contextmanager
def derived(forms: str = "fast"):
    """Within the block, the run's `forms` (the fast ones, or the accurate ones: natural logits, the anchor's
    split, the keyed sums) with the template's walks the derived ones."""
    numerics = dataclasses.replace(generation.numerics(), forms=forms)
    with generation.run_precision(numerics):
        yield


DECAY_EDGES = {"no decay": [0.0] * 4, "every token vanishing": [-(2.0 ** 127)] * 4,
               "live then vanishing": [-100.0, -(2.0 ** 127), -1.0, -(2.0 ** 127)],
               "vanishing then live": [-(2.0 ** 127), -(2.0 ** 70), -1.0, -0.5]}
"""Each token's log decay at the edges the derived decays' prefix met (a whole chunk's pattern repeated)."""


@pytest.mark.parametrize("name", list(recurrence_suite.SITES))
def test_the_derived_chunk_holds_every_order_at_the_decays_edges(name):
    """The derived chunk across every decay edge in `DECAY_EDGES`: its output and final memory, their
    gradient along the log decays and that gradient's tangent, compiled once per site and finite wherever the
    token-by-token recurrence's are."""
    hooks = recurrence_suite.SITES[name]
    (base_operands,) = recurrence_suite.stressed(hooks, "the decay bound", 0)
    tokens = base_operands.value.shape[1]
    if hooks.rated:
        # A rated decay's dt, the target over its rate, scales its writes too: each head's rate scaled by a
        # power of two, which rounds no decay, so a vanishing decay's writes stay in fp32's range (at the
        # draws' rates its float64 output was near 1e39), and its values by another, so the cotangent of dt
        # times its rate (`log_gates`' pullback, before the fixture divides it back) does too (-6.2e38 at the
        # token after a vanishing one, its composed gradient 1.2e24).
        base_operands = dataclasses.replace(base_operands, rate=base_operands.rate * 2.0 ** 48,
                                            value=base_operands.value * 2.0 ** -16)

    def compiled_orders(fn):
        @jax.jit
        def run(given, decays):
            def total(at):
                out, memory = fn(recurrence_suite._formed(given, hooks, at))
                return jnp.sum(out) + jnp.sum(memory)

            value, gradient = jax.value_and_grad(total)(decays)
            _, tangent = jax.jvp(jax.grad(total), (decays,), (jnp.ones_like(decays),))
            return value, gradient, tangent

        return run

    exact_run = compiled_orders(functools.partial(token_by_token, hooks))
    mine_run = compiled_orders(functools.partial(chunk_on, "xla", hooks, chunk_size=recurrence_suite.CHUNK))

    for edge, decay_pattern in DECAY_EDGES.items():
        pattern = jnp.resize(jnp.asarray(decay_pattern, jnp.float32), (tokens,))
        target = jnp.broadcast_to(pattern[None, :, None], base_operands.value.shape[:3])
        operands = recurrence_suite._formed(base_operands, hooks, target)
        with jax.enable_x64(new_val=True):
            exact = exact_run(*widened((operands, target)))
        with derived():
            mine = mine_run(operands, target)
        for leaf, ours, theirs in zip(("value", "gradient", "tangent"), mine, exact, strict=True):
            # Finite where float64's fits in float32: values past fp32's range overflow as required.
            with np.errstate(over="ignore"):
                finite = np.isfinite(np.asarray(theirs).astype(np.float32))
            assert np.isfinite(np.asarray(ours))[finite].all(), f"{name} {edge} {leaf}"


