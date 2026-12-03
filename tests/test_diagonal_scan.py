"""A diagonal linear recurrence (`dew.nn.kernels.diagonal_scan`: HGRN's, fla's `chunk_hgrn`),
`h_t = exp(g_t) h_{t-1} + x_t` a channel, held to the token recurrence on the portable math and on the
template's kernels (`templates.recurrence.diagonal`, interpreted off a GPU) (row 1453)."""

import jax
import jax.numpy as jnp
import numpy as np
from generation_support import interprets

from dew.nn.kernels import diagonal_scan, generation

ROWS, CHANNELS = 2, 256

INTERPRETED = interprets()

ROUTES = {"portable": "xla", "kernels": "mosaic_gpu"}


def token_by_token(x, g, state, starts):
    """The recurrence a token at a time, as fla's naive HGRN writes it (fla/ops/hgrn/naive.py): each
    token's state `exp(g_t) h_{t-1} + x_t` its output, the last the final state; a document's first token
    (`starts`) its own write alone."""
    def step(h, token):
        x_t, g_t, first = token
        h = jnp.where(first[:, None], x_t, jnp.exp(g_t) * h + x_t)
        return h, h

    final, out = jax.lax.scan(step, state, (jnp.moveaxis(x, 1, 0), jnp.moveaxis(g, 1, 0), starts.T))
    return jnp.moveaxis(out, 0, 1), final


def differentiated(fn):
    """`fn(x, g, state, starts)` as `run(x, g, state, starts, cotangents)`, which returns its output and final
    state and the gradients of `x`, `g` and `state` under the cotangents (`starts` is no input of a
    gradient)."""
    def run(x, g, state, starts, cotangents):
        out, pull = jax.vjp(lambda x, g, state: fn(x, g, state, starts), x, g, state)
        return out, *pull(cotangents)

    return run


def routed(route: str):
    """`diagonal_scan` on `route`'s kernel, the kernels interpreted off a GPU at an H100's facts
    (`generation.assumed`'s `interpreted`: 64 tokens a span)."""
    def scan(x, g, state, starts):
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
              generation.chosen(diagonal_scan=ROUTES[route])):
            return diagonal_scan(x, g, state, starts=starts)

    return scan


def stepped(x, g, state, starts):
    """The token recurrence at the call's dtype: fp32 states, the outputs rounded to `x`'s dtype."""
    out, final = token_by_token(x.astype(jnp.float32), g, state, starts)
    return out.astype(x.dtype), final


def draws(length: int, dtype, packed: bool):
    """A seed's inputs, their outputs' cotangents last (`differentiated`'s): writes normal in `dtype`, log
    forget gates `log sigmoid(n + 2)` (HGRN's forget gate a sigmoid, most near one), a state entering,
    fp32, and each row's documents' first tokens, a row's first among them where `packed`."""
    def draw(seed):
        rng = np.random.default_rng([1453, seed, length])
        x = rng.standard_normal((ROWS, length, CHANNELS))
        g = -np.logaddexp(0.0, -(rng.standard_normal((ROWS, length, CHANNELS)) + 2.0))
        state = rng.standard_normal((ROWS, CHANNELS))
        starts = np.zeros((ROWS, length), bool)
        if packed:
            starts[:, 0] = [True, False]
            starts[:, rng.integers(1, length, size=3)] = True
        cotangents = (rng.standard_normal(x.shape).astype(dtype),
                      rng.standard_normal(state.shape).astype(np.float32))
        return x.astype(dtype), g.astype(np.float32), state.astype(np.float32), starts, cotangents
    return draw


GATES = {"-2 over a span": [-2.0] * 64, "-44 then -64": [-44.0, -64.0], "-0.5 then -87.25": [-0.5, -87.25]}
"""The first span's log decays of each span-underflow case: their sum below float32's normal exponents, a
state of 2^100 through them normal."""


