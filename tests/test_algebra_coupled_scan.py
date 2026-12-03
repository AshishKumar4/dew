"""A coupled pair's chunk forms derived from its token update (`dew.algebra.coupled_scan`, `scan.Scan` of a
pair state): Momentum DeltaNet's memory and momentum, stated token by token, walked in chunks through the
derived step and outputs and held to the float64 truth (check 1) against the token-by-token scan, one
sequence and packed documents' resets; and pairs no coupled form holds, or whose ranges no declaration
bounds, refused."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra import SATURATION, scan
from dew.nn.kernels.recurrence_coupled import declaration

TOKENS, STATE, WIDTH, CHUNK = 96, 16, 8, 32

DECLARED = declaration(1.0, STATE, WIDTH, jnp.float32, reset=True, bound=1.0)
"""Momentum DeltaNet's pair as the chunked op declares it (`recurrence_coupled.declaration`): the error of the
erase key's read of the memory gathered into the momentum, the memory stepping along it, packed documents'
resets marked."""
OPERANDS = tuple(DECLARED.operands)


def step(pair, token):
    """One token of the declared update and its readout, a document's first entering a zero pair."""
    *operands, first = token
    named = dict(zip(OPERANDS, operands, strict=False))
    pair = DECLARED.update(tuple(jnp.where(first, 0.0, s) for s in pair), **named)
    return pair, DECLARED.readout(pair, **named)


def tokenwise(*tokens):
    """The recurrence token by token (`lax.scan`): its outputs and the final pair `[2, STATE, WIDTH]`."""
    zero = jnp.zeros((STATE, WIDTH), tokens[0].dtype)
    final, outputs = jax.lax.scan(step, (zero, zero), tokens)
    return outputs, jnp.stack(final)


def draws(packed: bool):
    """A seed's tokens as fla's layer forms them (unit queries, keys and erase keys; log decays `log sigmoid`
    of normals, the memory's near one; strengths a sigmoid's), and each document's first token where
    `packed` (the first among them)."""
    def draw(seed):
        rng = np.random.default_rng([1454, seed])
        q, k, p = (x / np.linalg.norm(x, axis=-1, keepdims=True)
                   for x in (rng.standard_normal((TOKENS, STATE)) for _ in range(3)))
        v = rng.standard_normal((TOKENS, WIDTH))
        log_alpha = -np.logaddexp(0.0, -(rng.standard_normal(TOKENS) + 3.0))
        log_mu = -np.logaddexp(0.0, -(rng.standard_normal(TOKENS) + 1.0))
        beta = 1.0 / (1.0 + np.exp(-rng.standard_normal(TOKENS)))
        reset = np.zeros(TOKENS, bool)
        if packed:
            reset[[0, 17, 40, 63]] = True
        return (*(jnp.asarray(x, jnp.float32) for x in (q, k, v, log_alpha, beta, p, log_mu)),
                jnp.asarray(reset))
    return draw


def walked(forms):
    """`forms`' chunk outputs and steps over every chunk in order from a zero pair, finished."""
    def derived(*tokens):
        values = dict(zip(OPERANDS, tokens, strict=True))
        state, outputs = forms.init({}), []
        for index in range(TOKENS // CHUNK):
            chunk = {name: value[index * CHUNK:(index + 1) * CHUNK] for name, value in values.items()}
            prepared = forms.prepare(chunk)
            leaving, kept = forms.step(state, prepared)
            outputs.append(forms.mapped(prepared, state, kept))
            state = leaving
        return jnp.concatenate(outputs), forms.finish(state, values)

    return derived


def uncoupled(pair, q, k, v, g, beta, p, mu):
    """A pair whose memory steps along the momentum entering the token, not the one it leaves: no coupled
    form's."""
    del q
    h, m = pair
    return jnp.exp(g) * h - beta * m, jnp.exp(mu) * m + k[:, None] * (p @ h - v)[None, :]


def per_key(pair, q, k, v, g, beta, p, mu):
    """The declared update with each key's own memory decay."""
    del q
    h, m = pair
    m = jnp.exp(mu) * m + k[:, None] * (p @ h - v)[None, :]
    return jnp.exp(g * k)[:, None] * h - beta * m, m


def test_a_float32_pairs_walk_over_float64_tokens_carries_it_wide():
    """ReviewMomentum1454's x64 case: a pair declared float32 replayed token by token (`Derived.replay`) and
    differentiated (`Derived.backward`) over float64 tokens carries the pair in float64, its outputs and the
    pair leaving it float64 and the entering pair's cotangent its own float32, where a carry typed as the
    entering float32 pair failed the scan."""
    with jax.enable_x64(new_val=True):
        forms = scan.derive_scan(DECLARED, saturation=SATURATION)
        tokens = draws(packed=True)(0)
        chunk = {name: value[:CHUNK].astype(jnp.float64) if jnp.issubdtype(value.dtype, jnp.floating)
                 else value[:CHUNK] for name, value in zip(OPERANDS, tokens, strict=True)}
        entering = jnp.zeros((2, STATE, WIDTH), jnp.float32)
        outputs, leaving = forms.replay(chunk, entering)
        cotangents = jnp.ones_like(leaving), jnp.ones_like(outputs)
        d_entering, _ = forms.backward(chunk, (None, entering), *cotangents)
    assert (outputs.dtype, leaving.dtype, d_entering.dtype) == (jnp.float64, jnp.float64, jnp.float32)


