"""The chunked op's compositions with an auxiliary scan (`dew.nn.kernels.slots`): LightNet's and gated slot
attention's (GSA's, and ABC's where the slots' decay is their own running normalizer, the additive gate's),
forward and backward on par from float64 with fla-core's recorded at each site (check 1), the truth their
recurrences a token at a time as fla's naive references write them (fla/ops/gsa/naive.py,
fla/ops/abc/naive.py and fla/ops/lightnet at 413ad2c)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import slots_sites
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording
from slots_sites import KEYS

from dew.nn.kernels import slots


def _logcumsumexp(x, entering):
    """`additive_gate`'s running normalizer a token at a time, from `entering`."""
    def step(z, x_t):
        z = jnp.logaddexp(z, x_t)
        return z, z

    final, zs = jax.lax.scan(step, entering, jnp.moveaxis(x, 1, 0))
    return jnp.moveaxis(zs, 0, 1), final


def _gate(x, rounded=None):
    """fla's additive gate a token at a time: the weights `exp(x - z)` (rounded to `rounded` where given, as
    fla's gate stores them in its input's dtype, gsa/gate.py) and the log decays `z_{t-1} - z_t`, zero at a
    row's first token."""
    z, _ = _logcumsumexp(x, jnp.full(x[:, 0].shape, -jnp.inf, x.dtype))
    before = jnp.concatenate([z[:, :1], z[:, :-1]], axis=1)
    return _round(jnp.exp(x - z), rounded), before - z


def _round(x, rounded):
    """`x` rounded to `rounded` and back, or as it is where None."""
    return x if rounded is None else x.astype(rounded).astype(x.dtype)


def _recurrence(query, key, value, log_decay, along: str, scale, state):
    """`S_t = D_t S_{t-1} + k_t v_t^T`, read `scale q_t^T S_t`, a token at a time: `D_t` the decay along the
    keys (`along` 'keys') or along the values ('values')."""
    def step(memory, token):
        q, k, v, g = token
        decay = jnp.exp(g)
        memory = memory * (decay[..., :, None] if along == 'keys' else decay[..., None, :])
        memory = memory + k[..., :, None] * v[..., None, :]
        return memory, jnp.einsum('bhk,bhkv->bhv', q * scale, memory)

    tokens = tuple(jnp.moveaxis(x, 1, 0) for x in (query, key, value, log_decay))
    final, out = jax.lax.scan(step, state, tokens)
    return jnp.moveaxis(out, 0, 1), final


def lightnet_by_token(q, k, v, state, rounded=None):
    """LightNet's recurrence a token at a time (`slots.lightnet`'s), its keys' weights rounded to `rounded`
    where given (`_gate`)."""
    weights, log_decay = _gate(k, rounded)
    return _recurrence(q, weights, v, log_decay, 'keys', KEYS ** -0.5, state)


def slots_by_token(q, k, v, s, keys_memory, values_memory, g=None, rounded=None):
    """Gated slot attention a token at a time (fla's `naive_recurrent_gsa`; ABC's where `g` is None), the
    slots' weights and the softmax read rounded to `rounded` where given (as fla's chunked forms store
    them)."""
    if g is None:
        s, g = _gate(s, rounded)
    read, keys_final = _recurrence(q, k, s, g, 'values', KEYS ** -0.5, keys_memory)
    weights = _round(jax.nn.softmax(read, axis=-1), rounded)
    out, values_final = _recurrence(weights, s, v, g, 'keys', 1.0, values_memory)
    return out, (keys_final, values_final)


@pytest.mark.parametrize('site', sorted(slots_sites.sites()))
def test_the_slots_are_as_exact_as_fla(site):
    """LightNet's, GSA's and ABC's forms (`slots.lightnet`, `slots.slot_attention`): their outputs, final
    memories and every operand's gradient under the drawn cotangents on par from float64 with fla-core 0.6.0's
    `chunk_lightnet` and `chunk_gsa` recorded at the site's declared seeds (tests/fixtures/fla/
    slots_seeded.npz, row 6127), the truth their recurrences a token at a time in float64, which the recorder
    held to fla's own references at every seed (tools/fla_slots_reference.py)."""
    form = slots_sites.sites()[site].form
    rule = slots.lightnet if form == "lightnet" else slots.slot_attention
    seeds = declared_seeds(slots_sites.RECORDED)[site]
    draw, reference, truth = indexed_recording(
        recording(slots_sites.RECORDED), site, seeds, inputs_of=slots_sites.sites()[site].arrays,
        leaves=slots_sites.LEAVES[form],
        truth_fn=jax.jit(lambda arrays: slots_sites.ruled(slots_sites.by_token(form), form, arrays)))

    def run(index, arrays):
        del index
        return slots_sites.ruled(rule, form, arrays)

    assert_as_exact(run, as_given(reference), draw, f"{site} against fla", seeds=seeds,
                    truth_fn=as_given(truth))


def test_the_additive_gate_carries_a_nan_write_on():
    """Unseeded writes `[NaN, 0]`: the NaN is no absent write (only `-inf` is), so the second token's weight
    and the normalizer returned are NaN, not a fresh start's one and a finite carry (its combine took a NaN
    largest for an empty prefix)."""
    x = jnp.asarray([[[np.nan], [0.0]]], jnp.float32)
    weights, _, (largest, mass) = slots.additive_gate(x)
    assert np.isnan(np.asarray(weights)[0, 1, 0])
    assert np.isnan(np.asarray(largest)[0, 0]) or np.isnan(np.asarray(mass)[0, 0])
