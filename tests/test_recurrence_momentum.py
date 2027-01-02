"""A coupled momentum on the chunked op and the decode step (`recurrence.Hooks.coupled` 'momentum', row 1454:
Momentum DeltaNet, fla's momentum_delta_rule): its output, final memory and momentum and every operand's
gradient on par with the recurrence a token at a time from float64 (check 1), one sequence and packed
documents, its erase key the keys' or its own, fp32 and bf16."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_recurrence_chunk import assert_packed_on_par, hosted, sigmoid, softplus, unit

from dew.nn.kernels import recurrence
from dew.nn.kernels.recurrence_chunk import Chunk, chunk

ROWS, LENGTH, HEADS, KEYS, VALUES, CHUNK = 2, 40, 2, 16, 8, 16
"""Two whole chunks of 16 tokens and a part one, keys wider than values."""
DOCUMENTS = ((0, 11, 30), (5, 17))
"""Each row's packed documents' first tokens: the first row's entering pair cut at its first token, the
second's read until its sixth."""
SEEDS = 16
"""Each site's declared seeds."""

TIED = recurrence.Hooks(decay='scalar', coupled='momentum', scale=KEYS ** -0.5)
UNTIED = recurrence.Hooks(decay='scalar', coupled='momentum', scale=KEYS ** -0.5,
                          erase='untied')


def tokenwise(query, key, value, log_decay, beta, momentum_decay, erase, state, starts=None):
    """The recurrence a token at a time as fla's reference states it (recurrent_momentum_delta_rule_ref),
    in at least fp32, a packed document's first token entering a zero pair: the output in the values' dtype
    and the final pair `[B, H, 2, Dk, Dv]`."""
    work = jnp.promote_types(jnp.result_type(query, key, value), jnp.float32)
    first = jnp.zeros(query.shape[:2], bool) if starts is None else jnp.asarray(starts)

    def one(pair, token):
        q, k, v, a, b, mu, p, fresh = token
        memory, momentum = (jnp.where(fresh[:, None, None, None], 0.0, x) for x in pair)
        error = jnp.einsum('bhk,bhkv->bhv', p, memory) - v
        momentum = jnp.exp(mu)[..., None, None] * momentum + k[..., :, None] * error[..., None, :]
        memory = jnp.exp(a)[..., None, None] * memory - b[..., None, None] * momentum
        return (memory, momentum), jnp.einsum('bhk,bhkv->bhv', q * q.shape[-1] ** -0.5, memory)

    steps = (*(jnp.moveaxis(jnp.asarray(x, work), 1, 0)
               for x in (query, key, value, log_decay, beta, momentum_decay, erase)), first.T)
    (memory, momentum), out = jax.lax.scan(one, (state[:, :, 0].astype(work), state[:, :, 1].astype(work)),
                                           steps)
    return jnp.moveaxis(out, 0, 1).astype(value.dtype), jnp.stack([memory, momentum], axis=2)


def chunked(hooks: recurrence.Hooks):
    """The chunked op under `hooks`, `tokenwise`'s operands, the erase keys its own where untied."""
    def run(query, key, value, log_decay, beta, momentum_decay, erase, state, starts=None):
        own = erase if hooks.erase == 'untied' else None
        return chunk(hooks, Chunk(query, key, value, log_decay=log_decay, beta=beta,
                                  momentum_decay=momentum_decay, erase_key=own, state=state, starts=starts),
                     chunk_size=CHUNK)
    return run


def tied(fn):
    """`fn` with the keys as the erase keys, an operand less."""
    def run(query, key, value, log_decay, beta, momentum_decay, state, starts=None):
        return fn(query, key, value, log_decay, beta, momentum_decay, key, state, starts=starts)
    return run


def momentum_draw(normal, rows: int, length: int, heads: int, keys: int, values: int) -> dict:
    """A draw's operands as fla's layer forms them, in float64 (`hosted` rounds them), from `normal(shape)`'s
    draws in turn: unit queries, keys and erase keys (`q`, `k`, `p`), values, the log decays `log sigmoid`
    of normals (the memory's `g` near one, the momentum's `mu` held at -2 or above, fla's `min_log_mu`), the
    write gate `beta` a sigmoid's, an entering pair `h0` `[B, H, 2, Dk, Dv]`, and the cotangents of the
    output and the final pair (`dy`, `dfinal`)."""
    gates = (rows, length, heads)
    q, k, p = (unit(normal((rows, length, heads, keys))) for _ in range(3))
    v = normal((rows, length, heads, values))
    g = -softplus(-(normal(gates) + 3.0))
    mu = np.maximum(-softplus(-(normal(gates) + 1.0)), -2.0)
    beta = sigmoid(normal(gates))
    h0 = normal((rows, heads, 2, keys, values))
    return {"q": q, "k": k, "v": v, "p": p, "g": g, "mu": mu, "beta": beta, "h0": h0, "dy": normal(v.shape),
            "dfinal": normal(h0.shape)}


def operands(dtype, untied: bool):
    """A seed's operands (`momentum_draw`), queries, keys, values and erase keys in `dtype` (`hosted`)."""
    def at(seed):
        drawn = momentum_draw(np.random.default_rng([1454, seed]).standard_normal, ROWS, LENGTH, HEADS, KEYS,
                              VALUES)
        keyed = (hosted(drawn[name], dtype) for name in ("q", "k", "v"))
        erase = (hosted(drawn["p"], dtype),) if untied else ()
        cotangent = (hosted(drawn["dy"], dtype), hosted(drawn["dfinal"]))
        return (*keyed, hosted(drawn["g"]), hosted(drawn["beta"]), hosted(drawn["mu"]), *erase,
                hosted(drawn["h0"]), cotangent)
    return at


@pytest.mark.parametrize(('untied', 'packed', 'dtype'), [
    (False, False, jnp.float32), (False, True, jnp.float32), (True, False, jnp.float32),
    (True, True, jnp.float32), (False, True, jnp.bfloat16)],
    ids=['one sequence', 'packed', 'own erase keys', 'own erase keys packed', 'packed bf16'])
def test_the_chunked_momentum_is_as_exact_as_the_recurrence_a_token_at_a_time(untied, packed, dtype):
    """The chunked op's output, final memory and momentum and the gradients of every operand and the
    entering pair on par with the recurrence a token at a time from float64 (check 1), the erase keys the
    keys or their own, one sequence and packed documents, each document's first token reading neither state
    before it."""
    dew, reference = chunked(UNTIED if untied else TIED), tokenwise
    if not untied:
        dew, reference = tied(dew), tied(reference)
    label = f"chunked momentum, {'own' if untied else 'tied'} erase keys, {jnp.dtype(dtype).name}"
    assert_packed_on_par(dew, reference, operands(dtype, untied), label, packed=packed, documents=DOCUMENTS,
                         length=LENGTH, seeds=SEEDS)


def pair(memory, momentum, keys: int = 2):
    """An entering pair `[1, 1, 2, keys, 1]` of a memory and a momentum along the first key."""
    entering = jnp.zeros((1, 1, 2, keys, 1), jnp.float32)
    return entering.at[:, :, 0, 0, 0].set(memory).at[:, :, 1, 0, 0].set(momentum)


def test_a_float32_pairs_walk_over_float64_tokens_carries_it_wide():
    """A float32 pair replayed and differentiated over float64 tokens (`recurrence_coupled.forms`' `replay`
    and `backward`) carries the pair in float64; its first token starting a document, no gradient reaches the
    pair entering it."""
    from dew.nn.kernels import recurrence_coupled
    from dew.nn.kernels.recurrence_forms import RESET, Transition

    rng = np.random.default_rng(1454)
    shapes = {"q": (CHUNK, KEYS), "k": (CHUNK, KEYS), "v": (CHUNK, VALUES), "g": (CHUNK,), "beta": (CHUNK,),
              "p": (CHUNK, KEYS), "mu": (CHUNK,)}
    with jax.enable_x64(new_val=True):
        chunk = {name: jnp.asarray(rng.standard_normal(shape) / (8 if name in "qkp" else 1), jnp.float64)
                 for name, shape in shapes.items()}
        chunk.update(g=-jnp.abs(chunk["g"]), mu=-jnp.abs(chunk["mu"]), beta=jax.nn.sigmoid(chunk["beta"]),
                     **{RESET: jnp.arange(CHUNK) % 7 == 0})
        walk = recurrence_coupled.forms(Transition.of(chunk, delta=True, scale=1.0))
        entering = jnp.zeros((2, KEYS, VALUES), jnp.float32)
        outputs, leaving = walk.replay(chunk, entering)
        d_entering, _ = walk.backward(chunk, entering, jnp.ones_like(leaving), jnp.ones_like(outputs))
    assert (outputs.dtype, leaving.dtype, d_entering.dtype) == (jnp.float64, jnp.float64, jnp.float32)
    np.testing.assert_array_equal(d_entering, np.zeros(entering.shape, np.float32))
