"""The chunked op's compositions with an auxiliary scan (`dew.nn.kernels.slots`): LightNet's and gated slot
attention's (GSA's, and ABC's where the slots' decay is their own running normalizer), each on par from
float64 with its recurrence a token at a time at the call's dtype (check 1), as fla's naive references
write them (fla/ops/gsa/naive.py, fla/ops/abc/naive.py and fla/ops/lightnet at 413ad2c)."""

import jax
import jax.numpy as jnp
import numpy as np

ROWS, LENGTH, HEADS, KEYS, SLOTS, VALUES = 2, 80, 2, 32, 16, 16
"""A chunk of the op's 64 tokens and a part one, over two rows and two heads."""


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


def differentiated(fn, count: int):
    """`fn` as `run(*operands, cotangents)`: its outputs and the gradients of its first `count` operands."""
    def run(*given):
        *operands, cotangents = given
        found, pull = jax.vjp(lambda *diff: fn(*diff, *operands[count:]), *operands[:count])
        return found, *pull(cotangents)

    return run


def _draws(dtype, *, form: str):
    """A seed's operands (unit-scale queries, keys and values in `dtype`; slots' writes normal and their log
    decays `log sigmoid(n + 2)` in fp32, GSA's; memories entering) and its outputs' cotangents last."""
    def draw(seed):
        rng = np.random.default_rng([6127, seed, len(form)])

        def normal(*shape, scale=1.0):
            return rng.standard_normal(shape) * scale

        q, k = (normal(ROWS, LENGTH, HEADS, KEYS, scale=KEYS ** -0.5) for _ in range(2))
        v = normal(ROWS, LENGTH, HEADS, VALUES)
        cast = (q.astype(dtype), k.astype(dtype), v.astype(dtype))
        if form == 'lightnet':
            state = normal(ROWS, HEADS, KEYS, VALUES).astype(np.float32)
            return (*cast, state, (normal(*v.shape).astype(dtype), normal(*state.shape).astype(np.float32)))
        s = normal(ROWS, LENGTH, HEADS, SLOTS).astype(dtype)
        g = (-np.logaddexp(0.0, -(normal(ROWS, LENGTH, HEADS, SLOTS) + 2.0))).astype(np.float32)
        memories = (normal(ROWS, HEADS, KEYS, SLOTS).astype(np.float32),
                    normal(ROWS, HEADS, SLOTS, VALUES).astype(np.float32))
        cotangents = (normal(*v.shape).astype(dtype),
                      tuple(normal(*m.shape).astype(np.float32) for m in memories))
        return (*cast, s, *memories, *((g,) if form == 'gsa' else ()), cotangents)
    return draw


def _equal(found, expected) -> bool:
    """Whether two trees' leaves are equal bit for bit (a normalizer's pair among them)."""
    pairs = zip(jax.tree.leaves(found), jax.tree.leaves(expected), strict=True)
    return all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in pairs)


NONE = (-jnp.inf, 0.0)
"""A normalizer of no writes (`additive_gate`'s pair)."""


def _split(rule, operands: tuple, at: int):
    """`rule`'s reads of `operands` (time on axis 1) in two calls, split at token `at`, the second entering
    the state the first returns."""
    first, state = rule(*(x[:, :at] for x in operands))
    second, _ = rule(*(x[:, at:] for x in operands), state=state)
    return jnp.concatenate([first, second], axis=1)


