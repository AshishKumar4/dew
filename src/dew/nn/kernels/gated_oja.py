"""Oja's rule with a gate a value dimension (fla's gated_oja_rule): the chunked recurrence's own form of it
(`recurrence_chunk.chunk` under `recurrence.Hooks.erase` 'values') and its token oracle as fla states it."""

import jax
import jax.numpy as jnp

from dew.nn.precision import accurate_exp, at_least_fp32

from . import recurrence
from .recurrence_chunk import Chunk, chunk


def chunk_gated_oja_rule(query, key, value, gv, beta, state=None, starts=None, *, scale: float | None = None,
                         chunk_size: int = recurrence.CHUNK_SIZE, dtype=None):
    """Oja's rule with a gate a value dimension (fla's `chunk_gated_oja_rule`, fla/ops/gated_oja_rule, its
    `beta` a head's): each value head's memory `h` `[Dk, Dv]` decayed along its values, its values erased
    from it and written, `h = h D (I - beta v v^T) + beta k v^T` with `D = diag(exp(gv))`, each token read
    `scale q^T h` (`scale` `Dk^-1/2` where None). `query` and `key` `[B, S, Hk, Dk]`, `value` and `gv` `[B, S,
    Hv, Dv]`, `beta` `[B, S, Hv]`; `state` `[B, Hv, Dk, Dv]` the memory entering (zero where None), `starts`
    `[B, S]` each packed document's first token, which enters a zero memory. Returns `(output [B, S, Hv, Dv]
    in dtype (the operands' where None), final memory [B, Hv, Dk, Dv] in at least fp32)`.

    The chunked op's own (`chunk` under `recurrence.Hooks.erase` 'values', row 9028): on the transposed
    memory `h^T` the delta rule of keys `v`, values `beta k` and a decay a key dimension `gv`, read along its
    values, the delta rule's chunk forms read along their values (`recurrence_forms.Transition.values_read`),
    walked as its portable math walks them, their derivative the token update replayed a chunk at a time."""
    width = key.shape[-1]
    hooks = recurrence.Hooks(decay='vector', erase='values', scale=width ** -0.5 if scale is None else scale)
    return chunk(hooks, Chunk(query, key, value, log_decay=gv, beta=beta, state=state, starts=starts),
                 chunk_size=chunk_size, dtype=dtype)


def recurrent_gated_oja_rule(query, key, value, gv, beta, state=None, *, starts=None,
                             scale: float | None = None):
    """`chunk_gated_oja_rule`'s rule a token at a time as fla's reference states it
    (tests/ops/test_oja.py `recurrent_oja_ref`): the memory decayed along its values, `k' = k - h v` erased
    from it, `h += k' (beta v)^T`, read `scale q^T h`, in at least fp32 (float64 where the operands are);
    operands and results as `chunk_gated_oja_rule`'s."""
    dtype = jnp.result_type(query, key, value)
    work = at_least_fp32(dtype)
    group = value.shape[2] // key.shape[2]
    query, key, value, gv, beta = (x.astype(work) for x in (query, key, value, gv, beta))
    query, key = (jnp.repeat(x, group, axis=2) for x in (query, key))
    query = query * (key.shape[-1] ** -0.5 if scale is None else scale)

    def one_token(h, step):
        h = jnp.where(step['start'][:, None, None, None], 0.0, h) * accurate_exp(step['g'])[:, :, None, :]
        erased = step['k'] - jnp.einsum('bhkv,bhv->bhk', h, step['v'])
        h = h + erased[..., :, None] * (step['beta'][..., None] * step['v'])[..., None, :]
        return h, jnp.einsum('bhk,bhkv->bhv', step['q'], h)

    if state is None:
        state = jnp.zeros((*value.shape[:1], value.shape[2], key.shape[-1], value.shape[-1]), work)
    starts = jnp.zeros(query.shape[:2], bool) if starts is None else jnp.asarray(starts, bool)
    state, out = jax.lax.scan(
        one_token, state.astype(work),
        {name: jnp.moveaxis(x, 1, 0) for name, x in
         (('q', query), ('k', key), ('v', value), ('g', gv), ('beta', beta), ('start', starts))})
    return jnp.moveaxis(out, 0, 1).astype(dtype), state
