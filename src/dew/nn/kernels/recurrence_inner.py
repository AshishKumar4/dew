"""A memory learned at test time a mini-batch at a time (`recurrence.Hooks.inner`;
docs/design/kernel-templates.md, Table 3's C class): the chunked op's form (`recurrence_chunk.chunk`'s, after
its prologue) on the portable math, its order the memory's general path's (`dew.nn.memory`'s chunk), each step
taken as the token recurrence takes it so no query meets a key.

TTT-Linear (`recurrence.TTT`, row 1448), as Dew's in-context memory computes it
(`dew.nn.memory.InContextMemory`, a `ResidualMemory` whose norm is slow, on the l2 objective): a memory `W`
`[D, D]` and its bias `b` `[D]` learned at test time, a mini-batch of `TTT.mini_batch` tokens at a time,
each mini-batch's inner gradients `u_s` taken at the memory entering it (`titans.inner_gradient`, the
LayerNorm reconstruction loss's, `|k + (LN(k W + b) w + c) - v|^2`), each token stepping the memory by its own
gradient at its own learning rate (the write gate `beta`) and reading the memory its step leaves through the
residual (`titans.read_out`),

    W_t = W_0 - sum_{s <= t} eta_s k_s^T u_s,    b_t = b_0 - sum_{s <= t} eta_s u_s,
    o_t = q_t + (LN(q_t W_t + b_t) w + c),

`q` scaled by the op's scale, the state `[B, Hv, Dk + 1, Dv]` the memory's rows then its bias's. fla's
reference (`chunk_ttt_linear_ref`, fla/ops/ttt/naive.py) rates a token's whole prefix by the reading token's
rate and reads `Z + LN(Z)` around its readout: the TTT paper's residual is the query's (Sec 2.7), as Dew's
memory's. A mini-batch's gradients at once, then its steps, each rated step one exact product rounded once
(`aligned_sum`), the rate meeting its key and update before they multiply (keys of 2^70 and updates of 2^69
under a rate of 2^-20 write 2^119: train 1470's review), their prefix sums at once, grouped as the in-context
memory's general path groups a chunk's (one associative scan), each token reading the entering state plus its
prefix. A partial last mini-batch's absent tokens write nothing, their readouts zero before the LayerNorm
sees them. Two range corners of this order are open (row 14200): the grouped prefix adds two adjacent bias
steps of 2^127 to infinity where a serial prefix stays finite, and the norm's folded order forms a cotangent
of 2^110 times a centered 2^32 before its quotient."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dew.nn.aligned import aligned_sum
from dew.nn.residuals import memory_chunks
from dew.nn.sharding import whole_along

from . import recurrence
from .titans import assembled, mini_batches, prepared_operands, read_out, real_gradients


def checked(given: dict, operands) -> None:
    """Its operands as the chunked op reads them (`given`, `recurrence_chunk._read_checked`'s), each of its
    own shape: its queries and keys as its values, each head's own (none grouped) and of one width `D` (each
    the residual of the inner loss's or the output's sum), its learning rate `[B, S, H]`, its affine `[H,
    D]`, its token mask `[B, S]` and its state `[B, H, D + 1, D]` (the memory's rows then the bias's), where
    given."""
    value, state, valid = given['value'], operands.state, operands.valid
    if value.ndim != 4:
        raise ValueError(f"a memory learned a mini-batch at a time reads values [B, S, H, D], not "
                         f"{value.shape}")
    rows, tokens, heads, width = value.shape
    affine, state_shape = (heads, width), (rows, heads, width + 1, width)
    wanted = {'query': value.shape, 'key': value.shape, 'beta': (rows, tokens, heads), 'inner_scale': affine,
              'inner_bias': affine, 'state': state_shape, 'valid': (rows, tokens)}
    shapes = {name: given[name].shape for name in ('query', 'key', 'beta', 'inner_scale', 'inner_bias')}
    shapes |= {name: x.shape for name, x in (('state', state), ('valid', valid)) if x is not None}
    wrong = {name: shape for name, shape in shapes.items() if shape != wanted[name]}
    if wrong:
        raise ValueError(f"a memory learned a mini-batch at a time reads queries, keys and values [B, S, H, "
                         f"D], a rate [B, S, H], an affine [H, D], a mask [B, S] and a state [B, H, D + 1, "
                         f"D]: not {wrong}")


def chunked(inner: recurrence.TTT, given: dict, operands, *, scale, dtype=None):
    """A memory learned a mini-batch at a time (`inner`, `recurrence.Hooks.inner`, `recurrence_chunk.chunk`'s)
    from its operands as the op reads them (`given`: its queries, keys and values `[B, S, H, D]`, its learning
    rate a token `beta`, the op's write gate, and its LayerNorm affine `inner_scale` and `inner_bias` `[H,
    D]`), the queries times `scale`: `(output [B, S, H, D] in dtype, the operands' where None, final state [B,
    H, D + 1, D])`, the state in `at_least_fp32` of the operands' dtype, which every step computes in. A token
    `operands.valid` marks absent is none: its operands zero before any product, its readout zero, the state
    as it was, masked here alone (`titans.prepared_operands`). Its mini-batches are the sequence's: no packed
    documents, which a document starting within one would split, nor a forked call's table."""
    if operands.starts is not None or operands.loads is not None:
        raise ValueError("a memory learned a mini-batch at a time walks one document a row: its mini-batches "
                         "are the sequence's, which a packed document's start would split")
    query, key, value = given['query'], given['key'], given['value']
    dtype = jnp.result_type(query, key, value) if dtype is None else dtype
    width = key.shape[-1]
    # The memory `[Dk, Dv]` and its bias `[1, Dv]`, the state's rows apart.
    shapes = ((width, value.shape[-1]), (1, value.shape[-1]))
    # The state's rows whole on each device before they part (`sharding.whole_along`): an Explicit axis
    # splitting them, a 3-wide memory's four 2 and 2, leaves the memory's and the bias's rows no slice a
    # device holds whole, which the partial slice was refused (the TTT re-queue's review).
    held = None if operands.state is None else whole_along(operands.state, 2)
    state = None if held is None else (held[:, :, :width], held[:, :, width:])
    valid = operands.valid
    q, k, v, (weight, bias), (eta,), states = prepared_operands(
        query, key, value, given['inner_scale'], given['inner_bias'], (given['beta'],), state, shapes, scale,
        valid=valid)

    def mini_batch(entering, at):
        q, k, v, eta, real = at
        # Each real token's gradient at the memory entering the mini-batch.
        update = real_gradients(k, v, k @ entering[0] + entering[1], real, weight, bias, inner.epsilon)

        # Each real token's step one exact product of its rate, key and update rounded once, the bias's its
        # rate's; an absent token steps nothing.
        live = real[..., None, None]
        rated = aligned_sum([[eta[..., None, None], k[..., :, None], update[..., None, :]]])
        steps = (jnp.where(live, -rated, 0), jnp.where(live, -(eta[..., None] * update)[..., None, :], 0))
        # The mini-batch's steps summed apart from the entering state, which each read and the outgoing state
        # alone add, grouped as the memory's general path groups a chunk's (`dew.nn.memory`'s chunk, one
        # associative scan over its tokens): a step below the entering state's last place is kept rather than
        # rounded away token by token, and steps that cancel are summed as that path sums them (79g's review:
        # four steps of 0.98 into a memory of 2^25 left it as it was; bias steps of 2^24, 0, 1 and -2^24
        # summed left to right lost the 1).
        prefixes = tuple(jax.lax.associative_scan(jnp.add, summed, axis=2) for summed in steps)
        states = tuple(held[:, :, None] + prefix for held, prefix in zip(entering, prefixes, strict=True))
        # An absent token's readout zero, not its kept bias, before the LayerNorm reads it (a bias of 2^127
        # overflowed its variance, NaN through the absent output's zero cotangent).
        readout = jnp.einsum('bhck,bhckv->bhcv', q, states[0]) + states[1][:, :, :, 0]
        reads = jnp.where(real[..., None], readout, jnp.zeros((), readout.dtype))
        return tuple(state[:, :, -1] for state in states), read_out(reads, q, weight, bias, inner.epsilon)

    keys, *rest = mini_batches(inner.mini_batch, k, q, v, eta, valid=valid)
    final, out = memory_chunks(mini_batch, states, (rest[0], keys, *rest[1:]))
    return assembled(out, q.shape[2], dtype), jnp.concatenate(final, axis=-2)
