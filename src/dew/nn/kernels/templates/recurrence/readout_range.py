"""Extended-exponent arithmetic between the two contractions of a read-before score tile.

A score still rounds to the operand's significand once. Its exponent need not fit the operand
until its value, key, query or cotangent has read it. The transition, corrected writes and
checkpointed states are the Mosaic mainloop's; only read-side products use this representation.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.aligned import aligned_sum
from dew.nn.float_bits import widened_exactly


class Adjoint(NamedTuple):
    query: jax.Array
    key: jax.Array
    write: jax.Array
    memory: jax.Array
    decay: jax.Array
    gate: jax.Array | None


def needed(run, cotangent=None):
    """Whether the read loses the normal range before its last factor. A conservative envelope:
    up to six factors in the decay adjoint (Q, K, U, dO, gate and scale) and two contraction
    axes. Small ordinary operands stay on the original native MMA, including its score ties.
    A zero scale has no read terms even if the unscaled dot would overflow.
    """
    if run.scale == 0:
        return jnp.asarray(True)
    call = run.call
    terms = max(call.width, call.chunk, call.value_width)
    bits = (terms - 1).bit_length()
    limits = jnp.finfo(call.held.stored)
    headroom = max(1, (min(-limits.minexp, limits.maxexp - 1) - 2 * bits) // 7)
    low, high = math.ldexp(1., -headroom), math.ldexp(1., headroom)
    # Scale is applied to an accumulator, not stored as an FP16 input. An ordinary 1/sqrt(K)
    # does not exhaust seven input binades by itself. Split its exponent over its own factor.
    scale_exponent = math.frexp(abs(run.scale))[1] - 1
    if abs(scale_exponent) > max(-limits.minexp, limits.maxexp):
        return jnp.asarray(True)
    def extreme(x):
        magnitude = jnp.abs(x.astype(jnp.float32))
        return jnp.any((magnitude > high) | ((magnitude != 0) & (magnitude < low)))

    arrays = (run.q, run.k, run.corrected, run.h, run.beta)
    if cotangent is not None:
        arrays = (*arrays, cotangent)
    return (jnp.any(jnp.stack([extreme(x) for x in arrays]))
            | jnp.any(jnp.abs(run.prefix[0]) > headroom))


def _narrow(x, dtype):
    """Round the significand as a score store does, leaving its exponent unlanded."""
    return jax.lax.reduce_precision(x, exponent_bits=jnp.finfo(x.dtype).nexp,
                                    mantissa_bits=jnp.finfo(dtype).nmant)


def _dot(a, b):
    """Exact products summed before one significand rounding; bound scratch by a row, not R*C*K.

    Binary64 is an exponent carrier on CPU/CUDA. All read-side inputs are at most binary32;
    their two products, gate, decay, and scale cannot exceed its finite exponent range on a
    representable read. Alignment retains a weak term across cancellation of much larger ones.
    """
    return jax.lax.map(lambda row: aligned_sum([[row[:, None], b]], axis=0)[0], a)


def _tiles(run, do=None):
    c = run.call
    def tokens(x, operand, heads, width):
        # Move the chunk/head axes first; a chunk of a head's read is independent of every other.
        value = operand.joined(x).reshape(c.chunks, c.chunk, heads, width)
        return jnp.swapaxes(value, 1, 2)

    hk = c.heads // c.group
    q = tokens(run.q, c.given, hk, c.width)
    k = tokens(run.k, c.given, hk, c.width)
    u = tokens(run.corrected, c.held, c.heads, c.value_width)
    h = c.entered.joined(run.h[:c.entered.parts * c.entered.rows]).reshape(c.chunks, c.heads, c.width, -1)
    g, lo, beta = (x.reshape(c.heads, c.chunks, c.chunk).swapaxes(0, 1) for x in (*run.prefix, run.beta))
    grad = None if do is None else tokens(do, c.given, c.heads, c.value_width)
    return q, k, u, h, g, lo, beta, grad


def _read(run, do=None):
    c = run.call
    q, k, u, h, g, lo, beta, grad = _tiles(run, do)
    def one(at):
        n, head = at // c.heads, at % c.heads
        def wide(x):
            return widened_exactly(x, jnp.float64)

        query, keys, values, state = map(wide, (q[n, head // c.group], k[n, head // c.group],
                                               u[n, head], h[n, head]))
        logs = wide(g[n, head]) + wide(lo[n, head])
        before = jnp.concatenate([jnp.zeros_like(logs[:1]), logs[:-1]])
        rows = jnp.arange(c.chunk)
        kept = rows[:, None] > rows[None, :]
        decay = jnp.exp2(jnp.where(kept, before[:, None] - logs[None, :], -jnp.inf))
        raw = _narrow(_dot(query, keys.T), jnp.float32)
        gate = wide(beta[n, head]) if c.gated_keys else 1.
        across = jnp.exp2(before)
        if grad is None:
            local = _narrow(_narrow(raw * decay * gate, jnp.float32), c.held.dtype)
            memory = _dot(query, state) * across[:, None]
            return (run.scale * (memory + _dot(local, values))).astype(jnp.float32)

        dy = wide(grad[n, head])
        # The upstream backward places scale before its local transpose's score store and before
        # dScore's store, unlike the forward. Keep that significand order, without landing the exponent.
        local = _narrow(_narrow(run.scale * raw * decay, jnp.float32), c.held.dtype)
        du = _dot(local.T, dy)
        ds = run.scale * _dot(dy, values.T) * gate * decay
        stored = _narrow(_narrow(ds, jnp.float32), c.held.dtype if c.delta else c.given.dtype)
        dq_memory = _dot(dy, state.T) * (run.scale * across[:, None])
        dq = dq_memory + _dot(stored, keys)
        dk = _dot(stored.T, query)
        dstate = run.scale * _dot(query.T, dy * across[:, None])
        # A decay at t contributes to a local pair (i,j) only for j < t < i, or to the
        # entering-state read at i when t < i. No terms from the final memory are read here.
        pair = ds * raw
        earlier = jnp.pad(jnp.cumsum(pair[:, :-1], axis=1), ((0, 0), (1, 0)))
        memory = jnp.sum(dq_memory * query, axis=1)
        dg = jnp.sum(jnp.where(kept, earlier + memory[:, None], 0.), axis=0)
        dbeta = None
        if not c.delta:
            # Here U is a plain gated write. Its derivative need not fit FP32 until beta has read
            # it. The independent gate cotangent uses the original, ungated value, not U.
            start = n * c.chunk
            initial = jax.lax.dynamic_slice_in_dim(c.given.joined(run.v), start, c.chunk, axis=0)
            originals = wide(initial.reshape(c.chunk, c.heads, c.value_width)[:, head])
            dbeta = aligned_sum([[du, originals]], axis=1).reshape(c.chunk)
            du = du * wide(beta[n, head])[:, None]
        return Adjoint(dq, dk, du, dstate, dg, dbeta)

    with jax.enable_x64():
        tiles = jax.lax.map(one, jnp.arange(c.chunks * c.heads, dtype=jnp.int32))
        def laid(x, heads):
            return x.reshape(c.chunks, heads, c.chunk, -1).swapaxes(1, 2).reshape(c.rows, -1)
        if grad is None:
            return laid(tiles, c.heads).astype(jnp.float32)
        def keyed(x):
            reduced = x.reshape(c.chunks, c.heads // c.group, c.group, c.chunk, c.width).sum(2)
            return laid(reduced, c.heads // c.group).astype(jnp.float32)
        return Adjoint(keyed(tiles.query), keyed(tiles.key), laid(tiles.write, c.heads).astype(jnp.float32),
                       tiles.memory.reshape(-1, c.value_width).astype(jnp.float32),
                       laid(tiles.decay, c.heads).astype(jnp.float32),
                       None if tiles.gate is None else laid(tiles.gate, c.heads).astype(jnp.float32))


def output(run):
    return _read(run)


def adjoint(run, do):
    if run.scale == 0:
        c = run.call
        keyed = jnp.zeros((c.rows, c.heads // c.group * c.width), jnp.float32)
        return Adjoint(keyed, keyed, jnp.zeros((c.rows, c.heads * c.value_width), jnp.float32),
                       jnp.zeros((c.chunks * c.heads * c.width, c.value_width), jnp.float32),
                       jnp.zeros((c.rows, c.heads), jnp.float32),
                       None if c.delta else jnp.zeros((c.rows, c.heads), jnp.float32))
    return _read(run, do)
