"""RWKV4's WKV (row 1455; fla's `fused_recurrent_rwkv4`, fla/ops/rwkv4): a recurrence a channel, each
channel's past held as a numerator and a denominator scaled by a running maximum,

    out_t  = (e^{eps - tau} alpha + e^{u + k_t - tau} v_t) / (e^{eps - tau} beta + e^{u + k_t - tau}),
             tau = max(u + k_t, eps)
    eps'   = max(w + eps, k_t),  alpha' = e^{w + eps - eps'} alpha + e^{k_t - eps'} v_t,
             beta' = e^{w + eps - eps'} beta + e^{k_t - eps'}

with `w = -exp(time_decay)` a channel's decay and `u` (time_first) the current token's bonus. A carry holds
eps as the key it came from and the tokens since (`eps = fma(age, w, key)`, rounded once,
`composites.wkv4_carry`), so a call that takes up another's carry weighs each next key against the maximum
the whole walk weighs it against, and gives the gradient to the key the whole walk gives it. Width one a
channel holds no product. Rime walks its keys and values together and keeps the carry entering each turn.
The portable scan composes a span's carry with the next's associatively (`joined`), one `associative_scan`
of every token's `(v, 1)` at its own key over the sequence, segmented at packed documents' first tokens."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew._rime import composites
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import varying_like

from .diagonal import channel_case, channel_op, channel_spec, channel_walk, checkpoint_stride
from .generation import Choice
from .recurrence_chunk import _per_product
from .selection import select

EMPTY = -jnp.inf
"""An empty past's running maximum: a span that holds no token, so it never stands for a token's (a finite
one, -1e38, outweighed a first token's key of -2e38 and read it as 0 / 0). Its `exp` against any token's is
zero, its slope zero: every span joined after the entering one holds a token, and a token reads its own key
beside it (`tau`), so no maximum is two empty ones'."""


class SpanCarry(NamedTuple):
    """A span of tokens' carry: its numerator and denominator scaled by `e^{-top}`, their running maximum
    `top` (fla's alpha, beta and eps) held as the `key` it came from and the span's tokens since (`age`, a
    count), `tokens` all its tokens (each decaying what precedes it once, a count) and `fresh` whether it
    begins a document (what precedes it is dropped)."""

    numerator: jax.Array
    denominator: jax.Array
    key: jax.Array
    age: jax.Array
    tokens: jax.Array
    fresh: jax.Array


def _aged(key, age, decay):
    """The running maximum `age` tokens after the key it came from, rounded once."""
    return jax.lax.fma(age.astype(key.dtype), jnp.broadcast_to(decay, key.shape), key)


def joined(decay):
    """The composition of a span with the span after it (`associative_scan`'s operator): the earlier one's
    past decayed by `decay` once a token of the later one, both rescaled to their larger maximum, where the
    later one begins no document. The two maxima are weighed at the token the later one's came from, as that
    token's step weighs them (`recurrent_wkv4`), its age from the earlier one's key counted whole."""

    def join(before: SpanCarry, after: SpanCarry) -> SpanCarry:
        aged = _aged(before.key, before.age + (after.tokens - after.age), decay)
        # A tie the later span's, as a token's key takes it.
        won = after.key >= aged
        top = jnp.where(won, after.key, aged)
        kept, added = jnp.exp(aged - top), jnp.exp(after.key - top)
        joined = SpanCarry(kept * before.numerator + added * after.numerator,
                           kept * before.denominator + added * after.denominator,
                           jnp.where(won, after.key, before.key),
                           jnp.where(won, after.age, before.age + after.tokens),
                           before.tokens + after.tokens, before.fresh | after.fresh)
        dropped = after._replace(tokens=joined.tokens, fresh=joined.fresh)
        return jax.tree.map(lambda one, other: jnp.where(after.fresh, other, one), joined, dropped)
    return join


def _parameters(time_decay, time_first, key, value, state):
    """The decay, bonus and entering carry in the working dtype, and the common output dtype.
    With no state the past is empty, with zero numerator and denominator and maximum `EMPTY` at no age."""
    dtype = jnp.result_type(key, value)
    work = at_least_fp32(dtype)
    batch, _, channels = key.shape
    if state is None:
        # An empty state enters as the call's operands vary (`varying_like`), a checked map's rows.
        zero = jnp.zeros((batch, channels), work)
        state = varying_like(composites.wkv4_carry(zero, zero, jnp.full_like(zero, EMPTY), zero), key, value)
    else:
        state = _carried(jnp.asarray(state), work)
    return -jnp.exp(jnp.asarray(time_decay, work)), jnp.asarray(time_first, work), state, dtype


def _carried(state, work):
    """A given carry in `work`: fla's of three parts, its eps a key of no age, or `wkv4`'s, its age's count
    kept whole across widths (`composites.wkv4_carry`)."""
    if state.shape[1] == 3:
        return jnp.concatenate([state.astype(work), jnp.zeros_like(state[:, :1], work)], axis=1)
    if state.dtype == work:
        return state
    return composites.wkv4_carry(*(state[:, part].astype(work) for part in range(3)),
                                 composites.wkv4_ages(state))


def _operands(time_decay, time_first, key, value, state):
    """The portable scans widen their entire inputs before the token updates."""
    decay, bonus, state, dtype = _parameters(time_decay, time_first, key, value, state)
    return decay, bonus, jnp.asarray(key, state.dtype), jnp.asarray(value, state.dtype), state, dtype


WKV4 = channel_op(Choice.WKV4)


def _walk(key, value, decay, bonus, state, *given):
    """One shard of complete rows. A turn's entering state suffices to replay the turn in reverse."""
    starts = jnp.asarray(given[0], jnp.int32) if given else None
    stride = checkpoint_stride(channel_case(key, value, starts=starts, wkv4=True))

    def forward(*operands):
        out, final, entering = composites.wkv4(*operands, span_tokens=stride)
        return (out, final), entering

    def result(*operands):
        return forward(*operands)[0]

    def pulled(entering, operands, cotangents, live):
        k, v, w, u, _, firsts = operands
        dy, dfinal = cotangents
        dk, dv, dw, du, dstate = composites.wkv4_bwd(
            k, v, w, u, entering, firsts, dy.astype(jnp.result_type(k, v)), dfinal.astype(jnp.float32),
            span_tokens=stride)
        formed = (dk, dv, jnp.sum(dw, axis=0), jnp.sum(du, axis=0), dstate)
        return tuple(formed[index] for index in live)

    def meaning(*operands):
        return composites.wkv4_meaning(*operands, span_tokens=stride)[:2]

    walked = bind(Statement("test_the_wkv4_scan_holds_its_orders", meaning=meaning),
                  Realization(result, launch=True, forward=forward, pulled=pulled, primal=result))
    return walked(key, value, decay, bonus, state, starts)


def wkv4(time_decay, time_first, key, value, state=None, starts=None):
    """RWKV4's WKV over a sequence. `time_decay` and `time_first` `[C]` (the decay `w = -exp(time_decay)`,
    the bonus `u`), `key` and `value` `[B, S, C]`; `state` `[B, 4, C]` the carry entering, an empty past where
    None: fla's alpha and beta, then its eps as the key it came from and the tokens since (`eps = fma(age, w,
    key)`; the count's bits in the carry's dtype, which no gradient reaches, so pass the carry on as it is),
    so a sequence split over calls gives the outputs and gradients of one call. fla's own `[B, 3, C]` is read
    as a key of no age. `starts` `[B, S]` is each packed document's first token, which enters an empty past.
    Returns `(out [B, S, C] in the inputs' dtype, state [B, 4, C] in at least fp32)`, as fla's
    `fused_recurrent_rwkv4` (its state's last token), on Rime's normalized walk or the portable scan
    (`scanned`). A call of no tokens returns the entering carry."""
    if key.shape[1] == 0:
        *_, state, dtype = _parameters(time_decay, time_first, key, value, state)
        return jnp.zeros(key.shape, dtype), state

    def run(kernel, time_decay, time_first, key, value, state, starts):
        if kernel == 'xla':
            return scanned(time_decay, time_first, key, value, state, starts)
        decay, bonus, carry, _ = _parameters(time_decay, time_first, key, value, state)
        tokens = channel_spec(key, value)
        channel = P(tokens[2])
        operands = (key, value, decay, bonus, carry, *(() if starts is None else (starts,)))
        specs = (tokens, tokens, channel, channel, tokens, P(tokens[0], None))
        return channel_walk(_walk, operands, specs, (tokens, tokens), state)

    given = [operand for operand in (time_decay, time_first, state, starts) if operand is not None]
    case = channel_case(key, value, *given, starts=starts, wkv4=True)
    chosen = WKV4.bound(lambda product: select(WKV4, case).kernel)
    return _per_product(chosen, run, time_decay, time_first, key, value, state, starts, parameters=(0, 1))


def scanned(time_decay, time_first, key, value, state=None, starts=None):
    """`wkv4` on the portable math: one associative scan of its spans' carries (`joined`); operands and
    results as `wkv4`'s."""
    decay, bonus, key, value, state, dtype = _operands(time_decay, time_first, key, value, state)
    batch, length, channels = key.shape
    fresh = (jnp.zeros((batch, length), bool) if starts is None else jnp.asarray(starts, bool))[..., None]
    fresh = jnp.broadcast_to(fresh, key.shape)
    age = composites.wkv4_ages(state)[:, None]
    entering = SpanCarry(state[:, 0, None], state[:, 1, None], state[:, 2, None], age, jnp.zeros_like(age),
                         jnp.zeros((batch, 1, channels), bool))
    tokens = SpanCarry(value, jnp.ones_like(key), key, jnp.zeros_like(key, age.dtype),
                       jnp.ones_like(key, age.dtype), fresh)
    spans = jax.tree.map(lambda first, rest: jnp.concatenate([first, rest], axis=1), entering, tokens)
    carried = jax.lax.associative_scan(joined(decay), spans, axis=1)
    # Each token reads the carry before it (an empty one at a document's first token) and itself at its
    # bonus.
    before = jax.tree.map(lambda x: x[:, :-1], carried)
    numerator, denominator = (jnp.where(fresh, 0.0, x) for x in (before.numerator, before.denominator))
    top = jnp.where(fresh, EMPTY, _aged(before.key, before.age, decay))
    own = bonus + key
    tau = jnp.maximum(own, top)
    past, present = jnp.exp(top - tau), jnp.exp(own - tau)
    out = (past * numerator + present * value) / (past * denominator + present)
    final = composites.wkv4_carry(*(part[:, -1] for part in carried[:4]))
    return out.astype(dtype), final


def recurrent_wkv4(time_decay, time_first, key, value, state=None, starts=None):
    """`wkv4`'s recurrence a token at a time as fla's kernel steps it (fused_recurrent.py:94-114), in at
    least fp32 (float64 where the inputs are); operands and results as `wkv4`'s."""
    decay, bonus, state, _ = _parameters(time_decay, time_first, key, value, state)
    return composites.wkv4_meaning(key, value, decay, bonus, state, starts, span_tokens=1)[:2]
