"""RWKV4's WKV (row 1455; fla's `fused_recurrent_rwkv4`, fla/ops/rwkv4): a recurrence a channel, each
channel's past held as a numerator and a denominator scaled by a running maximum,

    out_t  = (e^{eps - tau} alpha + e^{u + k_t - tau} v_t) / (e^{eps - tau} beta + e^{u + k_t - tau}),
             tau = max(u + k_t, eps)
    eps'   = max(w + eps, k_t),  alpha' = e^{w + eps - eps'} alpha + e^{k_t - eps'} v_t,
             beta' = e^{w + eps - eps'} beta + e^{k_t - eps'}

with `w = -exp(time_decay)` a channel's decay and `u` (time_first) the current token's bonus. A carry holds
eps as the key it came from and the tokens since (`eps = fma(age, w, key)`, rounded once,
`rime_walks.wkv4_carry`), so a call that takes up another's carry weighs each next key against the maximum
the whole walk weighs it against, and gives the gradient to the key the whole walk gives it. Width one a
channel holds no product. Rime walks its keys and values together and keeps the carry entering each turn;
the portable route walks them a token at a time as its meaning does (`rime_walks.wkv4_meaning`). Which key
holds the frame is decided by each rounded comparison in turn, so no tree of spans takes it: an associative
scan rounds them in another order, and a near tie goes to another key whole than split."""

from __future__ import annotations

import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import varying_like

from .diagonal import (
    channel_case,
    channel_op,
    channel_plan,
    channel_walk,
    checkpoint_stride,
    on_operands_mesh,
)
from .generation import Choice
from .recurrence_chunk import _per_product
from .selection import select

EMPTY = -jnp.inf
"""An empty past's running maximum, so it never stands for a token's (a finite one, -1e38, outweighed a first
token's key of -2e38 and read it as 0 / 0). Its `exp` against any token's is zero, its slope zero: a token
reads its own key beside it (`tau`), and the first token's key takes the frame from it."""


def _parameters(time_decay, time_first, key, value, state):
    """The decay, bonus and entering carry in the working dtype, and the common output dtype.
    With no state the past is empty, with zero numerator and denominator and maximum `EMPTY` at no age."""
    from dew._rime.composites import walks as rime_walks

    dtype = jnp.result_type(key, value)
    work = at_least_fp32(dtype)
    batch, _, channels = key.shape
    if state is None:
        # An empty state enters as the call's operands vary (`varying_like`), a checked map's rows.
        zero = jnp.zeros((batch, channels), work)
        state = varying_like(rime_walks.wkv4_carry(zero, zero, jnp.full_like(zero, EMPTY), zero), key, value)
    else:
        state = _carried(jnp.asarray(state), work)
    return -jnp.exp(jnp.asarray(time_decay, work)), jnp.asarray(time_first, work), state, dtype


def _carried(state, work):
    """A given carry in `work`: fla's of three parts, its eps a key of no age, or `wkv4`'s, its age's count
    kept whole across widths (`rime_walks.wkv4_carry`)."""
    from dew._rime.composites import walks as rime_walks

    if state.shape[1] == 3:
        return jnp.concatenate([state.astype(work), jnp.zeros_like(state[:, :1], work)], axis=1)
    if state.dtype == work:
        return state
    numerator, denominator, origin = (state[:, part].astype(work) for part in range(3))
    return rime_walks.wkv4_carry(numerator, denominator, origin, rime_walks.wkv4_ages(state))


WKV4 = channel_op(Choice.WKV4)


def _walk(key, value, decay, bonus, state, *given):
    """One shard of complete rows. A turn's entering state suffices to replay the turn in reverse."""
    from dew._rime.composites import walks as rime_walks

    starts = jnp.asarray(given[0], jnp.int32) if given else None
    stride = checkpoint_stride(channel_case(key, value, starts=starts, wkv4=True))

    def forward(*operands):
        out, final, entering = rime_walks.wkv4(*operands, span_tokens=stride)
        return (out, final), entering

    def result(*operands):
        return forward(*operands)[0]

    def pulled(entering, operands, cotangents, live):
        k, v, w, u, _, firsts = operands
        dy, dfinal = cotangents
        dk, dv, dw, du, dstate = rime_walks.wkv4_bwd(
            k, v, w, u, entering, firsts, dy.astype(jnp.result_type(k, v)), dfinal.astype(jnp.float32),
            span_tokens=stride)
        formed = (dk, dv, jnp.sum(dw, axis=0), jnp.sum(du, axis=0), dstate)
        return tuple(formed[index] for index in live)

    def meaning(*operands):
        return rime_walks.wkv4_meaning(*operands, span_tokens=stride)[:2]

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
    `fused_recurrent_rwkv4` (its state's last token), on Rime's normalized walk or the portable route
    (`recurrent_wkv4`). A call of no tokens returns the entering carry."""
    if key.shape[1] == 0:
        *_, state, dtype = _parameters(time_decay, time_first, key, value, state)
        return jnp.zeros(key.shape, dtype), state

    named = _named(time_decay, time_first, key, value, state, starts)
    given = [operand for operand in (time_decay, time_first, state, starts) if operand is not None]

    def chosen_walk():
        # One plan of rows and channels for the choice and either route (`channel_plan`).
        plan = channel_plan(key, value, *named)

        def run(kernel, time_decay, time_first, key, value, state, starts):
            native = kernel == 'rime'
            return _walked(_walk if native else _portable_walk, plan, time_decay, time_first, key, value,
                           state, starts, portable=not native)

        case = channel_case(key, value, *given, starts=starts, wkv4=True, spec=plan)
        chosen = WKV4.bound(lambda product: select(WKV4, case).kernel)
        return _per_product(WKV4, chosen, run, time_decay, time_first, key, value, state, starts,
                            parameters=(0, 1))

    return on_operands_mesh(chosen_walk, *(operand for operand, _ in named))


def _named(time_decay, time_first, key, value, state, starts) -> list:
    """Each of the walk's operands beside its axes' walk dimensions (`channel_plan`): keys and values by row,
    token and channel, the decay and bonus by channel, a carry by row and channel, the documents by row and
    token; what its plan reads and whose mesh it runs on."""
    along, carried = ("rows", "time", "channels"), ("rows", None, "channels")
    return [(key, along), (value, along), (time_decay, along[2:]), (time_first, along[2:]),
            *(() if state is None else ((state, carried),)),
            *(() if starts is None else ((starts, along[:2]),))]


def _walked(walker, plan: P, time_decay, time_first, key, value, state, starts, *, portable: bool):
    """`walker` over each shard of `plan`'s rows and channels (`channel_walk`), its decay, bonus and entering
    carry in the working dtype (`_parameters`): the one boundary where the operands are placed and a given
    carry's final placed back as it was given, its body reading local operands alone (row 21146)."""
    decay, bonus, carry, _ = _parameters(time_decay, time_first, key, value, state)
    channel = P(plan[2])
    operands = (key, value, decay, bonus, carry, *(() if starts is None else (starts,)))
    specs = (plan, plan, channel, channel, plan, P(plan[0], None))
    return channel_walk(walker, operands, specs, (plan, plan), state, portable=portable)


def _portable_walk(key, value, decay, bonus, state, *given):
    """One shard of complete rows on the portable route: the walk's meaning a token at a time
    (`rime_walks.wkv4_meaning`), as Rime's walk takes the shard (`_walk`)."""
    from dew._rime.composites import walks as rime_walks

    starts = jnp.asarray(given[0], jnp.int32) if given else None
    return rime_walks.wkv4_meaning(key, value, decay, bonus, state, starts, span_tokens=1)[:2]


def recurrent_wkv4(time_decay, time_first, key, value, state=None, starts=None):
    """`wkv4`'s recurrence a token at a time as fla's kernel steps it (fused_recurrent.py:94-114) and Rime's
    walk means it (`rime_walks.wkv4_meaning`), in at least fp32 (float64 where the inputs are): `wkv4`'s
    portable route, operands and results as its, each shard of the walk's rows and channels walked on its
    own (`_walked`) on its operands' mesh."""
    named = _named(time_decay, time_first, key, value, state, starts)

    def walked():
        return _walked(_portable_walk, channel_plan(key, value, *named), time_decay, time_first, key, value,
                       state, starts, portable=True)

    return on_operands_mesh(walked, *(operand for operand, _ in named))
