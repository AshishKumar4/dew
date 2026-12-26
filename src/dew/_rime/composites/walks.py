"""Rime's channel walks as `rime.*` composites: the diagonal recurrence `h_t = exp(g_t) h_{t-1} + x_t` a
channel (`rime.diagonal_scan`) and its reverse (`rime.diagonal_scan_bwd`), and Mamba's selective scan, a
channel's `N` states `h_t = exp(delta_t A) h_{t-1} + delta_t x_t B_t` read as `y_t = C_t . h_t + D x_t`
(`rime.selective_scan`, `rime.selective_scan_bwd`), each decomposing to its meaning a token at a time
(`rime-xla/src/stage4_walk.rs`). A log decay may serve a group of adjacent channels, `g [B, T, C / G]` (a
head's channels sharing its decay); the forward returns each span's entering states, `[B, spans, C]` (a
selective scan's `[B, spans, C, N]`) fp32 at spans of `span_tokens` tokens (Rime's layout's,
`rows_dispatch.ChannelWalk.span`), which the backward reads in the call's entering states'
place."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dew.nn.precision import softplus
from dew.nn.sharding import varying_like

from .common import _emit


def _diagonal_meaning(x: jax.Array, g: jax.Array, state: jax.Array, starts: jax.Array | None,
                      span_tokens: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The diagonal recurrence a token at a time, every state fp32 and a token's decay its own exponential
    (its group's), a packed document's first token (`starts`) its write alone, selected, never a state times a
    zero decay; `(each token's state in x's dtype, the final state, each span's entering state)`, fp32 but the
    first."""

    def step(held, token):
        written, decay, first = token
        held = jnp.where(first, written, jnp.exp(decay) * held + written)
        return held, held

    decays = jnp.repeat(g.astype(jnp.float32), x.shape[-1] // g.shape[-1], axis=-1)
    tokens = jnp.swapaxes(x.astype(jnp.float32), 0, 1), jnp.swapaxes(decays, 0, 1)
    firsts = (jnp.zeros((x.shape[1], x.shape[0], 1), bool) if starts is None
              else jnp.swapaxes(starts != 0, 0, 1)[..., None])
    # The carry varies over every manual axis the tokens it reads do (a checked map's rows).
    held = varying_like(state.astype(jnp.float32), *tokens, firsts)
    final, states = jax.lax.scan(step, held, (*tokens, firsts))
    states = jnp.swapaxes(states, 0, 1)
    spans = -(-x.shape[1] // span_tokens)
    exits = states[:, span_tokens - 1::span_tokens][:, :spans - 1]
    entering = jnp.concatenate([held[:, None], exits], axis=1)
    return states.astype(x.dtype), final, entering


def _diagonal_scan_decomp(*operands: jax.Array, span_tokens: int,
                          uses_pdl: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    del uses_pdl
    x, g, state, *starts = operands
    return _diagonal_meaning(x, g, state, starts[0] if starts else None, span_tokens)


def _diagonal_scan_bwd_decomp(*operands: jax.Array, span_tokens: int,
                              uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """The writes', the decays' (a group's channels' shares summed in fp32) and the entering state's
    gradients of the forward's meaning from the call's entering state, the first span's entering state."""
    del uses_pdl
    x, g, entering, *starts, dy, dfinal = operands
    given = starts[0] if starts else None

    def walked(x, g, state):
        out, final, _ = _diagonal_meaning(x, g, state, given, span_tokens)
        return out, final

    _, pulled = jax.vjp(walked, x, g, entering[:, 0])
    dx, dg, dstate = pulled((dy.astype(x.dtype), dfinal.astype(jnp.float32)))
    return dx.astype(x.dtype), dg.astype(g.dtype), dstate.astype(jnp.float32)


def diagonal_scan(x: jax.Array, g: jax.Array, state: jax.Array, starts: jax.Array | None = None, *,
                  span_tokens: int, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Emit `rime.diagonal_scan`: `x [B, T, C]`, `g [B, T, C / G]`, `state [B, C]` fp32 and, packing
    documents, `starts [B, T]` int32; `(y [B, T, C] in x's dtype, final [B, C] fp32, entering [B, spans, C]
    fp32)` at spans of `span_tokens`."""
    operands = (x, g, state, *(() if starts is None else (starts,)))
    return _emit("rime.diagonal_scan", _diagonal_scan_decomp, *operands, span_tokens=span_tokens,
                 uses_pdl=uses_pdl)


def diagonal_scan_bwd(x: jax.Array, g: jax.Array, entering: jax.Array, dy: jax.Array, dfinal: jax.Array,
                      starts: jax.Array | None = None, *, span_tokens: int,
                      uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.diagonal_scan_bwd`: `x`, `g`, the forward's `entering`, the documents, `dy [B, T, C]` in
    x's dtype and `dfinal [B, C]` fp32; `(dx in x's dtype, dg [B, T, C / G] in g's, each decay's gradient its
    group's channels' shares summed, dstate [B, C] fp32)`, every state recomputed from its span's entering
    one."""
    operands = (x, g, entering, *(() if starts is None else (starts,)), dy, dfinal)
    return _emit("rime.diagonal_scan_bwd", _diagonal_scan_bwd_decomp, *operands, span_tokens=span_tokens,
                 uses_pdl=uses_pdl)


def _selective_meaning(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array,
                       skip: jax.Array, state: jax.Array, bias: jax.Array | None, starts: jax.Array | None,
                       span_tokens: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The selective scan a token at a time in fp32: its step `dt`, or `softplus(dt + bias)`; a packed
    document's first token (`starts`) its write alone, selected, never a state times a zero decay. `rates`
    `[C, N]`, `skip` and `bias` `[C]` a call's, or each row's span's (`[B, spans, C, N]`, `[B, spans, C]`,
    whose gradients are then each span's share); `(y in x's dtype, final [B, C, N], each span's entering
    states [B, spans, C, N])`."""
    rows, length, _ = x.shape

    def per_token(parameter: jax.Array, shared: int) -> jax.Array:
        # A token's own: the call's, or its span's repeated (a gather would close over its indices, which the
        # composite would take as operands of its own).
        parameter = (parameter[None, None] if parameter.ndim == shared
                     else jnp.repeat(parameter, span_tokens, axis=1)[:, :length])
        return jnp.broadcast_to(parameter, (rows, length, *parameter.shape[2:]))

    wide = [jnp.asarray(operand, jnp.float32) for operand in (x, dt, rates, b, c, skip)]
    x32, step, rates, b, c, skip = wide
    if bias is not None:
        step = softplus(step + per_token(bias.astype(jnp.float32), 1))
    rates, skip = per_token(rates, 2), per_token(skip, 1)
    firsts = (jnp.zeros((rows, length), bool) if starts is None else starts != 0)

    def token(held, given):
        xt, st, bt, ct, at, dt_, first = given
        written = (st * xt)[..., None] * bt[:, None, :]
        held = jnp.where(first[:, None, None], written, jnp.exp(st[..., None] * at) * held + written)
        return held, (jnp.einsum("bcn,bn->bc", held, ct) + dt_ * xt, held)

    tokens = tuple(jnp.swapaxes(operand, 0, 1) for operand in (x32, step, b, c, rates, skip, firsts))
    # The carry varies over every manual axis the tokens it reads do (a checked map's rows).
    held = varying_like(state.astype(jnp.float32), *tokens)
    final, (out, states) = jax.lax.scan(token, held, tokens)
    states = jnp.swapaxes(states, 0, 1)
    spans = -(-length // span_tokens)
    exits = states[:, span_tokens - 1::span_tokens][:, :spans - 1]
    entering = jnp.concatenate([held[:, None], exits], axis=1)
    return jnp.swapaxes(out, 0, 1).astype(x.dtype), final, entering


def _selective_operands(operands: tuple[jax.Array, ...], biased: bool, cotangents: int):
    """A selective composite's operands by name: its seven, then the bias where `biased`, the starts where
    given, and its last `cotangents` (the backward's two)."""
    x, dt, rates, b, c, skip, state = operands[:7]
    rest = list(operands[7:len(operands) - cotangents])
    bias = rest.pop(0) if biased else None
    starts = rest.pop(0) if rest else None
    return (x, dt, rates, b, c, skip, state), bias, starts, operands[len(operands) - cotangents:]


def _selective_scan_decomp(*operands: jax.Array, span_tokens: int, biased: bool = False,
                           uses_pdl: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    del uses_pdl
    head, bias, starts, _ = _selective_operands(operands, biased, 0)
    return _selective_meaning(*head, bias, starts, span_tokens)


def _selective_scan_bwd_decomp(*operands: jax.Array, span_tokens: int, biased: bool = False,
                               uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """The forward's meaning's gradients from the first span's entering states, the rates', the skip's and
    the bias's each span's share (the walk's: the caller sums them)."""
    del uses_pdl
    head, bias, starts, (dy, dfinal) = _selective_operands(operands, biased, 2)
    x, dt, rates, b, c, skip, entering = head
    spans = entering.shape[1]

    def spread(parameter):
        return jnp.broadcast_to(parameter, (x.shape[0], spans, *parameter.shape))

    def walked(x, dt, rates, b, c, skip, state, *bias):
        return _selective_meaning(x, dt, rates, b, c, skip, state, bias[0] if bias else None, starts,
                                  span_tokens)[:2]

    shared = (spread(rates.astype(jnp.float32)), spread(skip.astype(jnp.float32)))
    biases = () if bias is None else (spread(bias.astype(jnp.float32)),)
    _, pulled = jax.vjp(walked, x, dt, shared[0], b, c, shared[1], entering[:, 0], *biases)
    dx, ddt, drates, db, dc, dskip, dstate, *dbias = pulled((dy.astype(x.dtype), dfinal.astype(jnp.float32)))
    formed = [dx.astype(x.dtype), ddt.astype(dt.dtype), drates, db.astype(b.dtype), dc.astype(c.dtype), dskip,
              dstate, *dbias]
    return tuple(formed)


def selective_scan(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array, skip: jax.Array,
                   state: jax.Array, bias: jax.Array | None = None, starts: jax.Array | None = None, *,
                   span_tokens: int, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Emit `rime.selective_scan`: `x` and `dt [B, T, C]`, `rates [C, N]` fp32, `b` and `c [B, T, N]` of one
    dtype, `skip [C]` fp32, `state [B, C, N]` fp32, the step's `bias [C]` fp32 (its step `softplus(dt +
    bias)`, else `dt`) and, packing documents, `starts [B, T]` int32; `(y [B, T, C] in x's dtype, final [B,
    C, N] fp32, entering [B, spans, C, N] fp32)` at spans of `span_tokens`."""
    operands = (x, dt, rates, b, c, skip, state, *(() if bias is None else (bias,)),
                *(() if starts is None else (starts,)))
    return _emit("rime.selective_scan", _selective_scan_decomp, *operands, span_tokens=span_tokens,
                 biased=bias is not None, uses_pdl=uses_pdl)


def selective_scan_bwd(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array,
                       skip: jax.Array, entering: jax.Array, dy: jax.Array, dfinal: jax.Array,
                       bias: jax.Array | None = None, starts: jax.Array | None = None, *, span_tokens: int,
                       uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.selective_scan_bwd`: the forward's operands with its `entering` states in the state's
    place, `dy [B, T, C]` in x's dtype and `dfinal [B, C, N]` fp32; `(dx, ddt in dt's dtype, each span's share
    of drates [B, spans, C, N], db, dc in their dtype, each span's share of dskip [B, spans, C], dstate [B, C,
    N] and, biased, each span's share of dbias [B, spans, C])`, every state recomputed from its span's
    entering one."""
    operands = (x, dt, rates, b, c, skip, entering, *(() if bias is None else (bias,)),
                *(() if starts is None else (starts,)), dy, dfinal)
    return _emit("rime.selective_scan_bwd", _selective_scan_bwd_decomp, *operands, span_tokens=span_tokens,
                 biased=bias is not None, uses_pdl=uses_pdl)
