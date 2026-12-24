"""Rime's channel walks as `rime.*` composites: the diagonal recurrence `h_t = exp(g_t) h_{t-1} + x_t` a
channel (`rime.diagonal_scan`) and its reverse (`rime.diagonal_scan_bwd`), each decomposing to its meaning a
token at a time (`rime-xla/src/stage4_walk.rs`). A log decay may serve a group of adjacent channels, `g [B, T,
C / G]` (a head's channels sharing its decay); the forward returns each span's entering state, `[B, spans, C]`
fp32 at spans of `span_tokens` tokens (Rime's layout's, `rows_dispatch.diagonal_span`), which the backward
reads in the call's entering state's place."""

from __future__ import annotations

import jax
import jax.numpy as jnp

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
    """Each channel's gradients, its decay's share its own (the caller sums a group's): of the forward's
    meaning from the call's entering state, the first span's entering state."""
    del uses_pdl
    x, g, entering, *starts, dy, dfinal = operands
    given = starts[0] if starts else None
    decays = jnp.repeat(g, x.shape[-1] // g.shape[-1], axis=-1)

    def walked(x, decays, state):
        out, final, _ = _diagonal_meaning(x, decays, state, given, span_tokens)
        return out, final

    _, pulled = jax.vjp(walked, x, decays, entering[:, 0])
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
    x's dtype and `dfinal [B, C]` fp32; `(dx in x's dtype, dg [B, T, C] in g's, each channel's share of its
    decay's, dstate [B, C] fp32)`, every state recomputed from its span's entering one."""
    operands = (x, g, entering, *(() if starts is None else (starts,)), dy, dfinal)
    return _emit("rime.diagonal_scan_bwd", _diagonal_scan_bwd_decomp, *operands, span_tokens=span_tokens,
                 uses_pdl=uses_pdl)
