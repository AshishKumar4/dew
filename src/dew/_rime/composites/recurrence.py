"""Recurrence (GDN / KDA / SSD) and causal depthwise Conv1D `rime.*` composites."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax import lax

from dew.nn.sharding import varying_like

from .common import AttrInput, CompositeOut, _emit, _take_optional


def recurrence_step(q: jax.Array, k: jax.Array, v: jax.Array, *extra: jax.Array,
                    meaning: Callable[..., tuple[jax.Array, jax.Array]], decay: str = "per_head",
                    delta_rule: bool = True, has_skip: bool = False, has_state_in: bool = True,
                    has_state_out: bool = True, has_active: bool = False, accurate: bool = False,
                    uses_pdl: bool = False, inplace: bool = False) -> CompositeOut:
    """Emit `rime.recurrence_step`, a decode token's update of its formed queries, keys and values `[B, H,
    D]`, the state `[B, H, Dk, Dv]`, the base-2 log decay, the write gate, the skip's `D` and the rows'
    activity, each where its attribute states one; its results the output and the state. Its decomposition
    is its caller's `meaning`, the decode step's own arithmetic
    (`dew.nn.kernels.recurrence.step_reference`); `inplace`, its caller giving up the state it reads, the next
    state written over it."""
    attrs: dict[str, bool | str] = {
        "decay": decay,
        "delta_rule": delta_rule,
        "has_skip": has_skip,
        "has_state_in": has_state_in,
        "has_state_out": has_state_out,
        "accurate": accurate,
        "uses_pdl": uses_pdl,
        "inplace": inplace,
    }
    if has_active:
        attrs["has_active"] = True
    return _emit("rime.recurrence_step", meaning, q, k, v, *extra, **attrs)


def recurrence_step_staged(*operands: jax.Array, meaning: Callable[..., tuple[jax.Array, ...]],
                           **attrs: AttrInput) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_step_staged`, a call's `S` decode tokens stepped in one launch, the state and a
    conv's history held on chip across them: its operands in Rime's order (a conv's token `[B, S, C]`,
    history `[B, K - 1, C]`, taps `[C, K]` and bias, or the queries and keys `[B, S, Hk, Dk]` and values;
    the state `[B, Hv, Dk, Dv]`, the base-2 log decay, the write gate, the skip's `D`, the tokens' activity
    `[B, S]` int32, the gated norm's gate `[B, S, Hv, Dv]` and weight `[Dv]`, each where `attrs` state
    one), its results the output `[B, S, Hv, Dv]`, each token's state `[S, B, Hv, Dk, Dv]` and, with a
    conv, history `[S, B, K - 1, C]`, or with `last_only` the last token's alone, with no token axis, the
    state written over the one it reads where `inplace`. Its decomposition is its caller's `meaning`, the
    decode step's own arithmetic (`dew.nn.kernels.recurrence.steps`)."""
    return _emit("rime.recurrence_step_staged", meaning, *operands, **attrs)


def _chunks(x: jax.Array, nchunks: int, work) -> jax.Array:
    """`x` `[BH, T, ...]` in `work`, its tokens cut into `nchunks` chunks, `[BH, NC, C, ...]`."""
    return x.astype(work).reshape(x.shape[0], nchunks, x.shape[1] // nchunks, *x.shape[2:])


def _causal_decays(gc: jax.Array, *, strict: bool = False) -> jax.Array:
    """`2^(g_i - g_j)` of each chunk's pairs `[BH, NC, C, C, 1 | Dk]` where `j <= i` (`j < i` where
    `strict`), else zero."""
    rows = jnp.arange(gc.shape[2])
    causal = ((rows[:, None] > rows[None, :]) if strict else (rows[:, None] >= rows[None, :]))[..., None]
    relative = gc[:, :, :, None, :] - gc[:, :, None, :, :]
    return jnp.where(causal, jnp.exp2(jnp.where(causal, relative, 0)), 0)


def _recurrence_decomp(*operands: jax.Array, stage: str, decay: str, delta_rule: bool,
                       chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    del uses_pdl
    # Matches `rime-ptx/src/codegen/recurrence/mod.rs`:
    # operands = (op0 [BH, T, Dk], op1 [BH, T_or_NC*Dk, Bv], g [BH, NC, C[, Dk]], [beta [BH, NC, C]])
    op0, op1, g = operands[0], operands[1], operands[2]
    bh, seq, dk = op0.shape
    bv = op1.shape[2]
    nchunks = seq // chunk_size
    c0 = op0.astype(jnp.float32).reshape(bh, nchunks, chunk_size, dk)
    gc = g.astype(jnp.float32)
    if stage == "intra_chunk_solve":
        # Each chunk's `(I + A)^-1`, `A` strictly lower `A[r, c] = beta_r sum_d K[r, d] K[c, d] 2^(g[r, d] -
        # g[c, d])` (rime-ptx `recurrence/mod.rs`'s solve, fla's `solve_tril`), in at least fp32.
        # A key dimension's decay inside the keys' sum, its relative exponent each pair's; a head's (or
        # none) a factor of each pair's whole product, taken after it.
        work = jnp.promote_types(op0.dtype, jnp.float32)
        keys = _chunks(op0, nchunks, work)
        if decay == "per_key_dim":
            gram = jnp.sum(keys[:, :, :, None, :] * keys[:, :, None, :, :]
                           * _causal_decays(g.astype(work), strict=True), axis=-1)
        else:
            decays = (jnp.zeros((*keys.shape[:3], 1), work) if decay == "none"
                      else g.astype(work)[..., None])
            gram = jnp.einsum("bctk,bcsk->bcts", keys, keys) * _causal_decays(decays, strict=True)[..., 0]
        if delta_rule:  # Each row's write gate, `[BH, NC, C]`.
            gram = gram * operands[3].astype(work)[..., None]
        # The unit-diagonal solve reads the strictly lower `A` alone, the diagonal ones its own.
        eye = jnp.broadcast_to(jnp.eye(chunk_size, dtype=work), gram.shape)
        return jax.scipy.linalg.solve_triangular(gram, eye, lower=True, unit_diagonal=True)
    if stage == "inter_chunk_state":
        vc = op1.astype(jnp.float32).reshape(bh, nchunks, chunk_size, bv)
        if decay == "per_head":
            g_end = gc[:, :, -1:]
            k_dec = c0 * jnp.exp2(g_end[:, :, :, None] - gc[:, :, :, None])
            c_decay = jnp.exp2(g_end[:, :, 0])[:, :, None, None]
        elif decay == "per_key_dim":
            g_end = gc[:, :, -1:, :]
            k_dec = c0 * jnp.exp2(g_end - gc)
            c_decay = jnp.exp2(g_end[:, :, 0, :])[:, :, :, None]
        else:
            k_dec = c0
            c_decay = jnp.ones((bh, nchunks, 1, 1), dtype=jnp.float32)
        upd = jnp.einsum("bctk,bctv->bckv", k_dec, vc)

        def step_h(h: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            d_c, u_c = xs
            h_next = h * d_c + u_c
            return h_next, h_next

        # The carry varies over every manual axis the chunks it reads do (a checked map's rows).
        entering = varying_like(jnp.zeros((bh, dk, bv), jnp.float32), c_decay, upd)
        _, states = lax.scan(step_h, entering, (c_decay.swapaxes(0, 1), upd.swapaxes(0, 1)))
        return states.swapaxes(0, 1)
    # chunk_output: op0 = Q [BH, T, Dk], op1 = H_in [BH, NC*Dk, Bv] -> [BH, NC, C, Bv]
    h_in = op1.astype(jnp.float32).reshape(bh, nchunks, dk, bv)
    if decay == "per_head":
        q_dec = c0 * jnp.exp2(gc[:, :, :, None])
    elif decay == "per_key_dim":
        q_dec = c0 * jnp.exp2(gc)
    else:
        q_dec = c0
    return jnp.einsum("bctk,bckv->bctv", q_dec, h_in)


def recurrence(*operands: jax.Array, stage: str = "inter_chunk_state", decay: str = "per_head",
               delta_rule: bool = True, chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.recurrence` chunked forward stage."""
    return _emit(
        "rime.recurrence", _recurrence_decomp, *operands,
        stage=stage, decay=decay, delta_rule=delta_rule, chunk_size=chunk_size, uses_pdl=uses_pdl)


type ConvPieces = tuple[tuple[int, int, str], ...]
"""A conv's pieces, its channels in order: each one's width, its normalized heads' width (zero: not
normalized) and its output's dtype name, as `rime.depthwise_conv1d_fwd` writes them, each a result of its
own (a delta rule's queries, keys and values)."""


def whole_conv(x: jax.Array) -> ConvPieces:
    """One plain piece of every channel of `x [B, T, C]`, in its dtype."""
    return ((x.shape[-1], 0, jnp.dtype(x.dtype).name),)


def _conv_meaning(x: jax.Array, w: jax.Array, bias: jax.Array | None, state_in: jax.Array | None,
                  valid: jax.Array | None, documents: jax.Array | None, *, pieces: ConvPieces, has_silu: bool,
                  norm_eps: float) -> tuple[list[jax.Array], jax.Array]:
    """The conv's meaning, Dew's XLA conv's (`short_conv.xla_conv1d`, the one statement of its arithmetic):
    each piece's output and the state out `[B, W - 1, C]`, `state_in` convolved as the row's tokens before its
    first, of its first document (zero without one), `valid` and `documents` `[B, T]`. A conv whose pieces
    differ in dtype is computed in float32 (at least) and each rounded once to its own."""
    from dew.nn.kernels.short_conv import xla_conv1d

    hist = w.shape[1] - 1
    prefix = (jnp.zeros((x.shape[0], hist, x.shape[2]), x.dtype) if state_in is None
              else state_in.astype(x.dtype))
    full = jnp.concatenate([prefix, x], axis=1)
    if state_in is not None:
        x = full
        valid = None if valid is None else jnp.concatenate([jnp.ones_like(valid[:, :hist]), valid], axis=1)
        documents = None if documents is None else jnp.concatenate(
            [jnp.repeat(documents[:, :1], hist, axis=1), documents], axis=1)
    dtypes = {jnp.dtype(dtype) for _, _, dtype in pieces}
    common = dtypes.pop() if len(dtypes) == 1 else jnp.promote_types(x.dtype, jnp.float32)
    outputs = xla_conv1d(x, w, has_silu, bias, valid=None if valid is None else valid != 0,
                         segments=documents, parts=tuple((width, head or None) for width, head, _ in pieces),
                         dtype=common, eps=norm_eps)
    held = 0 if state_in is None else hist
    return ([piece[:, held:].astype(dtype) for piece, (_, _, dtype) in zip(outputs, pieces, strict=True)],
            full[:, full.shape[1] - hist:])


def _depthwise_conv1d_fwd_decomp(*operands: jax.Array, pieces: ConvPieces, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool, has_valid: bool = False,
                                 has_documents: bool = False, norm_eps: float = 1e-6,
                                 piece_heads: tuple[int, ...] | None = None, accurate: bool,
                                 uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl, piece_heads
    x, w = operands[:2]
    (bias, state_in, valid, documents), _ = _take_optional(
        operands, 2, has_bias, has_state_in, has_valid, has_documents)
    outputs, state_out = _conv_meaning(x, w, bias, state_in, valid, documents, pieces=pieces,
                                       has_silu=has_silu, norm_eps=norm_eps)
    if has_state_out:
        return (*outputs, state_out)
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


@functools.cache
def _conv_fwd_of(pieces: ConvPieces) -> Callable[..., CompositeOut]:
    """`_depthwise_conv1d_fwd_decomp` of one conv's pieces: one function a conv, so a plan (`common._plan_of`)
    and a trace each key it once."""
    return functools.partial(_depthwise_conv1d_fwd_decomp, pieces=pieces)


def _conv_attrs(pieces: ConvPieces, x: jax.Array, valid: jax.Array | None, documents: jax.Array | None,
                norm_eps: float) -> dict[str, AttrInput]:
    """A conv's attributes past a plain one's (`rime.depthwise_conv1d_*`): its pieces' heads where it has more
    than one plain piece, its masks, its norm's epsilon where a piece normalizes."""
    plain = pieces == whole_conv(x)
    return {"piece_heads": None if plain else tuple(head for _, head, _ in pieces),
            "has_valid": valid is not None or None, "has_documents": documents is not None or None,
            "norm_eps": norm_eps if any(head for _, head, _ in pieces) else None}


def depthwise_conv1d_fwd(x: jax.Array, weight: jax.Array, *, bias: jax.Array | None = None,
                         state_in: jax.Array | None = None, valid: jax.Array | None = None,
                         documents: jax.Array | None = None, pieces: ConvPieces | None = None,
                         has_silu: bool = False, has_state_out: bool = False, norm_eps: float = 1e-6,
                         accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.depthwise_conv1d_fwd` over `[B, T, C]` with `[C, W]` taps and a `[C]` bias as they are held
    (fp32 or 16-bit, widened in the launch): each piece's output (one plain piece of every channel where
    `pieces` names none; `ConvPieces`), then `state_out` where asked; `valid` and `documents` `[B, T]`
    int32."""
    pieces = whole_conv(x) if pieces is None else pieces
    ops = [a for a in (x, weight, bias, state_in, valid, documents) if a is not None]
    return _emit("rime.depthwise_conv1d_fwd", _conv_fwd_of(pieces), *ops, has_bias=bias is not None,
                 has_silu=has_silu, has_state_in=state_in is not None, has_state_out=has_state_out,
                 accurate=accurate, uses_pdl=uses_pdl,
                 **_conv_attrs(pieces, x, valid, documents, norm_eps))


def _depthwise_conv1d_bwd_decomp(*operands: jax.Array, pieces: ConvPieces, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool, has_valid: bool = False,
                                 has_documents: bool = False, norm_eps: float = 1e-6,
                                 piece_heads: tuple[int, ...] | None = None, accurate: bool,
                                 uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl, piece_heads
    x, w = operands[:2]
    dys = operands[2:2 + len(pieces)]
    (bias, state_in, dstate_out, valid, documents), _ = _take_optional(
        operands, 2 + len(pieces), has_bias, has_state_in, has_state_out, has_valid, has_documents)

    def conv(xi: jax.Array, wi: jax.Array, bi: jax.Array | None,
             si: jax.Array | None) -> tuple[list[jax.Array], jax.Array]:
        return _conv_meaning(xi, wi, bi, si, valid, documents, pieces=pieces, has_silu=has_silu,
                             norm_eps=norm_eps)

    # The gradients as the kernel writes them: each summed in float32 at the conv's own arithmetic, which
    # reads every input at least in float32, and rounded once to its operand's dtype (the input's and the
    # state's to the input's, the taps' and the bias's to their own), as the launch's formal returns state.
    wide = (x.astype(jnp.float32), w.astype(jnp.float32), None if bias is None else bias.astype(jnp.float32),
            None if state_in is None else state_in.astype(jnp.float32))
    (outputs, state_out), pulled = jax.vjp(conv, *wide)
    state_cotangent = jnp.zeros_like(state_out) if dstate_out is None else dstate_out.astype(state_out.dtype)
    dx, dw, db, dsin = pulled(([dy.astype(out.dtype) for dy, out in zip(dys, outputs, strict=True)],
                               state_cotangent))
    dsin = None if state_in is None else dsin.astype(x.dtype)
    grads = (dx.astype(x.dtype), dw.astype(w.dtype), None if bias is None else db.astype(bias.dtype), dsin)
    return tuple(grad for grad in grads if grad is not None)


@functools.cache
def _conv_bwd_of(pieces: ConvPieces) -> Callable[..., tuple[jax.Array, ...]]:
    """`_depthwise_conv1d_bwd_decomp` of one conv's pieces (`_conv_fwd_of`'s reason)."""
    return functools.partial(_depthwise_conv1d_bwd_decomp, pieces=pieces)


def depthwise_conv1d_bwd(x: jax.Array, weight: jax.Array, dy: jax.Array | Sequence[jax.Array], *,
                         bias: jax.Array | None = None, state_in: jax.Array | None = None,
                         d_state_out: jax.Array | None = None, valid: jax.Array | None = None,
                         documents: jax.Array | None = None, pieces: ConvPieces | None = None,
                         has_silu: bool = False, norm_eps: float = 1e-6, accurate: bool = False,
                         uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.depthwise_conv1d_bwd` returning `(dx, dw, [db], [dstate_in])`, `dx` and `dstate_in` in
    `x`'s dtype and `dw` and `db` in the taps' and bias's own, each summed in float32 and rounded once, from
    each piece's output gradient `dy` (one, or a sequence a piece) in its output's dtype
    (`depthwise_conv1d_fwd`'s)."""
    pieces = whole_conv(x) if pieces is None else pieces
    dys = [dy] if isinstance(dy, jax.Array) else list(dy)
    ops = [a for a in (x, weight, *dys, bias, state_in, d_state_out, valid, documents) if a is not None]
    return _emit("rime.depthwise_conv1d_bwd", _conv_bwd_of(pieces), *ops, has_bias=bias is not None,
                 has_silu=has_silu, has_state_in=state_in is not None, has_state_out=d_state_out is not None,
                 accurate=accurate, uses_pdl=uses_pdl,
                 **_conv_attrs(pieces, x, valid, documents, norm_eps))
