"""Rime's channel walks as `rime.*` composites: the diagonal recurrence `h_t = exp(g_t) h_{t-1} + x_t` a
channel (`rime.diagonal_scan`) and its reverse (`rime.diagonal_scan_bwd`), and Mamba's selective scan, a
channel's `N` states `h_t = exp(delta_t A) h_{t-1} + delta_t x_t B_t` read as `y_t = C_t . h_t + D x_t`
(`rime.selective_scan`, `rime.selective_scan_bwd`), each decomposing to its meaning a token at a time
(`rime-xla/src/stage4_walk.rs`). A log decay may serve a group of adjacent channels, `g [B, T, C / G]` (a
head's channels sharing its decay); the forward returns each span's entering states, `[B, spans, C]` (a
selective scan's `[B, spans, C, N]`) fp32 at spans of `span_tokens` tokens (Rime's layout's,
`rows_dispatch.ChannelWalk.span`), which the backward reads in the call's entering states'
place. The normalized WKV4 walk saves its carry every turn."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.mesh import MeshAxes, explicit_placement, mesh_axes, spec_partitions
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


class _Table(NamedTuple):
    """A forked selective scan's table (Rime's `WalkSlots`): its tokens' forks pairs `forks [B, T, 2]` int32
    (the one-based table slot a document's first token loads, -1 at every other token; the held slot a
    storing document's last token stores, zero elsewhere), its `held` slots' count, and what a load of a held
    slot adds to it (`offsets [B, held, N, C]`, zero: their tangent the backward's held states' gradient,
    each document's entering states' cotangent summed into the slot it took them from)."""

    forks: jax.Array
    held: int
    offsets: jax.Array | None = None


def _selective_meaning(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array,
                       skip: jax.Array, state: jax.Array, bias: jax.Array | None, starts: jax.Array | None,
                       span_tokens: int,
                       table: _Table | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The selective scan a token at a time in fp32: its step `dt`, or `softplus(dt + bias)`; a packed
    document's first token (`starts`) its write alone, selected, never a state times a zero decay. `rates`
    `[C, N]`, `skip` and `bias` `[C]` a call's, or each row's span's (`[B, spans, C, N]`, `[B, spans, C]`,
    whose gradients are then each span's share); `(y in x's dtype, final [B, C, N], each span's entering
    states [B, spans, C, N])`. A forked call (`table`, `_Table`) walks each row in one span from zero states,
    `state` its given states `[B, given, N, C]`: a document's first token takes its states up from its table
    slot, the given states then the held ones as earlier documents left them, or opens from zero states where
    it loads zero or past the table, and a storing document's last token leaves its states in its held slot;
    its third result the held states `[B, held, N, C]`. A slot holds its states a row of channels each, as
    Rime's walk lays its table (`WalkSlots`)."""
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
    cells = rates.shape[2:]
    held = 0 if table is None else table.held
    given = None if table is None else state.astype(jnp.float32)
    count = 0 if given is None else given.shape[1] + held
    if table is not None:
        # A document's first token loading no slot (zero, or past the table) opens from zero states.
        loads = table.forks[..., 0]
        firsts = firsts | ((loads >= 0) & ~((loads >= 1) & (loads <= count)))
    slot = (rows, held, *cells[::-1])
    offsets = jnp.zeros(slot, jnp.float32) if table is None or table.offsets is None else table.offsets

    def token(carried, given_t):
        h, kept = carried
        xt, st, bt, ct, at, dt_, first, *pair = given_t
        if given is not None:
            # A document's first token takes its states up from its table slot (the held ones plus `offsets`).
            load = pair[0]
            loaded = jnp.concatenate([given, kept + offsets], axis=1)
            taken = jnp.take_along_axis(loaded, jnp.clip(load - 1, 0, count - 1)[:, None, None, None], axis=1)
            taken = jnp.swapaxes(taken[:, 0], -1, -2)
            h = jnp.where(((load >= 1) & (load <= count))[:, None, None], taken, h)
        written = (st * xt)[..., None] * bt[:, None, :]
        h = jnp.where(first[:, None, None], written, jnp.exp(st[..., None] * at) * h + written)
        if held:
            left = jnp.swapaxes(h, -1, -2)[:, None]
            kept = jnp.where((jnp.arange(held) == pair[1][:, None] - 1)[:, :, None, None], left, kept)
        return (h, kept), (jnp.einsum("bcn,bn->bc", h, ct) + dt_ * xt, h)

    walked = (x32, step, b, c, rates, skip, firsts, *(() if table is None else (table.forks[..., 0],
                                                                                 table.forks[..., 1])))
    tokens = tuple(jnp.swapaxes(operand, 0, 1) for operand in walked)
    # The carry varies over every manual axis the tokens and states it reads do (a checked map's rows): a
    # forked row's from zero states.
    read = (*tokens, *(() if given is None else (given,)))
    seeds = (state.astype(jnp.float32) if given is None else jnp.zeros((rows, *cells), jnp.float32),
             jnp.zeros(slot, jnp.float32))
    carried = tuple(varying_like(seed, *read) for seed in seeds)
    (final, kept), (out, states) = jax.lax.scan(token, carried, tokens)
    if table is not None:
        return jnp.swapaxes(out, 0, 1).astype(x.dtype), final, kept
    states = jnp.swapaxes(states, 0, 1)
    spans = -(-length // span_tokens)
    exits = states[:, span_tokens - 1::span_tokens][:, :spans - 1]
    spanned = jnp.concatenate([carried[0][:, None], exits], axis=1)
    return jnp.swapaxes(out, 0, 1).astype(x.dtype), final, spanned


def _selective_operands(operands: tuple[jax.Array, ...], biased: bool, cotangents: int, slots_given: int,
                        slots_held: int):
    """A selective composite's operands by name: its seven, then (a forked backward's) the forward's held
    states, which its meaning forms again, the bias where `biased`, the starts where given, a forked call's
    forks table (`slots_given`, `slots_held`, `_Table`), and its last `cotangents` (the backward's two)."""
    x, dt, rates, b, c, skip, state = operands[:7]
    rest = list(operands[7:len(operands) - cotangents])
    forked = slots_given > 0 or slots_held > 0
    if forked and cotangents and slots_held:
        rest.pop(0)
    bias = rest.pop(0) if biased else None
    table = _Table(rest.pop(), slots_held) if forked else None
    starts = rest.pop(0) if rest else None
    return (x, dt, rates, b, c, skip, state), bias, starts, table, operands[len(operands) - cotangents:]


def _selective_scan_decomp(*operands: jax.Array, span_tokens: int, biased: bool = False,
                           uses_pdl: bool = False, slots_given: int = 0,
                           slots_held: int = 0) -> tuple[jax.Array, ...]:
    del uses_pdl
    head, bias, starts, table, _ = _selective_operands(operands, biased, 0, slots_given, slots_held)
    out, final, third = _selective_meaning(*head, bias, starts, span_tokens, table)
    return (out, final) if table is not None and not table.held else (out, final, third)


def _selective_scan_bwd_decomp(*operands: jax.Array, span_tokens: int, biased: bool = False,
                               uses_pdl: bool = False, slots_given: int = 0,
                               slots_held: int = 0) -> tuple[jax.Array, ...]:
    """The forward's meaning's gradients from the first span's entering states (a forked call's given
    states), the rates', the skip's and the bias's each span's share (the walk's: the caller sums them), and a
    forked call's held states' (`_Table.offsets`)."""
    del uses_pdl
    head, bias, starts, table, (dy, dfinal) = _selective_operands(operands, biased, 2, slots_given,
                                                                  slots_held)
    x, dt, rates, b, c, skip, entering = head
    spans = 1 if table is not None else entering.shape[1]

    def spread(parameter):
        return jnp.broadcast_to(parameter, (x.shape[0], spans, *parameter.shape))

    def walked(x, dt, rates, b, c, skip, state, offsets, *bias):
        laid = None if table is None else table._replace(offsets=offsets)
        return _selective_meaning(x, dt, rates, b, c, skip, state, bias[0] if bias else None, starts,
                                  span_tokens, laid)[:2]

    shared = (spread(rates.astype(jnp.float32)), spread(skip.astype(jnp.float32)))
    biases = () if bias is None else (spread(bias.astype(jnp.float32)),)
    state = entering if table is not None else entering[:, 0]
    offsets = jnp.zeros((x.shape[0], slots_held, *rates.shape[::-1]), jnp.float32)
    _, pulled = jax.vjp(walked, x, dt, shared[0], b, c, shared[1], state, offsets, *biases)
    dx, ddt, drates, db, dc, dskip, dstate, doffsets, *dbias = pulled(
        (dy.astype(x.dtype), dfinal.astype(jnp.float32)))
    formed = [dx.astype(x.dtype), ddt.astype(dt.dtype), drates, db.astype(b.dtype), dc.astype(c.dtype), dskip,
              dstate, *dbias, *([doffsets] if slots_held else [])]
    return tuple(formed)


def selective_scan(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array, skip: jax.Array,
                   state: jax.Array, bias: jax.Array | None = None, starts: jax.Array | None = None,
                   forks: jax.Array | None = None, *, span_tokens: int, held: int = 0,
                   uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.selective_scan`: `x` and `dt [B, T, C]`, `rates [C, N]` fp32, `b` and `c [B, T, N]` of one
    dtype, `skip [C]` fp32, `state [B, C, N]` fp32, the step's `bias [C]` fp32 (its step `softplus(dt +
    bias)`, else `dt`) and, packing documents, `starts [B, T]` int32; `(y [B, T, C] in x's dtype, final [B,
    C, N] fp32, entering [B, spans, C, N] fp32)` at spans of `span_tokens`. A forked call (`forks [B, T,
    2]` int32, each token's table slot loaded and held slot stored: Rime's `WalkSlots`) walks each row in one
    span, `state` its given states `[B, given, N, C]`; its third result its `held` slots' states `[B, held, N,
    C]`, where it holds any: a slot's states a row of channels each."""
    operands = (x, dt, rates, b, c, skip, state, *(() if bias is None else (bias,)),
                *(() if starts is None else (starts,)), *(() if forks is None else (forks,)))
    slots = {} if forks is None else {"slots_given": state.shape[1], "slots_held": held}
    return _emit("rime.selective_scan", _selective_scan_decomp, *operands, span_tokens=span_tokens,
                 biased=bias is not None, uses_pdl=uses_pdl, **slots)


def selective_scan_bwd(x: jax.Array, dt: jax.Array, rates: jax.Array, b: jax.Array, c: jax.Array,
                       skip: jax.Array, entering: jax.Array, dy: jax.Array, dfinal: jax.Array,
                       bias: jax.Array | None = None, starts: jax.Array | None = None,
                       forks: jax.Array | None = None, kept: jax.Array | None = None, *, span_tokens: int,
                       uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.selective_scan_bwd`: the forward's operands with its `entering` states in the state's
    place, `dy [B, T, C]` in x's dtype and `dfinal [B, C, N]` fp32; `(dx, ddt in dt's dtype, each span's share
    of drates [B, spans, C, N], db, dc in their dtype, each span's share of dskip [B, spans, C], dstate [B, C,
    N] and, biased, each span's share of dbias [B, spans, C])`, every state recomputed from its span's
    entering one. A forked call's (`forks`) given states `[B, given, N, C]` take the entering states' place,
    the forward's held states `kept` (where it holds any) follow them, `dstate` is the given states' gradient
    and the held ones' is its last result, each laid as its states."""
    operands = (x, dt, rates, b, c, skip, entering, *(() if kept is None else (kept,)),
                *(() if bias is None else (bias,)), *(() if starts is None else (starts,)),
                *(() if forks is None else (forks,)), dy, dfinal)
    slots = ({} if forks is None
             else {"slots_given": entering.shape[1], "slots_held": 0 if kept is None else kept.shape[1]})
    return _emit("rime.selective_scan_bwd", _selective_scan_bwd_decomp, *operands, span_tokens=span_tokens,
                 biased=bias is not None, uses_pdl=uses_pdl, **slots)


def wkv4_meaning(key: jax.Array, value: jax.Array, decay: jax.Array, bonus: jax.Array,
                 state: jax.Array, starts: jax.Array | None, *, span_tokens: int):
    """FLA's recurrent RWKV4 in the state's precision, each frame aged from the key that won it as Rime's
    walk ages it: `fma(age, decay, key)`, rounded once, so a key wins the frame here where it wins it there.
    The carry, `state`'s, the final one's and the one before each turn (the backward's checkpoint), is its
    numerator and denominator in that frame, the frame's key and the tokens it has aged since (`wkv4_carry`;
    no derivative reads the count): a walk taken up again from its carry goes on as if it had not been cut.
    A reset empties it. A tie for the new frame belongs to the key. What a token's step reads is placed alike
    first (`_walked_alike`), so the carry enters the walk placed as each step leaves it."""
    batch, length, _ = key.shape
    fresh = jnp.zeros((batch, length), bool) if starts is None else starts != 0
    along = ("rows", "time", "channels")
    key, value, fresh, decay, bonus, state = _walked_alike(
        (key, along), (value, along), (fresh, along[:2]), _channels(decay), _channels(bonus),
        (state, ("rows", None, "channels")))
    tokens = tuple(jnp.swapaxes(part, 0, 1) for part in (key, value, fresh))
    state = varying_like(state, *tokens, decay, bonus)
    rate = jnp.broadcast_to(decay, state[:, 0].shape).astype(state.dtype)

    def aged(origin, age):
        return jax.lax.fma(age.astype(state.dtype), rate, origin)

    def step(carry, token):
        k, v, first = token
        k, v = k.astype(state.dtype), v.astype(state.dtype)
        alpha, beta, top, origin, age = carry
        alpha, beta = (jnp.where(first[:, None], 0.0, x) for x in (alpha, beta))
        top, origin = (jnp.where(first[:, None], -jnp.inf, x) for x in (top, origin))
        age = jnp.where(first[:, None], 0, age)
        own = bonus + k
        tau = jnp.maximum(own, top)
        past, present = jnp.exp(top - tau), jnp.exp(own - tau)
        out = (past * alpha + present * v) / (past * beta + present)
        later = aged(origin, age + 1)
        won = k >= later
        frame = jnp.where(won, k, later)
        kept, added = jnp.exp(later - frame), jnp.exp(k - frame)
        after = (kept * alpha + added * v, kept * beta + added, frame, jnp.where(won, k, origin),
                 jnp.where(won, 0, age + 1))
        return after, (out, carry)

    def laid(carry, axis):
        alpha, beta, _, origin, age = carry
        return wkv4_carry(alpha, beta, origin, age, axis=axis)

    origin, age = state[:, 2], wkv4_ages(state)
    final, (out, before) = jax.lax.scan(step, (state[:, 0], state[:, 1], aged(origin, age), origin, age),
                                        tokens)
    checkpoints = laid([part[::span_tokens].swapaxes(0, 1) for part in before], 2)
    return out.swapaxes(0, 1).astype(jnp.result_type(key, value)), laid(final, 1), checkpoints


def _channels(x: jax.Array) -> tuple[jax.Array, tuple[str, ...]]:
    """A channel's parameter `[C]`, or a row's `[B, C]`, beside the walk's dimensions of its axes
    (`_walked_alike`)."""
    return x, ("channels",) if x.ndim == 1 else ("rows", "channels")


def _walked_alike(*operands: tuple[jax.Array, tuple[str | None, ...]]) -> list[jax.Array]:
    """Each operand, an array beside the walk's dimension each of its axes is (its rows, its time, its
    channels; None for one the walk reads whole, a carry's fields), placed at one placement of the walk where
    an Explicit axis places any of them: the rows and the channels each split as every operand splitting it
    splits it, whole where they split it apart, a mesh axis on the rows alone where both would take it
    (`dew.nn.sharding.placed_alike`'s rule); the time and every other axis whole, which a walk token by token
    goes along. A token's step then reads values placed alike and leaves its carry so (row 21104: keys whole
    beside values or documents split by rows left a carry that entered whole split), every spec is built
    from the walk's alone, so no mesh axis places two axes of one operand, and each reshard's transpose
    places its cotangent as its operand was."""
    placed = [explicit_placement(jax.typeof(x)) for x, _ in operands]
    mesh = next((each.mesh for each in placed if each is not None), None)
    if mesh is None:
        return [x for x, _ in operands]
    stood = [spec_partitions(each.spec, x.ndim) if each is not None else (None,) * x.ndim
             for (x, _), each in zip(operands, placed, strict=True)]
    walk: dict[str | None, MeshAxes] = {}
    for dimension in ("rows", "channels"):
        splits = {axes for (_, dimensions), entries in zip(operands, stood, strict=True)
                  for named, entry in zip(dimensions, entries, strict=True)
                  if named == dimension and (axes := mesh_axes(entry))}
        axes = next(iter(splits)) if len(splits) == 1 else ()
        taken = {axis for entry in walk.values() for axis in mesh_axes(entry)}
        walk[dimension] = None if not axes or taken & set(axes) else axes[0] if len(axes) == 1 else axes
    walked = []
    for (x, dimensions), entries, each in zip(operands, stood, placed, strict=True):
        held = tuple(walk.get(named) for named in dimensions)
        same = each is not None and each.mesh == mesh and held == entries
        walked.append(x if same else jax.sharding.reshard(
            x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*held))))
    return walked


def wkv4_ages(state: jax.Array) -> jax.Array:
    """A WKV4 carry's ages (`wkv4_carry`): its last part's bits, read as the unsigned count of its width."""
    return jax.lax.bitcast_convert_type(state[:, 3], _count(state.dtype))


def wkv4_carry(numerator: jax.Array, denominator: jax.Array, origin: jax.Array, age: jax.Array, *,
               axis: int = 1) -> jax.Array:
    """A WKV4 carry, its four parts stacked along `axis`: the numerator and denominator in the frame
    `fma(age, decay, origin)`, the key that frame came from, and the tokens it has aged since, an integer
    whose bits the last part holds in the others' dtype (Rime's `wkv4` carry): a float count rounds past
    2^24 tokens, and the frame it ages would round with it."""
    held = jax.lax.bitcast_convert_type(age.astype(_count(numerator.dtype)), numerator.dtype)
    return jnp.stack((numerator, denominator, origin, held), axis=axis)


def _count(dtype) -> jnp.dtype:
    """The unsigned integer of `dtype`'s width, whose bits a carry's age keeps."""
    return jnp.dtype(f"uint{jnp.dtype(dtype).itemsize * 8}")


def _wkv4_decomp(*operands: jax.Array, span_tokens: int):
    key, value, decay, bonus, state, *starts = operands
    return wkv4_meaning(key, value, decay, bonus, state, starts[0] if starts else None,
                        span_tokens=span_tokens)


def _wkv4_bwd_decomp(*operands: jax.Array, span_tokens: int):
    key, value, decay, bonus, entering, *starts, dy, dfinal = operands

    def walked(k, v, w, u, state):
        return _wkv4_decomp(k, v, w, u, state, *starts, span_tokens=span_tokens)[:2]

    # Each row returns its own decay and bonus cotangents. Their sum spans the row mesh as well. The first
    # turn's checkpoint is the entering state.
    rows = (key.shape[0], key.shape[-1])
    _, pull = jax.vjp(walked, key, value, jnp.broadcast_to(decay, rows), jnp.broadcast_to(bonus, rows),
                      entering[:, 0])
    return pull((dy, dfinal))


def wkv4(key, value, decay, bonus, state, starts, *, span_tokens: int):
    """Emit the normalized walk. Keys and values may use different storage dtypes. Its output has their
    common dtype, its final state and the entering states of its turns fp32 carries (`wkv4_carry`)."""
    operands = (key, value, decay, bonus, state, *(() if starts is None else (starts,)))
    return _emit("rime.wkv4", _wkv4_decomp, *operands, span_tokens=span_tokens)


def wkv4_bwd(key, value, decay, bonus, entering, starts, dy, dfinal, *, span_tokens: int):
    """Emit the walk back from the last state and the readouts' cotangents. Return both token gradients,
    each row's share of the parameter gradients and the entering state's cotangent."""
    operands = (key, value, decay, bonus, entering, *(() if starts is None else (starts,)), dy, dfinal)
    return _emit("rime.wkv4_bwd", _wkv4_bwd_decomp, *operands, span_tokens=span_tokens)
