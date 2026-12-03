"""A recurrence's chunk forms derived from its token update (docs/design/algebra.md §6.9, `Scan`): a state `h`
updated token by token, `h = update(h, x_t)`, read out each token, `o_t = readout(h, x_t)`.

The derivation reads the update's and the readout's jaxprs at one token as an affine map of the state by
rules (`linear_scan.parts`): a decay `D_t = exp(z_t)` (or `exp2`) on the state, a scalar or each row's own
(a per-key vector); one input `B_t (x) u_t` free of it; and corrections along the input's own vector,
reading the decayed state, `-s_t B_t (c_t^T D_t h)`. So `h_t = (I - s_t B_t c_t^T) D_t h_{t-1} + B_t u_t^T`:
the gated delta rule (a scalar decay, `s = beta`, `B = c = k`, `u = beta v`), Kimi's delta attention (a
per-key decay), or with no correction Mamba-2's state space; its corrections may read the state the token
enters, before its decay, along the input's vector or an erase's own (RWKV7's, `linear_scan.Affine.
erased_before`), through the decays a token back (`_Decays.entering_before`). The readout must contract the
state with a vector `q_t` along `B_t`'s axis, plus a part free of it. Over a chunk, with `G` the decay
exponents' inclusive prefix (per key), `Gamma[i, j, k] = exp(G_ik - G_jk)` for `j <= i` and
`gamma = exp(G)`, the inputs each token's correction leaves, `w`, solve the unit lower-triangular system
(the compact WY form, its inverse by doubling, products alone), each overlap a decayed contraction over keys
(a scalar decay's the keys' product decayed after it):

    (I + diag(s) strictly_lower(sum_k C_ik B_jk Gamma_ijk)) w = U - diag(s) (C * gamma) h_in,
    o = (Q * gamma) h_in + lower(sum_k Q_ik B_jk Gamma_ijk) w + r,
    h_out = gamma_last h_in + sum_j (B_j * exp(G_last - G_j)) w_j^T,

Mamba-2's state-space dual where no token corrects (`w = U`), derived from the token update rather than
written. The prefix is taken compensated (each partial a float and its rounding error, `compensated_add`),
and every difference of two partials from both parts: a plain prefix loses about 1e-6 of a deep decay
(ledger 2098). A chunk's adjoint (`backward`) is its token update's, replayed per chunk (`replay`, the
owner's ruling of 2026-11-07): the chunk walked token by token by the affine map's parts from the state
entering it and differentiated, each token's state cotangent erased before its decay's is formed, where the
forms' derivative cancelled independently rounded inverse, decay and readout paths (row 1966: an aligned
key's decay gradient 2.04 times the token scan's error, its exact zero lost, NaNs near float32's largest).
A token a reset marks (`Scan.reset`, a packed document's first) takes the exponent `RESET_DECAY` in place of
its own, so every decay spanning it is zero and every other its own: the forms, their merge and their
adjoint unchanged, the exponent its reset replaced given no gradient.
Every other update or readout is refused, named.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.lax import lax as lax_internal
from jax.custom_batching import custom_vmap
from jax.custom_derivatives import SymbolicZero
from jax.extend import core as jcore

from dew import _cache
from dew._cache import ALGEBRA
from dew.algebra import carry, cost, derive, linear_scan, program, ratios, scaled, terms, windows
from dew.algebra.forms import Derived, Refused, aval, environment, evaluate, scalar_case_batch
from dew.nn import float_bits, sharding
from dew.nn.derivatives import Protected, contracted, declared_tangent
from dew.nn.kernels.generation import symbolic_tangent
from dew.nn.kernels.templates.axes import laid
from dew.nn.nested import nested
from dew.nn.precision import (
    accurate_exp,
    at_least_fp32,
    compensated_add,
    renormalized_add,
    rounding_alone,
    twice_scaled,
    uncontracted,
    vanishing,
)
from dew.nn.programs import read_by

Axes = tuple[str, ...]

RESET_DECAY = -1e4
"""The exponent a reset token's decay takes in place of its own (natural or base 2): the state entering it
is multiplied by `exp(-1e4)`, which is 0 in fp32. A token's own exponent is never positive, so every span
holding a reset sums to at most this and decays to exactly 0, and a span without one never sees it. Finite,
so a span's exponent is a difference of finite partials (an infinity less an infinity is a NaN), and a
kernel's segment sums formed as a matmul against a 0/1 triangle stay finite (an infinity times 0 is a NaN);
thousands of resets in a walk's sum stay far inside fp32's range, and the compensated prefix keeps each
difference of two partials exact past them."""

State = tuple[tuple[int, ...], jnp.dtype]
"""A state's shape and dtype (`Scan.state`)."""

Reads = Literal["after", "before", "apart"]
"""Where a scan's readout reads its state (`Scan.reads`): after its token's update, as it enters, or after its
decay apart from its group's writes (`Scan.group`)."""


@dataclasses.dataclass(frozen=True)
class Scan:
    """A recurrence over its `walked` axis (time): `update(h, **token)` the state after one token,
    `readout(h, **token)` that token's output from the state after it, or where `reads` is "before" from the
    state entering it (before its decay and its write: RWKV-6's `q_t S_{t-1}`), each in plain JAX on one
    token's operands (`operands`' axes by name, the walked one dropped), the state of `state`'s shape and
    dtype.
    `reset`, where given, names an operand of `operands`, booleans along the walked axis alone that neither
    reads, marking each token a zero state enters (a packed document's first). `ranges` bounds operands by
    name, a magnitude, each element's (a sigmoid's gate 1, keys 1) or an interval (a log decay's `(-inf, 0)`),
    the range facts a reordering's new intermediates are held under (docs/design/algebra.md §6.3); an operand
    it names none of is unbounded, the state is where it names "state" (a bound on its entering value), and
    "overlap" bounds two tokens' corrections' overlap, `|s_i C_i . B_j|`, a vector bound the elementwise ones
    do not state (keys of unit norm under a write gate at most `b`: `b`, by Cauchy-Schwarz; else the
    elementwise bounds' product times the keys' count).
    Its decays (the exponentials of its update's exponents) are at most 1: its
    exponents are at most zero, as a gated recurrence's log decays are.
    Where `reads` is "apart", each token reads the state after its decay (and every earlier token's) less
    every write of its group, the `group` consecutive tokens it lies among (its own write among them, a
    group of one): Mamba-3's ranks (`group` the MIMO rank R, a token's R ranks the walked axis's R entries,
    mamba_ssm's tilelang mamba3_mimo_fwd excluding a token's whole R x R block), whose own block a model adds
    itself. A rank reading a lower rank of its own token at its gate and taking the gate's part back off
    cancelled catastrophically (one row 13 times its reference in 48 seeds, row 7402). A correction reads
    apart from a group of one alone: each token reads the state after its decay, before its own corrected
    write, its pairs with the chunk's earlier tokens' corrected writes (row 7608); a group past one beside a
    correction is refused, its tokens' writes correcting the state its group's earlier writes left.
    A `state` that is a pair of one shape and dtype is a coupled pair's (`coupled_scan`): `update((h, m),
    **token)` both states after the token and `readout((h, m), **token)` its output, their forms derived
    apart (`coupled_scan.derive_coupled`).
    Where `readout_stride` is greater than one (DeltaProduct's substeps, untied erase, row 9715), every
    `readout_stride`-th update row (`readout_stride - 1::readout_stride`) emits an output: walked operands
    read only by `readout` have length `T // readout_stride` along `walked` (with `T % readout_stride == 0`),
    while update operands keep length `T`, and the derived chunk forms, replay and backward emit and consume
    `T // readout_stride` outputs without zero-padding the reader."""

    update: Callable
    readout: Callable
    operands: Mapping[str, Axes]
    walked: str
    state: State | tuple[State, State]
    reset: str | None = None
    ranges: Mapping[str, float | tuple[float, float]] = dataclasses.field(default_factory=dict)
    reads: Reads = "after"
    group: int = 1
    readout_stride: int = 1


def _traces(declaration: Scan, names: tuple[str, ...], tokens: tuple[jax.ShapeDtypeStruct, ...]):
    """Trace the update and readout over the same token types used to key their affine parts."""
    states = declaration.state
    typed = (tuple(jax.ShapeDtypeStruct(*state) for state in states) if paired(states)
             else jax.ShapeDtypeStruct(*states))

    def trace(function):
        def named(h, *xs):
            return function(h, **dict(zip(names, xs, strict=True)))

        return jax.make_jaxpr(named)(typed, *tokens)

    with jax.disable_jit():
        return trace(declaration.update), trace(declaration.readout)


def paired(states) -> bool:
    """Whether a declaration's `Scan.state` is a pair's, two shapes and dtypes, rather than one's."""
    return len(states) == 2 and all(
        isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], tuple) for state in states)


def _token_types(declaration: Scan, names: Sequence[str], chunk: Mapping) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The operand types the token body sees, without their walked extents."""
    def token(name):
        value = chunk[name]
        axes = zip(value.shape, declaration.operands[name], strict=True)
        shape = tuple(size for size, axis in axes if axis != declaration.walked)
        return jax.ShapeDtypeStruct(shape, value.dtype, weak_type=jax.typeof(value).weak_type)

    return tuple(map(token, names))


def derive_scan(declaration: Scan, *, saturation: program.Saturation,
                splits_held: int = derive.FORMS_HELD) -> Derived:
    """`declaration`'s chunk forms (the module's account), split into what every chunk computes at once and
    what its carry computes in sequence (`carry.split`, under `saturation`'s limits, the latest `splits_held`
    contexts' and shapes' splits kept: the bound `derive.FORMS_HELD` sets a declaration's forms, given apart
    only so a test reaches eviction without 65 derivations, never a knob to tune): `init(shapes)` a zero state
    and no decay, `prepare(chunk)` a chunk's values that read no state (`Prepared`), `step(state, prepared)`
    the state after the chunk, `mapped(prepared, state)` the chunk's outputs from the state entering it,
    `merge(a, b)` two consecutive walks' states joined (the later walk's from zero), `finish(state, operands)`
    the final state; `replay(chunk, h)` the chunk walked token by token from the state `h` entering it, its
    outputs and the state leaving it (`_replayed`), and `backward(chunk, state, d_state, d_outputs)` its
    derivative, the chunk's adjoint: the cotangent of the state entering it and of each operand but the
    reset's. `prepare(chunk, window=(origin, through))` prepares a document's segment of the chunk, a
    memory entering its token `origin` and its state left after `through` (`_windowed`: every other token
    the identity, its resets cleared), whose `mapped` and `step` from that memory are the segment's
    outputs and the state it leaves, as a forked walk loads and stores a document's memory mid-chunk: its
    values differ from the chunk's in content alone, so one split serves both (the split's key is its
    operands' shapes). `replay` and `backward` take a walk's own hooks around each token (`walked`,
    `_replayed`), `backward`'s with the cotangent of what the walk carries after the chunk, and give its
    cotangent before it besides. Refused (`Refused`) where the update or the readout is not of the module's
    form. `init(shapes)`
    given a chunk's operands (or their shapes and dtypes) starts a walk that merges (`Walk`), its transfer
    carried where its tokens correct the state; given none, one that steps alone. `prepare`, `step`, `mapped`
    and `merge` each take a mainloop's issuer, `issue(role, lhs, rhs)` (`lhs @ rhs`), which makes every matrix
    product of the forms, each by its role: `scores`, `gram`, `inverse_merge`, `apply` and `carry` prepared;
    `correct` and `carry` stepped (`carry.CARRY_ROLES`); `readout_memory` and `readout_local` mapped
    (`carry.EMIT_ROLES`); `transfer_compose` (a chunk's prepared transition on the transfer, and two transfers
    joined), `transfer_apply` and `transfer_decay` (`rhs * lhs`, a decay's column scale, the one role no
    product) forming and joining a walk's transfer. The same forms without one take Dew's products, the
    portable route's; a chunk's transition, which a walk that carries its transfer composes (`prepare(chunk,
    transition=True)`), is always Dew's, formed chunk-parallel."""
    if declaration.readout_stride < 1:
        raise Refused(f"a readout stride of {declaration.readout_stride} must be at least 1")
    if paired(declaration.state):
        if declaration.readout_stride != 1:
            raise Refused("a coupled pair's scan does not support readout_stride > 1")
        from dew.algebra.coupled_scan import derive_coupled

        return derive_coupled(declaration, saturation=saturation)
    names = tuple(name for name in declaration.operands if name != declaration.reset)
    shape, dtype = _keyed_state(declaration)

    # The token's affine map by its operands' types and what its derivation reads where it runs
    # (`derive.context`: the mesh, the target, the numerics, the matmul precision its products' parameters
    # hold), its e-graph saturated once for each, the latest `derive.FORMS_HELD` kept.
    decomposed: collections.OrderedDict = collections.OrderedDict()

    def affine_of(chunk: Mapping):
        tokens = _token_types(declaration, names, chunk)
        return _cache.holding(decomposed, (tokens, derive.context()), lambda: linear_scan.parts(
            *_traces(declaration, names, tokens), saturation), derive.FORMS_HELD)

    # A walk's decay and state carried in its chunks' accumulation (`parts`' float32 at least; a float64
    # state's, float64), the state rounded to its declared dtype once, at the finish: a 16-bit state carried
    # as declared left each chunk wider than it entered.
    carried = at_least_fp32(jnp.dtype(dtype))

    def init(shapes):
        empty = jnp.zeros((shape[0],), carried), jnp.zeros(shape, carried)
        if not shapes:
            return empty
        affine = affine_of(shapes)
        corrected = affine.correction is not None
        across = None if affine.across is None else jnp.zeros((shape[1],), carried)
        return Walk(*empty, jnp.eye(shape[0], dtype=carried) if corrected else None, across)

    splits: collections.OrderedDict = collections.OrderedDict()  # the least recently prepared first

    def prepare(chunk, issue=None, transition: bool = False, window=None):
        return _prepare_chunk(declaration, names, shape, carried, affine_of(chunk), chunk, saturation,
                              splits, splits_held, issue, transition, window)

    def mapped(prepared, state, kept=None, issue=None):
        # Dew's products where no mainloop issues them (`_issued`): the portable math's; `kept` None.
        (outputs,) = prepared.split.emit(prepared.values[1], state[1], issue or _issued)
        entering = prepared.entering
        return outputs if entering is None else _entered(outputs, entering, prepared.values_read, state[1])

    def merge(a, b, operands, issue=None):
        del operands
        return _merged(a, b, None if issue else carried, issue or _issued)

    def finish(state, operands):
        del operands
        return state[1].astype(dtype)

    def replay(chunk, h, walked=None):
        # Hooks load the document's own memory where a reset would have zeroed it.
        read = declaration if walked is None else _unreset(declaration)
        return _replayed(read, names, affine_of(chunk), chunk, h, walked)

    return Derived(init, _stepped, merge, finish, mapped,
                   {"rounding": "compensated prefix", "walked": declaration.walked},
                   functools.partial(_replay_backward, replay, names), prepare, replay=replay)


def _prepare_chunk(declaration: Scan, names: Sequence[str], shape: tuple[int, int], carried, affine, chunk,
                   saturation: program.Saturation, splits: collections.OrderedDict, splits_held: int,
                   issue, transition: bool, window) -> Prepared:
    """Prepare one chunk (or `window` segment) into its carry split and optional transition."""
    read = declaration if window is None else _unreset(declaration)
    parts, held_scale = _token_parts(read, names, affine, chunk)
    if window is not None:
        parts = _windowed(parts, window, readout_stride=read.readout_stride)
    exponent, *values = parts
    decays = _started(_decays(exponent, affine.base2), None if read.reset is None else chunk[read.reset])
    natural = _walked(exponent, affine.base2)
    tokens, entering = _read_entering(read, chunk, dict(zip(TOKENS, values, strict=True)))
    apart = _apart(declaration, affine, tokens["B"].shape[0])
    stride = _readout_stride(declaration, affine, tokens["B"].shape[0])
    extents = linear_scan.Extents(tokens["B"].shape[0], shape[0], shape[1], exponent.shape[-1],
                                  affine.values_read, apart, affine.across is not None, affine.before,
                                  affine.erase is not None, readout_stride=stride)
    corrected = affine.correction is not None
    if held_scale is not None:
        split = _unlanded_split(extents, corrected=corrected, base2=affine.base2, scale=held_scale)
        given, entering = (tokens, decays, entering, _token_factors(exponent, affine.base2)), None
    else:
        form = _form(extents, corrected, saturation)
        # The largest values that read no state: operands of the function the carry reads.
        held = _prepared(form, tokens, decays, issue or _issued)
        given = (*_flat_decays(decays), *(tokens[name] for name in TOKENS), *held.values())
        # A split is priced and traced in its own target, precision, numerics and mesh.
        avals = tuple(jax.ShapeDtypeStruct(v.shape, v.dtype, weak_type=jax.typeof(v).weak_type)
                      for v in given)
        key = (derive.context(), affine.update, affine.readout, extents, avals)
        split = _cache.holding(splits, key, lambda: _split(
            declaration, names, chunk, affine, form, tuple(held), avals,
            jax.ShapeDtypeStruct(shape, carried), extents.tokens, saturation), splits_held)
    across = _walked(tokens["E"], affine.base2) if extents.across else None
    prepared = Prepared((natural, split.prepare(*given, issue=issue or _issued)), split, corrected,
                        entering=entering, values_read=affine.values_read, across=across)
    if not (corrected and transition):
        return prepared
    return dataclasses.replace(prepared, transition=_transition(prepared, jnp.zeros(shape, carried)))


def _keyed_state(declaration: Scan) -> tuple:
    """A declaration's one state's shape and dtype, refused unless it is keys by values."""
    shape, dtype = declaration.state
    if len(shape) != 2:
        raise Refused("a state of rank other than two (keys by values) has no chunk form here")
    return shape, dtype


def _unreset(declaration: Scan) -> Scan:
    """`declaration` with no reset, as a window takes it: disables the reset effect while leaving any
    walked reset operand in `operands` as an update-rate clock."""
    return dataclasses.replace(declaration, reset=None)


def _replay_backward(replay: Callable, names: Sequence[str], chunk, state, d_state, d_outputs, walked=None):
    """A chunk's adjoint (`derive_scan`'s `backward`) through its token walk (`replay`): the cotangent of the
    state entering it and of each operand but the reset's, and with a walk's hooks (`walked`, theirs and the
    cotangent of what the walk carries after the chunk) the cotangent of what it carries before."""
    # The reset's booleans held, no operand of the derivative.
    operands = {name: chunk[name] for name in names}
    if walked is None:
        _, pullback = jax.vjp(lambda h, operands: replay({**chunk, **operands}, h), state[1], operands)
        return pullback((d_outputs, d_state))
    before, after, carried, d_carried = walked
    _, pullback = jax.vjp(lambda h, operands, carried: replay({**chunk, **operands}, h,
                                                               (before, after, carried)),
                          state[1], operands, carried)
    return pullback((d_outputs, d_state, d_carried))


def _apart(declaration: Scan, affine, tokens: int) -> int:
    """The tokens of the group a readout reads apart from (`Scan.group`, 0 where it reads after its write or
    before its token): refused where its tokens correct the state in a group past one (`Scan.reads`), a chunk
    of `tokens` cuts a group (its memory would hold its own group's earlier writes), or a group of more than
    one token is declared beside another readout, which reads none of it (train 1004's review F3), or its
    update decays the state along its values too (`linear_scan.Parts.across`), whose apart state no form
    decays along them; and an erase along a vector of its own (`linear_scan.Parts.erase`) beside a readout
    along the values or apart from its writes, which no form takes: refused here, which preparing and
    replaying a chunk both ask."""
    if affine.erase is not None and (affine.values_read or declaration.reads == "apart"):
        raise Refused("an erase along a vector of its own beside a readout along the values or apart from "
                      "its group's writes has no chunk form here")
    if declaration.reads == "apart" and affine.across is not None:
        raise Refused("a readout apart from its group's writes beside a decay along the state's values has "
                      "no chunk form here")
    if declaration.reads != "apart":
        if declaration.group != 1:
            raise Refused(f"a group of {declaration.group} tokens under a readout {declaration.reads!r} its "
                          "token: a group is what a readout apart from its writes reads none of")
        return 0
    if affine.correction is not None and declaration.group != 1:
        raise Refused(f"a readout apart from a group of {declaration.group} tokens' writes under a "
                      "correction has no chunk form here: a group of one alone")
    if declaration.group < 1 or tokens % declaration.group:
        raise Refused(f"a chunk of {tokens} tokens cuts a group of {declaration.group}")
    return declaration.group


def _readout_stride(declaration: Scan, affine, tokens: int) -> int:
    """Validate `Scan.readout_stride` against `affine` and chunk length `tokens` (row 9715)."""
    stride = declaration.readout_stride
    if stride < 1:
        raise Refused(f"a readout stride of {stride} must be at least 1")
    if stride == 1:
        return 1
    if declaration.reads != "after":
        raise Refused(f"readout_stride={stride} requires reads='after', not {declaration.reads!r}")
    if affine.values_read or affine.across is not None:
        raise Refused(f"readout_stride={stride} beside a readout along values or value decay has no chunk "
                      "form")
    if tokens % stride:
        raise Refused(f"a chunk of {tokens} tokens is not divisible by readout_stride={stride}")
    return stride


def _stepped(state, prepared: Prepared, issue=None):
    """A walk's state after a prepared chunk and what it keeps for the chunk's outputs (`derive_scan`'s
    `step`, `Derived`'s scans): its decay summed, its state the chunk's carry from it, and where the walk
    carries its transfer, the chunk's transition composed on it; a single state keeps nothing (None)."""
    decay, h = state[:2]
    natural, values = prepared.values
    (leaving,) = prepared.split.carry(values, h, issue)
    decay = _held(decay + natural.astype(decay.dtype))
    if not isinstance(state, Walk):
        return (decay, leaving), None
    if prepared.corrected and state.transfer is None:
        raise Refused("a walk started for tokens that do not correct the state steps a chunk whose do")
    if state.transfer is not None and prepared.transition is None:
        raise Refused("a walk that carries its transfer steps a chunk prepared without its transition "
                      "(`prepare(chunk, transition=True)`)")
    transfer = (None if state.transfer is None
                else (issue or _issued)("transfer_compose", prepared.transition, state.transfer))
    return Walk(decay, leaving, transfer, _summed(state.across, prepared.across)), None


def _at_token(declaration: Scan, names: Sequence[str], affine, token: Mapping, *,
              update_only: bool = False) -> tuple:
    """One token's exponent and the affine map's parts at it (`_token`, or `_update_token` where
    `update_only`), `token` its operands without the walked axis, the exponent in float32 at least: a
    narrower prefix loses a decay's digits to its partials' magnitude, and float16's overflows past six
    resets (65504); a reset token's decay `RESET_DECAY`."""
    extract = _update_token if update_only else _token
    exponent, *values = extract(affine, *token_terms(affine, tuple(token[name] for name in names)))
    exponent = exponent.astype(at_least_fp32(exponent.dtype))
    if declaration.reset is not None:
        exponent = jnp.where(token[declaration.reset], RESET_DECAY, exponent)
    return exponent, *values


def _readout_at_token(names: Sequence[str], affine, token: Mapping) -> tuple:
    """One readout row's reader `Q` and free readout `R` (`_readout_token`)."""
    return _readout_token(affine, *token_terms(affine, tuple(token[name] for name in names)))


def _walked_tokens(declaration: Scan, chunk: Mapping) -> tuple[dict, dict]:
    """`chunk`'s operands split by the walked axis: those along it, the axis first, a token each; and those
    with none (a rate, a skip), every token's."""
    along = {name: jnp.moveaxis(chunk[name], axes.index(declaration.walked), 0)
             for name, axes in declaration.operands.items() if declaration.walked in axes}
    return along, {name: chunk[name] for name in declaration.operands if name not in along}


def _split_walked(declaration: Scan, names: Sequence[str], affine, chunk: Mapping) -> tuple:
    """Partition walked operands into update-rate (`T`), readout-only (`T // stride`), and unused sets."""
    along, every = _walked_tokens(declaration, chunk)
    stride = declaration.readout_stride
    if stride == 1:
        count = next(iter(along.values())).shape[0]
        return along, {}, {}, every, {}, set(along), count
    update_live = read_by(affine.update.jaxpr, affine.update.jaxpr.outvars)
    readout_live = read_by(affine.readout.jaxpr, affine.readout.jaxpr.outvars)
    update_names = {names[i] for i, v in enumerate(affine.update.jaxpr.invars[1:]) if v in update_live}
    update_names |= {name for name in along if name not in names}
    readout_names = {names[i] for i, v in enumerate(affine.readout.jaxpr.invars[1:]) if v in readout_live}
    update_along = {n: v for n, v in along.items() if n in update_names}
    readout_only = {n: v for n, v in along.items() if n in readout_names and n not in update_names}
    dead_along = {n: v for n, v in along.items() if n not in update_names and n not in readout_names}
    if not update_along:
        raise Refused(f"readout_stride={stride} requires at least one walked update operand")
    counts = {operand.shape[0] for operand in update_along.values()}
    if len(counts) != 1:
        raise Refused(f"walked update operands have mismatched lengths: {sorted(counts)}")
    (count,) = counts
    _readout_stride(declaration, affine, count)
    readouts = count // stride
    for name, operand in readout_only.items():
        if operand.shape[0] != readouts:
            raise Refused(f"readout operand {name!r} has walked length {operand.shape[0]}, "
                          f"expected {readouts} for readout_stride={stride} over {count} update tokens")
    placeholders = {n: jnp.zeros(v.shape[1:], v.dtype)
                    for n, v in (*readout_only.items(), *dead_along.items())}
    return update_along, readout_only, dead_along, every, placeholders, readout_names, count


def _token_parts(
    declaration: Scan, names: Sequence[str], affine, chunk: Mapping,
) -> tuple[tuple, np.floating | None]:
    """A chunk's parts and its held subnormal reader scale, if any."""
    update_along, readout_only, dead_along, every, placeholders, readout_names, count = _split_walked(
        declaration, names, affine, chunk)
    stride = declaration.readout_stride
    if stride == 1:
        parts = jax.vmap(lambda tok: _at_token(declaration, names, affine, {**tok, **every}))(update_along)
    else:
        exponent, b, u, strength, c, across, erase = jax.vmap(
            lambda tok: _at_token(declaration, names, affine, {**tok, **every, **placeholders},
                                  update_only=True))(update_along)
        readout_along = {**{n: v[stride - 1::stride] for n, v in update_along.items() if n in readout_names},
                         **readout_only}
        readout_pad = {n: jnp.zeros(v.shape[1:], v.dtype)
                       for n, v in (*update_along.items(), *dead_along.items()) if n not in readout_names}
        q, r = jax.vmap(
            lambda tok: _readout_at_token(names, affine, {**tok, **every, **readout_pad}),
            axis_size=count // stride)(readout_along)
        parts = (exponent, b, u, strength, c, q, r, across, erase)
    reader = parts[1 + TOKENS.index("Q")]
    held = subnormal_reader_scale(affine.reader_scale, jnp.result_type(affine.reader_scale, reader))
    return (parts if held is not None else _with_reader_scale(affine, parts)), held


def _with_reader_scale(affine, parts: tuple) -> tuple:
    """The chunk forms' reader includes its scalar, as their products and range bounds read it."""
    exponent, b, u, strength, c, q, r, across, erase = parts
    return exponent, b, u, strength, c, affine.reader_scale * q, r, across, erase


def _windowed(parts: tuple, window, *, readout_stride: int = 1) -> tuple:
    """A chunk's token parts (`_token_parts`) with every token outside `window` (`(origin, through)`, its
    first and last, inclusive) the identity token: exponent 0 (a unit decay), no input, correction, reader or
    free readout, so its update leaves the state as it was and its output is zero."""
    origin, through = window
    place = jnp.arange(parts[0].shape[0])
    inside = (place >= origin) & (place <= through)
    readout_inside = inside if readout_stride == 1 else inside[readout_stride - 1::readout_stride]
    readout_places = {1 + TOKENS.index("Q"), 1 + TOKENS.index("R")}
    return tuple(
        jnp.where((readout_inside if index in readout_places else inside).reshape(
            -1, *([1] * (jnp.ndim(part) - 1))), part, 0)
        for index, part in enumerate(parts))


def _replayed(declaration: Scan, names: Sequence[str], affine, chunk: Mapping, h, walked=None) -> tuple:
    """`chunk` walked token by token from the state `h` entering it by the affine map's parts at each token
    (`_at_token`): `(outputs, h)`, each token's output and the state leaving the chunk, in the state's
    carried dtype. A scalar decay follows the transition, so its cotangent reads the corrected state; a
    per-key decay's correction and update read one decayed state, `D h`, so a state's cotangent meets the
    decay once, summed before it does. The scalar reader contracts each outer product before it is formed,
    so its gradient's tangent avoids a state's overflowing unscaled contraction. A token whose exponent
    vanishes (a reset's, `RESET_DECAY`) enters a zero state, selected, so no NaN of the state before it
    reaches the one after (row 1966's overflow orders). Each token's parts are formed inside its step
    (`_at_token`), as the token's own update forms them: a factor applied to an operand (a reader's scale,
    a write's gate) then meets the operand's cotangent inside the step, so a second derivative applies it
    before the step's products, never after them, which near float32's largest overflowed (row 5426).
    The chunk's shared operands (`every`) are laid a copy a token, so their cotangents leave the scan a
    token each and are summed outside it, as fla sums RWKV6's bonus gradient (chunk_rwkv6's du): closed
    over, the scan's reverse added them a token at a time in its carry, 1.67 times fla's error from
    float64.

    A walk's own hooks (`walked`, `(before, after, carried)`) take part in the tokens' steps:
    `before(t, h, carried)` the state token `t` enters and the walk's own values (a forked walk's document
    taking its memory up from its table), `after(t, h, carried)` its values after the token (a document
    leaving its memory in a slot); then `(outputs, h, carried)`."""
    if declaration.readout_stride > 1:
        return _replayed_strided(declaration, names, affine, chunk, h, walked)
    along, every = _walked_tokens(declaration, chunk)
    count = next(iter(along.values())).shape[0]
    along.update({name: jnp.broadcast_to(value, (count, *value.shape)) for name, value in every.items()})

    group = _apart(declaration, affine, count)

    def token(carry, step):
        h, apart, index = carry
        z, b, u, strength, c, q, r, across, erase = _at_token(declaration, names, affine, step)
        # A token that reads the state entering it (`Scan.reads`) reads it before its decay and its write: a
        # reset's zero, any other's whole, a decay that vanishes at this token erasing nothing it reads.
        entering = None
        if declaration.reads == "before":
            read = h if declaration.reset is None else jnp.where(step[declaration.reset], 0.0, h)
            entering = _read(read, q, affine.values_read, affine.reader_scale) + r
        # A correction reading the state the token enters (`linear_scan.Parts.before`) reads a document's
        # start's zero and a key whose decay alone vanishes whole, as its forms read them (`_started`).
        entered = (None if not affine.before else h if declaration.reset is None
                   else jnp.where(step[declaration.reset], 0.0, h))
        _, cut = vanished(z, affine.base2)
        h = jnp.where(cut[:, None], 0.0, h)
        scale = affine.reader_scale
        split_read = subnormal_reader_scale(scale, jnp.result_type(scale, q)) is not None
        decay = (_token_factors(z, affine.base2) if split_read
                 else jnp.broadcast_to(_exp(affine.base2, z), (h.shape[0],)))
        factors = jax.tree.map(lambda factor: factor[:, None], decay)
        if affine.across is not None:
            # A decay along the values too (two-sided GLA's, `D h E`), at most 1 each.
            h = h * _exp(affine.base2, across)[None, :]
        if group:
            # A token apart from its group's writes reads the state its group entered, decayed by every token
            # since it: the group's first takes the state as it enters (`h`, its vanishing decay's zero).
            apart = jnp.where(index % group == 0, h, jnp.where(cut[:, None], 0.0, apart))
            apart = _scaled(apart, factors)
            entering = _read(apart, q, affine.values_read, affine.reader_scale) + r
        h, output = _replay_step(h, b, u, strength, c, erase, entered, decay, factors, affine, split_read,
                                 (q, r))
        return (h, apart, index + 1), output if entering is None else entering

    # The state carried in the type its update's parts widen it to (`_carry_type`, the token loop's), its
    # token's parts typed from the operands' token shapes and types, so a walk of no tokens is one too.
    def carry_typed(step):
        z, b, u, strength, c, _, _, across, erase = _at_token(declaration, names, affine, step)
        return jnp.zeros((), _carry_type(h, z, b, u, strength, c, across, erase))

    one = {name: jax.ShapeDtypeStruct(x.shape[1:], x.dtype, weak_type=jax.typeof(x).weak_type)
           for name, x in along.items()}
    carried = jax.eval_shape(carry_typed, one).dtype
    h = h.astype(carried)
    if walked is None:
        (h, _, _), outputs = lax.scan(token, (h, h, 0), along)
        return outputs, h
    before, after, own = walked

    def hooked(state, step):
        # A document's memory taken up at its first token, which begins a group (a position's ranks, a
        # group, are one document's), so its group's state is that memory (`token`'s `apart`).
        ((h, apart, index), own), (t, step) = state, step
        h, own = before(t, h, own)
        (h, apart, index), output = token((h.astype(carried), apart, index), step)
        return ((h, apart, index), after(t, h, own)), output

    ((h, _, _), own), outputs = lax.scan(hooked, ((h, h, 0), own), (jnp.arange(count), along))
    return outputs, h, own


def _replay_step(h, b, u, strength, c, erase, entered, decay, factors, affine, split_read: bool,
                 readout: tuple | None = None):
    """One token's state update and optional readout (`readout` is `(q, r)`), shared by `_replayed` and
    `_replayed_strided` so every precision split stays identical."""
    scale, along = affine.reader_scale, affine.values_read
    if affine.before:
        # The correction reads the state the token enters, before its decay (RWKV7's erase); its adjoint
        # meets the entering state's cotangent beside the decay's, mirrored. The token's own update, its
        # write less its erase (along its own vector, `linear_scan.Parts.erase`, where it has one, else
        # its write's), is read apart from the state it enters, whose decay a read along the keys takes
        # on the query, as the decode step reads them (`dew.nn.kernels.recurrence.update`): read through
        # the decayed state's own rounding, a packed additive erase's worst gradient row was 2.7 times
        # the decode step's (jsf-assoc3).
        correction = jnp.sum(c[:, None] * entered, axis=0)
        erased = (erase if affine.erase is not None else b)[:, None] * (strength * correction)[None, :]
        update = b[:, None] * u[None, :] - erased
        if readout is None:
            return _scaled(h, factors) + update, None
        q, r = readout
        if along or split_read:
            h = _scaled(h, factors) + update
            return h, _read(h, q, along, scale) + r
        output = _read(h, _scaled(q, decay), along, scale) + _read(update, q, along, scale) + r
        return _scaled(h, factors) + update, output
    if not affine.per_key:
        correction = jnp.sum(c[:, None] * h, axis=0)
        transitioned = _scaled(h - b[:, None] * (strength * correction)[None, :], factors)
        h = transitioned + b[:, None] * u[None, :]
        if readout is None:
            return h, None
        return h, (_read(transitioned, readout[0], along, scale)
                   + _read((b, u), readout[0], along, scale) + readout[1])
    decayed = _scaled(h, factors)
    correction = jnp.sum(c[:, None] * decayed, axis=0)
    h = decayed + b[:, None] * (u - strength * correction)[None, :]
    return (h, None) if readout is None else (h, _read(h, readout[0], along, scale) + readout[1])


def _replayed_strided(declaration: Scan, names: Sequence[str], affine, chunk: Mapping, h,
                      walked=None) -> tuple:
    """`_replayed` for `Scan.readout_stride > 1` (row 9715): updates `stride` times per logical token."""
    update_along, readout_only, dead_along, every, placeholders, _, count = _split_walked(
        declaration, names, affine, chunk)
    stride = _readout_stride(declaration, affine, count)
    _apart(declaration, affine, count)
    readouts = count // stride
    update_along = {**update_along,
                    **{name: jnp.broadcast_to(val, (count, *val.shape)) for name, val in every.items()}}
    grouped = {n: v.reshape(readouts, stride, *v.shape[1:]) for n, v in update_along.items()}
    one = {n: jax.ShapeDtypeStruct(x.shape[1:], x.dtype, weak_type=jax.typeof(x).weak_type)
           for n, x in (*update_along.items(), *readout_only.items(), *dead_along.items())}
    scale = affine.reader_scale
    reader_dtype = jax.eval_shape(lambda step: _readout_at_token(names, affine, step)[0], one).dtype
    split_read = subnormal_reader_scale(scale, jnp.result_type(scale, reader_dtype)) is not None
    carried = jax.eval_shape(
        lambda step: jnp.zeros((), _carry_type(
            h, *_at_token(declaration, names, affine, step, update_only=True))), one).dtype
    h = h.astype(carried)

    def advance(h, sub, readout_step=None):
        z, b, u, strength, c, _, erase = _at_token(declaration, names, affine, {**placeholders, **sub},
                                                   update_only=True)
        entered = (None if not affine.before else h if declaration.reset is None
                   else jnp.where(sub[declaration.reset], 0.0, h))
        _, cut = vanished(z, affine.base2)
        h = jnp.where(cut[:, None], 0.0, h)
        decay = (_token_factors(z, affine.base2) if split_read
                 else jnp.broadcast_to(_exp(affine.base2, z), (h.shape[0],)))
        factors = jax.tree.map(lambda factor: factor[:, None], decay)
        readout = (None if readout_step is None
                   else _readout_at_token(names, affine, {**placeholders, **sub, **readout_step}))
        return _replay_step(h, b, u, strength, c, erase, entered, decay, factors, affine, split_read, readout)

    if walked is None:
        def plain_group(h, inputs):
            substeps, readout_step = inputs
            h, _ = lax.scan(lambda state, sub: (advance(state, sub)[0], None),
                            h, jax.tree.map(lambda x: x[:-1], substeps))
            return advance(h, jax.tree.map(lambda x: x[-1], substeps), readout_step)

        h, outputs = lax.scan(plain_group, h, (grouped, readout_only))
        return outputs, h

    before, after, own = walked

    def hooked_group(state, inputs):
        h, own = state
        row, substeps, readout_step = inputs
        base = row * stride

        def hooked_sub(inner, step):
            ih, iown = before(step[0], inner[0], inner[1])
            ih, _ = advance(ih.astype(carried), step[1])
            return (ih, after(step[0], ih, iown)), None

        (h, own), _ = lax.scan(hooked_sub, (h, own),
                               (base + jnp.arange(stride - 1), jax.tree.map(lambda x: x[:-1], substeps)))
        last = base + stride - 1
        h, own = before(last, h, own)
        h, output = advance(h.astype(carried), jax.tree.map(lambda x: x[-1], substeps), readout_step)
        return (h, after(last, h, own)), output

    (h, own), outputs = lax.scan(hooked_group, (h, own), (jnp.arange(readouts), grouped, readout_only))
    return outputs, h, own


@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=["values", "transition", "entering", "across"],
                   meta_fields=["split", "corrected", "values_read"])
@dataclasses.dataclass(frozen=True)
class Prepared:
    """A chunk's values that read no state (`carry.Split.prepare`), batched as a walk computes them for every
    chunk at once, the split that reads them and whether its tokens correct the state (static); where they
    do, the chunk's transition (`transition`, keys by keys: its carry's linear part, `_transition`), which a
    walk that merges composes into its transfer."""

    values: tuple
    split: carry.Split
    corrected: bool
    transition: jax.Array | None = None
    entering: tuple | None = None
    """Where its tokens read the state entering them (`Scan.reads`), its first token's reader and every
    token's part free of the state, which its outputs take (`derive_scan`'s `mapped`); else None."""
    values_read: bool = False
    """Whether its readout reads the state along its values (`linear_scan.Parts.values_read`)."""
    across: jax.Array | None = None
    """Where its update decays the state along its values (`linear_scan.Parts.across`), the chunk's whole
    decay along them in natural units, which a walk that merges sums (`Walk.across`); else None."""


def rotated(x, cos, sin, *, axis: int = -1):
    """`x` with each adjacent pair `(2j, 2j + 1)` of its first `2 A` entries along `axis`, the complex number
    `x_2j + i x_2j+1`, multiplied by `cos_j + i sin_j` (`cos`, `sin` `[..., A]`, broadcast against `x`'s pairs
    with `axis` moved last), the rest as given: a turned state's rotation (`Hooks.turns`), RoPE's adjacent
    pairs' arithmetic (`dew.nn.rope.rotate`), on every pair's row at once."""
    from dew.nn import rope

    moved = jnp.moveaxis(x, axis, -1)
    pairs = cos.shape[-1]
    rows = moved.reshape(-1, moved.shape[-1])
    cos, sin = (jnp.broadcast_to(part, (*moved.shape[:-1], pairs)).reshape(-1, pairs) for part in (cos, sin))
    return jnp.moveaxis(rope.rotate(rows, cos, sin, pairs="adjacent").reshape(moved.shape), -1, axis)


def turned(x, turn, *, axis: int = -1):
    """`x` turned by `turn` `[..., A]` (`Hooks.turns`): each of its first `A` pairs along `axis` times
    `e^{-i turn}`, `(a, b) -> (a cos + b sin, b cos - a sin)` (`rotated`), at any size of turn its
    backend's sine and cosine take (their full-range reduction)."""
    return rotated(x, jnp.cos(turn), -jnp.sin(turn), axis=axis)


def within_pi(turns):
    """Each turn as an angle within pi of zero (a turned call's frames take them so,
    `templates.recurrence.turned.frames`): itself where it is, else read back from its rotation (`atan2` of
    its sine and cosine, their backend's full-range reduction), so a prefix of them stays within its `n pi`
    however far a turn reaches. Summed whole, a turn of 2^26 left every later prefix 2.4e-7 radians off, a
    double float's precision there (the chunk's final state 6 times the token scan's worst row); taken off
    by 2 pi's float32 pair, a turn of 2^127 overflowed its product's split (NaN), and one of 2^50 drifted
    7.7 radians by the pair's own rounding."""
    return jnp.where(jnp.abs(turns) <= np.pi, turns, jnp.arctan2(jnp.sin(turns), jnp.cos(turns)))


def rotation(high, low) -> tuple[jax.Array, jax.Array]:
    """`(cos, sin)` of the angle `high + low` (a double float, a chunk's prefix of turns within pi of zero,
    `within_pi`), the rotation by it composed of its two parts' (`e^{i hi} e^{i lo}`), each unit: read as
    `cos(high) - low sin(high)`, a low part past a radian left the rotation's magnitude 1.41."""
    cos, sin, cos_low, sin_low = jnp.cos(high), jnp.sin(high), jnp.cos(low), jnp.sin(low)
    return cos * cos_low - sin * sin_low, sin * cos_low + cos * sin_low


def _read_entering(declaration: Scan, chunk: Mapping, tokens: dict) -> tuple[dict, tuple | None]:
    """A chunk's token values (`TOKENS`) as the after-forms read them, and what its outputs take besides
    (`Prepared.entering`), None where each token reads the state after it. A token that reads the state
    entering it (`Scan.reads`) reads the one the token before it left: the forms' reader of each token its
    next token's (none where that one enters a zero state, a reset's) and no part free of the state, so each
    form's output is the next token's; the first token's reader, whose read of the state entering the chunk
    `_entered` makes, and every token's free part, which it adds."""
    if declaration.reads != "before":
        # An apart readout's forms are the after-forms', each pairing apart (`_apart`).
        return tokens, None
    readers = tokens["Q"]
    if declaration.reset is not None:
        readers = jnp.where(_walked_tokens(declaration, chunk)[0][declaration.reset][:, None], 0, readers)
    following = jnp.concatenate([readers[1:], jnp.zeros_like(readers[:1])])
    return {**tokens, "Q": following, "R": jnp.zeros_like(tokens["R"])}, (readers[0], tokens["R"])


def _entered(outputs, entering: tuple, values_read: bool, h, *, scale: float | np.floating = 1.0):
    """A chunk's outputs whose tokens read the state entering them (`_read_entering`, its `entering`): the
    forms' outputs each the next token's, the first token's read of the state `h` entering the chunk before
    them, and every token's part free of the state added."""
    reader, free = entering
    first = _read(h, reader, values_read, scale)
    return jnp.concatenate([first[None].astype(outputs.dtype), outputs[:-1]]) + free


def _read(h, reader, values_read: bool, scale: float | np.floating, *, row_sum: bool = False):
    """A scaled read along the state's keys or values, its rank-one part contracted before it is formed."""
    # The coupled token's ordinary read is a sum of elementwise products, not a dot.
    if row_sum and subnormal_reader_scale(scale, jnp.result_type(scale, reader)) is None:
        return jnp.sum((scale * reader)[:, None] * h, axis=0)
    dtype = np.asarray(scale).dtype if isinstance(scale, np.floating) else None
    if isinstance(h, tuple):
        left, right = h
        return (_scaled_contract("j,j,i->i", scale, dtype)(reader, right, left) if values_read
                else _scaled_contract("i,i,j->j", scale, dtype)(reader, left, right))
    return (_scaled_contract("j,ij->i", scale, dtype)(reader, h) if values_read
            else _scaled_contract("i,ij->j", scale, dtype)(reader, h))


class Walk(NamedTuple):
    """A derived scan's state that merges (`derive_scan`'s `init` given a chunk's operands): its decay (the
    exponent sum per key in natural units), its state from the one entering it (zero), and where its tokens
    correct the state its transfer, the keys-by-keys matrix it applied to the entering state, else None (the
    decay's diagonal)."""

    decay: jax.Array
    h: jax.Array
    transfer: jax.Array | None
    across: jax.Array | None = None
    """Where its update decays the state along its values too, its exponent sum per value in natural units;
    else None."""


def _merged(a, b, carried, issue: Callable) -> Walk:
    """Two consecutive walks' states joined (`derive_scan`'s `merge`), the later's from zero applying its
    transfer to the state before it: its decay per key (its exponent sum in natural units) where no token
    corrects the state, else the transfer it carried; each in `carried`, the walks' accumulation dtype (as
    `issue` makes them where `carried` is None: a mainloop's issuer, its products float32 and its operands
    its own, each touched by it alone)."""
    if not (isinstance(a, Walk) and isinstance(b, Walk)):
        raise Refused("a merge of walks init did not start from their operands' shapes")
    entered = a.h if b.across is None else scaled_exp(a.h, b.across[None, :])
    if b.transfer is None:
        h = scaled_exp(entered, b.decay[:, None]) + b.h
        transfer = None if a.transfer is None else scaled_exp(a.transfer, b.decay[:, None])
    else:
        h = issue("transfer_apply", b.transfer, entered) + b.h
        transfer = (issue("transfer_decay", accurate_exp(a.decay), b.transfer) if a.transfer is None
                    else issue("transfer_compose", b.transfer, a.transfer))
    across = _summed(a.across, b.across)
    if carried is None:
        return Walk(_held(a.decay + b.decay), h, transfer, across)
    return Walk(_held(a.decay + b.decay), h.astype(carried),
                None if transfer is None else transfer.astype(carried), across)


def _summed(a, b):
    """Two walks' exponent sums along the state's values (`Walk.across`), None the identity's: a walk that
    decays none composes with one that does as the zero sum."""
    if a is None or b is None:
        return b if a is None else a
    return _held(a + b.astype(a.dtype))


def _transition(prepared: Prepared, h: jax.Array) -> jax.Array:
    """The chunk's transition (keys by keys): its carry's linear part in the state (`jax.linearize` at a
    state `h`, the carry affine in it) over the identity's columns a state's width at a time, Dew's products,
    prepared for every chunk at once."""
    keys, width = h.shape
    _, linear = jax.linearize(lambda state: prepared.split.carry(prepared.values[1], state)[0], h)
    blocks = -(-keys // width)
    padded = jnp.pad(jnp.eye(keys, dtype=h.dtype), ((0, 0), (0, blocks * width - keys)))
    columns = jax.vmap(linear, in_axes=1, out_axes=1)(padded.reshape(keys, blocks, width))
    return columns.reshape(keys, blocks * width)[:, :keys]


TOKENS = ("B", "U", "s", "C", "Q", "R", "E", "A")
"""A token's values (`_token`'s), as the chunk's form names them (`linear_scan.Chunk.token`): "E" its
exponents along the state's values (`linear_scan.Parts.across`), zero where its update decays none; "A" its
erase's own vector (`linear_scan.Parts.erase`), zero where its corrections run along "B"."""


def _form(extents: linear_scan.Extents, corrected: bool,
          saturation: program.Saturation) -> linear_scan.Form:
    """The chunk's form at its extents, derived by the identities of affine scans within `saturation`'s limits
    and extracted by the
    work-span model under XLA's schedule (`linear_scan.derive`) on the target the trace compiles for, which
    prices the forms (`cost.pricing_key`, `cost.product_work`): different prices require a new derivation. Its
    products are priced at the precision they run at (`_portable`'s, IEEE float32 whatever the configured
    one), so the configured precision is no fact of the form."""
    return _derived_form(extents, corrected, cost.pricing_key(cost.target()), ALGEBRA.value.checked,
                         saturation)


@functools.cache
def _derived_form(extents: linear_scan.Extents, corrected: bool, target, checked: bool,
                  saturation: program.Saturation) -> linear_scan.Form:
    """`_form`'s, once for each of its facts, `checked` whether the extractor oracle holds its extraction
    (`Passes.checked`)."""
    from dew.nn.kernels import recurrence_algebra

    return linear_scan.derive(extents, corrects=corrected, schedule=cost.fused(target),
                              precision=recurrence_algebra.STATE_PRECISION, saturation=saturation,
                              checked=checked)


def _magnitude(bound: float | tuple[float, float] | None) -> float | None:
    """A declared range's magnitude (`Scan.ranges`): a magnitude itself, an interval its endpoints' larger."""
    return None if bound is None else max(map(abs, bound)) if isinstance(bound, tuple) else bound


def _split(declaration: Scan, names: Sequence[str], chunk: Mapping, affine, form: linear_scan.Form,
           held: tuple, avals: tuple, state: jax.ShapeDtypeStruct, chunk_size: int,
           saturation: program.Saturation) -> carry.Split:
    """The chunk function's split (`carry.split`) at its operand types, its decays, tokens and the form's
    values that read no state (`held`, prepared), its operands bounded as the declaration ranges them
    (`_ranges`), a solve's inverse by its bound."""
    if linear_scan.looped((form.outputs, form.state)):
        return _looped_split(form, held, affine.values_read, affine.base2)
    ranges = _ranges(declaration, names, chunk, affine, chunk_size)
    bound = ranges.pop("inverse", None)
    ranges.update({DECAYS + len(TOKENS) + place: bound for place, node in enumerate(held)
                   if bound is not None and linear_scan.inverse(node)})
    return carry.split(functools.partial(_chunk, form, held, affine.values_read, affine.base2), state, avals,
                       (1,),
                       saturation=saturation, ranges=ranges,
                       state_range=_magnitude(declaration.ranges.get("state")))


def _looped_split(form: linear_scan.Form, held: tuple, values_read: bool, base2: bool) -> carry.Split:
    """A form that runs the token loop split by its construction, never by extraction: every value it reads
    but the state's is a token's or a decay's, so what it prepares is the chunk function's operands, and its
    carry and its emitted outputs each run the chunk function (`_chunk`, the loop a scan of one token's step)
    from the state entering the chunk. Its chunk function unrolled was a chain of every token's step, which
    the split's e-graph saturated and extracted whole: a 256-token chunk's 6,917 equations, 20 minutes, and
    egglog's extraction past Python's stack (row 7201)."""
    return _direct_split(lambda prepared, h: _chunk(form, held, values_read, base2, h, *prepared))


def _unlanded_split(extents: linear_scan.Extents, *, corrected: bool, base2: bool,
                    scale: float | np.floating) -> carry.Split:
    """Keep a subnormal reader scale in each read, not in the prepared query vector."""
    def run(prepared, prepared_state):
        tokens, decays, entering, steps = prepared
        across = _exp(base2, tokens["E"]) if extents.across else None
        out, h = _looped(tokens, decays, prepared_state, tokens["U"], corrected=corrected,
                         values_read=extents.values_read, apart=extents.apart, across=across,
                         before=extents.before, erased=extents.erased,
                         readout_stride=extents.readout_stride, reader_scale=scale, token_decays=steps)
        if entering is not None:
            out = _entered(out, entering, extents.values_read, prepared_state, scale=scale)
        return out, h

    return _direct_split(run)


def _direct_split(ran: Callable) -> carry.Split:
    """A token loop reads its operands and entering state without a derived carry split."""
    def prepare(*given, issue=None):
        del issue
        return given

    def carried(prepared: tuple, h, issue=None) -> tuple:
        del issue
        return (ran(prepared, h)[1],)

    def emitted(prepared: tuple, h, issue=None) -> tuple:
        del issue
        return (ran(prepared, h)[0],)

    return carry.Split(prepare, carried, emitted)


def _ranges(declaration: Scan, names: Sequence[str], chunk: Mapping, affine,
            chunk_size: int) -> dict:
    """The chunk function's operands' ranges (`_chunk`'s, `carry.split`'s): its decays at most 1, each token
    value's (`_token`'s) as the declared operands bound it (`terms.Region`'s magnitudes), and the solve's
    inverse's entries' bound under "inverse" (`prepare` places it); a value an unbounded operand's has
    none."""
    tokens = _token_types(declaration, names, chunk)

    def scaled_parts(*xs):
        return _with_reader_scale(affine, _token(affine, *token_terms(affine, xs)))[1:]

    closed = jax.make_jaxpr(scaled_parts)(*tokens)
    declared = {index: declaration.ranges[name] for index, name in enumerate(names)
                if name in declaration.ranges}
    region = terms.region(closed, declared)
    bounded = {}
    for index, (output, literal) in enumerate(zip(region.outputs, region.literal_outputs, strict=True)):
        if output is None:
            # A literal output (a delta rule's unit correction scale) bounds itself.
            bounded[DECAYS + index] = float(np.max(np.abs(np.asarray(literal, np.float64))))
            continue
        magnitude = region.magnitudes.get(terms.key(output))
        if magnitude is not None:
            # No bound where it passes float64's range (a step of 2**1023 declared, `prepare`'s values).
            bounded[DECAYS + index] = math.inf if magnitude >= 1024 else 2.0 ** magnitude
    # The solve's inverse less its diagonal: the inverse of a unit lower-triangular matrix whose entries
    # are at most `a` in magnitude is at most `(1 + a)^(C - 1)` (by induction on the substitution); its
    # entries `s_i C_i . B_j` (an erase of its own's `s_i C_i . A_j`, `linear_scan.Parts.erase`) times a
    # decay at most 1, a contraction over the keys: at most the declared overlap (`Scan.ranges`' "overlap",
    # the writes' keys', which bounds no erase), else the corrections' elementwise bounds' product times the
    # keys' count (two tokens of 16 keys each element at most 1 overlap by 16).
    places = TOKENS
    tokens_at = {name: DECAYS + place for place, name in enumerate(places)}
    along = "B" if affine.erase is None else "A"
    entry = _magnitude(declaration.ranges.get("overlap")) if along == "B" else None
    if entry is None and all(tokens_at[name] in bounded for name in (along, "s", "C")):
        at = places.index(along)
        vector = region.outputs[at]
        keys = math.prod(np.shape(region.literal_outputs[at]) if vector is None else region.shape(vector))
        entry = bounded[tokens_at["s"]] * bounded[tokens_at["C"]] * bounded[tokens_at[along]] * keys
    if entry is not None:
        # No bound where it passes float64's range (16 unit keys over 256 tokens: 17**255).
        power = max(chunk_size - 1, 0) * math.log2(1.0 + entry)
        bounded["inverse"] = math.inf if power >= 1024 else 2.0 ** power
    return {**dict.fromkeys(range(DECAYS), 1.0), **bounded}


def _chunk(form: linear_scan.Form, held: tuple, values_read: bool, base2: bool, h, *operands):
    """A chunk's outputs and the state it leaves, from the state `h` entering it, its decays (`_Decays`'
    leaves, each at most 1), its tokens' values (`_token`'s, `TOKENS`) and the form's prepared values
    (`held`'s nodes, `_prepared`): the extracted form evaluated (`_evaluated`), its readout along the state's
    values where `values_read`, its decays along the values (`linear_scan.Chunk.across`) of its tokens'
    exponents "E" (`exp2` where `base2`), which `carry.split` splits."""
    decays, values = _decays_from(operands[:DECAYS]), operands[DECAYS:]
    tokens = dict(zip(TOKENS, values[:len(TOKENS)], strict=True))
    known = {terms.key(node): value for node, value in zip(held, values[len(TOKENS):], strict=True)}
    # The language's own products (`_plain`), which the split's forms name and issue themselves
    # (`carry.split`'s roles): a declared product's tangent in this trace reads the state opaquely.
    return (_evaluated(form.outputs, tokens, decays, h, known, _plain, values_read=values_read,
                       apart=form.apart, base2=base2, across=form.across, before=form.before,
                       erased=form.erased, readout_stride=form.readout_stride),
            _evaluated(form.state, tokens, decays, h, known, _plain, values_read=values_read,
                       apart=form.apart, base2=base2, across=form.across, before=form.before,
                       erased=form.erased, readout_stride=form.readout_stride))


def _plain(name: str, left, right):
    """A chunk's products as the language's plain ones, `dot_general`s, as the trace `carry.split` derives
    from takes them (`_chunk`): a mainloop's forms issue every product themselves (its roles); where none
    issues it, the portable walk's, the split's evaluator takes the product at the precision this trace
    states (`forms.evaluator`'s `float32_dot_general`), the portable math's (`_portable`): stated nowhere,
    the walk's state products ran at JAX's configured precision, TF32 on an A100 (M-JS-96). `float32_matmul`
    here traced a float64 run's product inside a protected span the language cannot read, and the split
    refused the state it read (Kimi Linear's float64 truth)."""
    del name
    from dew.nn.kernels import recurrence_algebra

    return jnp.matmul(left, right, precision=recurrence_algebra.STATE_PRECISION)


def _prepared(form: linear_scan.Form, tokens: Mapping, decays: _Decays, issue: Callable) -> dict:
    """The form's largest values that read no state but its tokens and decays (a solve's inverse, a gram,
    a token decayed), by node, evaluated, each product `issue`'s (`_evaluated`)."""
    known: dict = {}
    nodes = linear_scan.prepared((form.outputs, form.state))
    return {node: _evaluated(node, tokens, decays, None, known, issue, readout_stride=form.readout_stride)
            for node in nodes}


def _evaluated(node, tokens: Mapping, decays: _Decays, h, known: dict, issue: Callable | None = None, *,
               values_read: bool = False, apart: int = 0, base2: bool = False, across: bool = False,
               before: bool = False, erased: bool = False, readout_stride: int = 1):
    """A node of the chunk's language (`linear_scan.Chunk`) at the chunk's tokens, decays and entering state
    `h`, each node once (`known`, by node), each matrix product `issue(role, lhs, rhs)`'s (`_issued`, Dew's,
    where none is given): a pair's scores (`scores`) or a strict gram (`gram`), the inverse's doubling
    (`inverse_merge`), an application (`apply`) and a write's `Kᵀ V` (`carry`). A token loop's reads are
    apart from its group's writes where `apart` (`Scan.group`). Where the form decays the state along its
    values (`across`), its decays along them are the tokens' exponents "E"'s (`_decays`, `exp2` where
    `base2`; `linear_scan.Chunk.across_prefix`), and its token loop's each token's own. Its token loop's
    corrections read the state a token enters where `before` (`linear_scan.Parts.before`)."""
    issue = issue or _issued

    Chunk = linear_scan.Chunk
    named = terms.key(node)
    if named in known:
        return known[named]

    def of(child):
        return _evaluated(child, tokens, decays, h, known, issue, values_read=values_read, apart=apart,
                          base2=base2, across=across, before=before, erased=erased,
                          readout_stride=readout_stride)

    if (args := terms.args_of(node, Chunk.token)) is not None:
        value = tokens[terms.text(args[0])]
    elif terms.args_of(node, Chunk.entering) is not None:
        value = h
    elif (args := terms.args_of(node, Chunk.decay)) is not None:
        part = terms.text(args[0])
        if part.endswith("_readout"):
            base = getattr(decays, part.removesuffix("_readout"))
            value = jax.tree.map(lambda x: x[readout_stride - 1::readout_stride], base)
        else:
            value = getattr(decays, part)
    elif terms.args_of(node, Chunk.across_prefix) is not None:
        value = _decays(tokens["E"], base2)
    elif (args := terms.args_of(node, Chunk.across)) is not None:
        value = getattr(of(args[1]), terms.text(args[0]))
    elif (args := terms.args_of(node, Chunk.loop)) is not None:
        value = _looped(tokens, decays, h, of(args[0]), corrected=True, values_read=values_read, apart=apart,
                        before=before, erased=erased, readout_stride=readout_stride)
    elif (args := terms.args_of(node, Chunk.plain)) is not None:
        value = _looped(tokens, decays, h, of(args[0]), corrected=False, values_read=values_read,
                        apart=apart, across=_exp(base2, tokens["E"]) if across else None,
                        readout_stride=readout_stride)
    elif (args := terms.args_of(node, Chunk.pair)) is not None:
        value = (of(args[0]), of(args[1]))
    elif (args := terms.args_of(node, Chunk.outputs)) is not None:
        value = of(args[0])[0]
    elif (args := terms.args_of(node, Chunk.state)) is not None:
        value = of(args[0])[1]
    elif (args := terms.args_of(node, Chunk.gram)) is not None:
        # Through decays a token back (`between_before`), a pair factors at the reference's next row.
        through = terms.args_of(args[3], Chunk.decay)
        part = None if through is None else terms.text(through[0])
        strided_per_key = part == "between_readout" and decays.between.shape[-1] > 1
        between = decays.between if strided_per_key else of(args[3])
        value = _paired(of(args[0]), of(args[1]), between, issue, _pairing_role(args[0]),
                        apart=terms.integer(args[2]), back=part == "between_before",
                        stride=readout_stride if part == "between_readout" else 1)
    elif (args := terms.args_of(node, Chunk.spread)) is not None:
        value = spread(of(args[0]), of(args[1]), of(args[2]), of(args[3]), issue=issue)
    elif (args := terms.args_of(node, Chunk.weighed)) is not None:
        # Each pair's score times the earlier token's values decayed to the reader along them, summed.
        value = _each_decayed(of(args[0]), of(args[1]), of(args[2]))
    elif (args := terms.args_of(node, Chunk.applied)) is not None:
        value = issue("apply", of(args[1]), of(args[0]).T)
    elif (value := _elementwise(node, of)) is not None:
        pass
    elif (args := terms.args_of(node, Chunk.matmul)) is not None:
        # The chunk's scores (a pairing of its tokens through their decays, not the solve's) applied to its
        # tokens' values is its local readout, `readout_local` (`carry.EMIT_ROLES`), as the hand form's.
        pairing = terms.args_of(args[0], Chunk.gram)
        local = pairing is not None and _pairing_role(pairing[0]) == "scores"
        value = issue("readout_local" if local else "apply", of(args[0]), of(args[1]))
    elif (args := terms.args_of(node, Chunk.written)) is not None:
        value = issue("carry", _scaled(of(args[0]), of(args[2])).T, of(args[1]))
    elif (args := terms.args_of(node, Chunk.doubled)) is not None:
        # Differentiated by its own rule where Dew's products make it (`_lowered`); a mainloop's are forward.
        value = _lowered(of(args[0])) if issue is _issued else _doubled(of(args[0]), issue)
    elif (args := terms.args_of(node, Chunk.substituted)) is not None:
        value = _substituted(of(args[0]), of(args[1]))
    else:
        raise Refused(f"a chunk form's node of no evaluation: {node}")
    known[named] = value
    return value


def _elementwise(node, of: Callable):
    """`node`'s value where it is elementwise in its operands (`of`'s values) or a decay's scaling of them;
    None for any other."""

    Chunk = linear_scan.Chunk
    if (args := terms.args_of(node, Chunk.rows)) is not None:
        return of(args[1])[:, None] * of(args[0])
    if (args := terms.args_of(node, Chunk.times)) is not None:
        # The decay (or the values' decay, `across`) on the right, the value it scales on the left.
        first_decays = terms.args_of(args[0], Chunk.decay) is not None
        value, decay = (of(args[1]), of(args[0])) if first_decays else (of(args[0]), of(args[1]))
        # A decay across a document's start (`_crossed`) takes its factor out by select before the product,
        # so a memory past the largest read before its reset is no 0 times inf, nor its gradient (row 8560);
        # a live span's that underflows multiplies as the recurrence does, a split decay's factors in turn.
        if first_decays or terms.args_of(args[1], Chunk.decay) is not None:
            value = jnp.where(_crossed(decay.first if isinstance(decay, _Split) else decay), 0.0, value)
        return _scaled(value, decay)
    if (args := terms.args_of(node, Chunk.plus)) is not None:
        return of(args[0]) + of(args[1])
    if (args := terms.args_of(node, Chunk.minus)) is not None:
        return of(args[0]) - of(args[1])
    if (args := terms.args_of(node, Chunk.decayed)) is not None:
        # A state carried across a document's start taken out by select before its decay, as `times` takes
        # a read's: a memory past the largest before the reset is no 0 times inf.
        whole = of(args[1])
        crossed = _crossed(whole.first if isinstance(whole, _Split) else whole)
        state = jnp.where(crossed[:, None], 0.0, of(args[0]))
        return _scaled(state, jax.tree.map(lambda x: x[:, None], whole))
    if (args := terms.args_of(node, Chunk.columns)) is not None:
        return _scaled(of(args[0]), jax.tree.map(lambda x: x[None, :], of(args[1])))
    return None


def _looped(tokens: Mapping, decays: _Decays, h, values, *, corrected: bool, values_read: bool = False,
            apart: int = 0, across=None, before: bool = False, erased: bool = False,
            readout_stride: int = 1, reader_scale: float | np.floating | None = None,
            token_decays: _Split | None = None):
    """The token loop over the chunk, a scan of one token's step (its decay `exp(z_t)` the pair of it and the
    token before, `between[t, t - 1]`, the first's `entering[0]`): its outputs, a row a token (or every
    `readout_stride` updates), and the state it leaves, each token's read apart from its group's writes where
    `apart` (`Scan.group`), its corrections reading the state it enters where `before`
    (`linear_scan.Parts.before`), erasing along their own vector where `erased` (`linear_scan.Parts.erase`).
    Split by its construction (`_looped_split`), never unrolled into an e-graph."""
    B, s, C, Q, R = (tokens[name] for name in ("B", "s", "C", "Q", "R"))
    A = tokens["A"] if erased else B
    count = B.shape[0]
    if token_decays is None:
        between = decays.between[jnp.arange(1, count), jnp.arange(count - 1)]
        first = _scaled(1.0, jax.tree.map(lambda x: x[:1], decays.entering))
        stepped = jnp.concatenate([first, between])
    else:
        stepped = token_decays
    leading = stepped.first if isinstance(stepped, _Split) else stepped
    # A decay along the values too (each token's gates [C, V]).
    valued = jnp.ones((count, values.shape[-1]), leading.dtype) if across is None else across
    h = h.astype(_carry_type(h, leading, B, values, s, C, valued, A))
    # The decays a token back, cut where a document starts alone (`_decays_value`): what a correction reading
    # the state a token enters reads it through.
    back = jnp.concatenate([_scaled(1.0, jax.tree.map(lambda x: x[:1], decays.entering_before)),
                            decays.between_before[jnp.arange(1, count), jnp.arange(count - 1)]])

    def update_state(carry, token):
        h, held, index = carry
        decay, b, strength, c, value, along, a, started = token
        # Read before the decay where the token's corrections read the state it enters, as the replay reads
        # it: a document's start's zero, a key whose decay alone vanishes whole.
        entered = (_portable(c[None, :], jnp.where(_crossed(started)[:, None], 0.0, h))
                   if corrected and before else None)
        # A cut key's state selected out before its decay, so a memory past the largest before a document's
        # start is no 0 times inf.
        leading = decay.first if isinstance(decay, _Split) else decay
        h = jnp.where(_crossed(leading)[:, None], 0.0, h)
        factors = jax.tree.map(lambda part: part[:, None], decay)
        held = _scaled(jnp.where(index % apart == 0, h, held) if apart else h, factors)
        h = _scaled(h, factors) * along[None, :]
        if corrected:
            h = h - strength * a[:, None] * (_portable(c[None, :], h) if entered is None else entered)
        h = h + b[:, None] * value[None, :]
        return (h, held, index + 1)

    def read_state(carry, q, r):
        h, held, _ = carry
        read_from = held if apart else h
        if reader_scale is not None:
            read = _read(read_from, q, values_read, reader_scale)
        else:
            read = (_portable(read_from, q[:, None])[:, 0] if values_read
                    else _portable(q[None, :], read_from)[0])
        return read + r

    updates = (stepped, B, s, C, values, valued, A, back)
    if readout_stride == 1:
        def step(carry, token):
            *update_args, q, r = token
            carry = update_state(carry, tuple(update_args))
            return carry, read_state(carry, q, r)

        (h, _, _), outputs = lax.scan(step, (h, h, 0), (*updates, Q, R))
        return outputs, h

    readouts = count // readout_stride
    grouped = jax.tree.map(lambda x: x.reshape(readouts, readout_stride, *x.shape[1:]), updates)

    def group_step(carry, token):
        substeps, q, r = token
        carry, _ = lax.scan(lambda inner, sub: (update_state(inner, sub), None), carry, substeps)
        return carry, read_state(carry, q, r)

    (h, _, _), outputs = lax.scan(group_step, (h, h, 0), (grouped, Q, R))
    return outputs, h


def _carry_type(h, *parts) -> jnp.dtype:
    """The type a token walk carries its state in, the token loop's and the replay's alike: the state's and
    its update's parts' (each token's decay, input and values, its correction's strength and vector, its
    decay along the values and its erase's vector; its readout's none), float32 at least, so operands wider
    than the state widen it once (a float32 state's walk over float64 operands, x64's)."""
    return at_least_fp32(jnp.result_type(h, *parts))


def _substituted(lower, given):
    """`(I + lower)^-1 given` by forward substitution, `lower` strictly lower: a row a step, each reading the
    rows before it."""
    def row(index, solved):
        return solved.at[index].set(given[index] - _portable(lower[index][None, :], solved)[0])

    return lax.fori_loop(0, given.shape[0], row, jnp.zeros_like(given))


def _update_token(parts: linear_scan.Parts, shape: tuple, along: Callable) -> tuple:
    """One token's update-only parts: `(exponent, B, U, s, C, across, erase)`."""
    carried = at_least_fp32(aval(parts.update.jaxpr.invars[0]).dtype)
    keys, values = shape
    B, U = along(parts.left, keys), along(parts.right, values)
    corrects = parts.correction is not None
    # A correction `B (X^T D h)` is the transition's `-s B C^T D h`: `C = -X`, of unit strength.
    C = -along(parts.correction, keys) if corrects else jnp.zeros_like(B)
    s = jnp.asarray(1.0 if corrects else 0.0, carried)
    exponent = along(parts.exponent, keys if parts.per_key else 1)
    across = jnp.zeros((values,), carried) if parts.across is None else along(parts.across, values)
    erase = jnp.zeros_like(B) if parts.erase is None else along(parts.erase, keys)
    return exponent, B, U, s, C, across, erase


def _readout_token(parts: linear_scan.Parts, shape: tuple, along: Callable) -> tuple:
    """One token's readout-only parts: `(Q, R)`."""
    keys, values = shape
    reader, out = (values, keys) if parts.values_read else (keys, values)
    return along(parts.reader, reader), along(parts.free, out)


def _token(parts: linear_scan.Parts, shape: tuple, along: Callable) -> tuple:
    """One token's exponent, input vector `B` and values `U`, correction strength `s` and vector `C`, reader
    `Q`, free readout `R` (zeros where the readout has none) and exponent along the values `E` (zeros where
    its update decays none, `linear_scan.Parts.across`): the affine map's parts
    (`linear_scan.Parts`) at the token's values, each in float32 at least."""
    exponent, B, U, s, C, across, erase = _update_token(parts, shape, along)
    Q, R = _readout_token(parts, shape, along)
    return exponent, B, U, s, C, Q, R, across, erase


def token_terms(parts, token: tuple, states: int = 1) -> tuple[tuple[int, ...], Callable]:
    """The state's shape and `along(term, extent)`: a term of the update's or readout's parts free of the
    state (`linear_scan.Parts`', `Coupled`'s) at one token's values, `[extent]` in float32 at least, its
    traced programs evaluated from `states` zero states (a pair's two) and `token`."""
    shape = aval(parts.update.jaxpr.invars[0]).shape
    zero = jnp.zeros(shape, aval(parts.update.jaxpr.invars[0]).dtype)
    carried = at_least_fp32(zero.dtype)  # the parts' constants': a float64 run's are float64
    envs: dict = {}

    def read(index: int):
        source = parts.atoms[index]
        traced, atom, indexer = source.traced, source.atom, source.index
        if isinstance(atom, jcore.Literal):
            literal = jnp.asarray(atom.val)
            return literal if indexer is None else literal[indexer]
        env = envs.get(id(traced))
        if env is None:
            env = envs[id(traced)] = environment(traced, (*(zero,) * states, *token), {})
        if atom not in env:
            evaluate(traced, env, read_by(traced.jaxpr, {atom}))
        value = env[atom] if indexer is None else env[atom][indexer]
        return value if source.narrow_power else value.astype(at_least_fp32(value.dtype))

    def along(term, extent: int | None):
        """`term`'s value broadcast to `[extent]`, or as it is where `extent` is None (a scalar)."""
        value = linear_scan.value_of(term, read, shape[0], carried)
        value = value.astype(at_least_fp32(value.dtype))
        if extent is None:
            return value
        return jnp.broadcast_to(jnp.reshape(value, (-1,)) if jnp.ndim(value) == 2 else value, (extent,))

    return shape, along


def subnormal_reader_scale(scale: float | np.floating, dtype) -> np.floating | None:
    """The typed scale to hold apart if multiplying it into the reader could flush it."""
    if jnp.issubdtype(dtype, jnp.floating) and 0 < abs(float(scale)) < float(jnp.finfo(dtype).tiny):
        return dtype.type(scale)
    return None


def _subnormal_contract(axes: Sequence[str], output: str, operands: tuple, scale, dtype):
    """Contract operands and a subnormal scale as unlanded factors, not as an underflowed input."""
    reduced = tuple(dict.fromkeys(tag for used in axes for tag in used if tag not in output))
    layout = (*output, *reduced)
    factors = [laid(operand.astype(dtype), used, layout)
               for used, operand in zip(axes, operands, strict=True)]
    factors.append(jnp.asarray(np.asarray(scale, dtype)))
    over = tuple(range(len(output), len(layout)))
    terms = ((1.0, tuple(("v", i) for i in range(len(factors)))),)
    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), over=over, ieee_products=True)
    value = ratios.ratio(factors, form)
    return jnp.squeeze(value, axis=over) if over else value


@functools.cache
def _scaled_contract(subscripts: str, scale: float | np.floating, scale_dtype: np.dtype | None):
    """A multilinear contraction whose transposes apply its scalar before their products. Equal-valued
    literals of different dtypes promote differently, so the cache keeps their dtype too."""
    from jax.custom_derivatives import SymbolicZero

    from dew.nn.kernels import generation
    from dew.nn.sharding import varied_alike

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")

    def value(*operands):
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        first = jnp.result_type(factor, operands[0])
        if subnormal_reader_scale(scale, first) is not None:
            return _subnormal_contract(axes, output, operands, scale, jnp.result_type(factor, *operands))
        return _portable_einsum(subscripts, factor * operands[0], *operands[1:])

    def tangent(primals, tangents):
        out = value(*primals)
        live = tuple(index for index, part in enumerate(tangents) if not isinstance(part, SymbolicZero))
        if not live:
            return out, jnp.zeros_like(out)
        moving = tuple(tangents[index] for index in live)

        def applied(held, directions):
            if len(axes) == len(live) == 2:
                return _joint_tangent(subscripts, scale, scale_dtype)(held, directions)
            return sum(rule(*(direction if at == index else part for at, part in enumerate(held)))
                       for index, direction in zip(live, directions, strict=True))

        def pulled(held, cotangent):
            cotangents = []
            for index in live:
                others = tuple(part for at, part in enumerate(held) if at != index)
                remaining = [axis for at, axis in enumerate(axes) if at != index]
                transposed = ",".join((*remaining, output)) + "->" + axes[index]
                # A strong scalar can widen a contraction whose operand's cotangent stays narrower.
                cotangents.append(_scaled_contract(transposed, scale, scale_dtype)(
                    *others, cotangent).astype(held[index].dtype))
            return tuple(cotangents)

        return out, generation.linear_map(applied, pulled, primals, moving)

    rule = contracted("test_the_chunked_delta_rule_holds_every_order")(
        declared_tangent(Protected(), value, tangent, symbolic_zeros=True))

    def contraction(*operands):
        # The casts' transposes sum a varying cotangent back to each whole operand.
        return rule(*varied_alike(operands))

    return contraction


@functools.cache
def _joint_tangent(subscripts: str, scale: float | np.floating, scale_dtype: np.dtype | None) -> Callable:
    """The tangent of a two-operand `_scaled_contract` moving at both, at its operands `held` along their
    `directions`: one contraction of its two terms (each a direction in its operand's place, the other operand
    held) laid side by side along a label of their own, so their products sum once, where each term's own
    contraction rounded apart and their sum cancelled (a replay's read of its state where both its reader and
    the state move: Mamba-3's chunked forward mode 1.54 to 1.56 times its token recurrence's error under the
    gate's unfused compile, the 0.12.1 pin). The side-by-side contraction is `_scaled_contract`'s own, so its
    scalar meets the first operand before its products. Its own derivative is its terms' taken apart
    (`generation.symbolic_tangent`), so a held operand's zero direction never meets an infinite factor. Terms
    an Explicit mesh places apart at one operand (a direction split where its operand is whole) are taken
    apart as well: laid side by side, the one array would need one placement of them."""
    from dew.nn.kernels import generation
    from dew.nn.sharding import explicit_placement

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")
    label = next(tag for tag in "klmnopqrstuvwxyz" if tag not in subscripts)
    beside = _scaled_contract(",".join(axis + label for axis in axes) + "->" + output, scale, scale_dtype)
    rule = _scaled_contract(subscripts, scale, scale_dtype)

    def terms(held, directions):
        return [[direction if at == index else part for at, part in enumerate(held)]
                for index, direction in enumerate(directions)]

    def apart(held, directions):
        return sum(rule(*term) for term in terms(held, directions))

    def joined(held, directions):
        slots = [[term[at] for term in terms(held, directions)] for at in range(len(axes))]
        if any(len({explicit_placement(jax.typeof(part)) for part in slot}) > 1 for slot in slots):
            return apart(held, directions)
        # Concatenated, not stacked: under vmap an Explicit split of one term's batch reaches the other's.
        return beside(*(jnp.concatenate([part[..., None] for part in slot], axis=-1) for slot in slots))

    def tangent(primals, tangents):
        out = joined(*primals)
        return out, generation.symbolic_tangent(apart, primals, tangents, out)

    # The contraction's own contract: every order of the chunked delta rule's reads meets this tangent.
    return contracted("test_the_chunked_delta_rule_holds_every_order")(
        declared_tangent(Protected(), joined, tangent, symbolic_zeros=True))


def _pairing_role(left) -> str:
    """A pairing's products' role (`linear_scan.Chunk.gram`), by its rows: a correction's (the token `C`) a
    system's `gram`, a reader's the chunk's `scores`."""

    token = terms.args_of(left, linear_scan.Chunk.token)
    return "gram" if token is not None and terms.text(token[0]) == "C" else "scores"


def _paired(left, right, between, issue: Callable | None = None, role: str = "scores", *, apart: int = 0,
            back: bool = False, stride: int = 1):
    """Each pair's decayed contraction over keys, `sum_k left_ik right_jk between_ijk` `[C, C]`: a decay a
    key dimension's over the pairs' every key; a scalar decay's (`between` `[C, C, 1]`) the keys'
    product decayed after it, `(left right^T) between`, which spans no `[C, C, K]` tensor (Qwen3.5-27B's
    derived forward took 66 ms on an H100 spanning it, derived-cells-h100-6d105a908). A per-key decay's
    pairs factor around each sub-chunk's reference (`_factored`): a product of the rows decayed to it by the
    keys decayed from it, the diagonal sub-chunks' alone elementwise. A pair no decay joins (`between` zero,
    a token's future) is zero, selected, not multiplied: its product, or its cotangent, may be infinite near
    float32's largest (a future corrected write's), whose product by a zero decay is NaN in every query's
    gradient the pair reads (the chunked op's reverse mode, near the largest) and in the decays'. A pairing
    `apart` by groups of that many tokens pairs no two of one group (`j // apart < i // apart`: a gram's own
    token, a group of one; a readout's group, `Scan.group`). A pair is out where its decay is crossed
    (`_crossed`), not where it rounds to zero: a live pair's that underflows reads a NaN as the recurrence
    does (train 1079's review F1), and any other product as zero (`_kept`). Decays a token `back`
    (`_Decays.between_before`) factor as `_factored` states."""
    joined = between
    if apart:
        rows = jnp.arange(between.shape[0])[:, None] // apart
        columns = jnp.arange(between.shape[1])[None, :] // apart
        joined = jnp.where((rows > columns)[:, :, None], between, -0.0)
    issue = issue or _issued
    if between.shape[-1] == 1:
        active = jnp.any(~_crossed(joined), axis=-1)
        products = jnp.where(active, issue(role, left, right.T), 0.0)
        return _kept(products, joined, ~jnp.isnan(products))[..., 0] * joined[..., 0]
    active = jnp.any(~_crossed(joined if stride == 1 else joined[stride - 1::stride]), axis=-1)
    return jnp.where(active, _factored(left, right, between, joined, issue, role, back=back,
                                       stride=stride), 0.0)


def _pair_sum(factors: tuple[jax.Array, ...]) -> jax.Array:
    """Contract the leading key axis, keeping the crossed mask as a held last factor."""
    term = (*(("v", i) for i in range(len(factors) - 1)), ("m", len(factors) - 1))
    form = ratios.Ratio(((1.0, term),), (), 0, reduced=True, units=windows.Units(), ieee_products=True)
    return ratios.ratio(list(factors), form)


def _tiny_factor(operand, decay, product):
    def nonzero(value):
        _, _, exponent, fraction = float_bits.raw_fields(value)
        return (exponent != 0) | (fraction != 0)

    return (jnp.abs(product) < jnp.finfo(product.dtype).tiny) & nonzero(operand) & nonzero(decay)


def _pair_factors(left, right, decay, after):
    """Contract channels first; a crossed key contributes neither a value nor a tangent."""
    left, right = (jnp.moveaxis(part, -1, 0) for part in (left, right))
    first, second = jnp.moveaxis(decay, -1, 0), None if after is None else jnp.moveaxis(after, -1, 0)
    if second is None:
        active, factors = ~_crossed(first), (first,)
    else:
        factors = (first[..., :, None], second[..., None, :])
        active = ~(_crossed(factors[0]) | _crossed(factors[1]))
    # Keep the broadcast axes on the numeric inputs: the ratio's transpose reduces them before landing.
    return left[..., :, None], right[..., None, :], *factors, active.astype(left.dtype)


def _laid_factors(left, right, decay, after):
    """One group's factors (`_pair_factors`) laid as every group's of a call of several (`_exact_pairs`):
    its first decay whole `[K, ..., i, j]` and its second `[K, ..., 1, j]`, one where the group's pairs
    decay by one factor alone (exactly: the sum holds every factor's product until it lands). A value's
    layout alone: a derivative takes each group's own factors (`_portable_pair_jvp`), whose broadcast axes
    the ratio's transpose reduces before landing."""
    left, right, *factors, active = _pair_factors(left, right, decay, after)
    second = factors[1] if after is not None else jnp.ones_like(right)
    return left, right, jnp.broadcast_to(factors[0], active.shape), second, active


def _exact_pairs(groups: tuple[tuple, ...]) -> tuple[jax.Array, ...]:
    """Each group's pairs by the portable contraction that holds every factor until the sum lands
    (`_pair_sum`), several groups' blocks joined along their blocks' axis in one sum: its lowering is most
    of a portable walk's program (row 14108: 13k to 15k StableHLO ops each, 56k of a GLM-5 tiny walk's 65k
    in four of them, two a `_factored`)."""
    if len(groups) == 1:
        return (_exact_group(*groups[0]),)
    laid = [_laid_factors(*group) for group in groups]
    summed = _pair_sum(tuple(jnp.concatenate(parts, axis=-3) for parts in zip(*laid, strict=True)))
    edges = np.cumsum([factors[-1].shape[-3] for factors in laid])[:-1]
    return tuple(jnp.split(summed, edges, axis=-3))


def _ordinary_pairs(left, right, decay, after) -> tuple[jax.Array, jax.Array]:
    """One group's pairs by a dot of its decayed factors, and whether a decayed factor flushed
    (`_tiny_factor`), which the exact sum then decides (`_pair_dispatch`)."""
    if after is None:
        decayed = right[..., None, :, :] * decay
        tiny = jnp.any(_tiny_factor(right[..., None, :, :], decay, decayed))
        return _portable_einsum("...ik,...ijk->...ij", left, decayed), tiny
    leading, trailing = left * decay, right * after
    tiny = jnp.any(_tiny_factor(left, decay, leading)) | jnp.any(_tiny_factor(right, after, trailing))
    return _portable_einsum("...ik,...jk->...ij", leading, trailing), tiny


def _portable_pair_jvp(primals, tangents):
    """Each group's tangent its own exact sum's at its own factors (`_pair_factors`), whose transpose sums the
    earlier blocks' row decay's cotangents over the key positions before they land, a group none of whose
    operands moves a symbolic zero (`generation.symbolic_tangent`): laid with the others' (`_laid_factors`),
    that row-side decay landed a cotangent a key in fp32 first (two cancelling 2^130 landed as two
    infinities), and a held group's zero tangent met an infinite factor as NaN (head review of row 14108)."""
    value = _portable_pairs(*primals)
    return value, tuple(symbolic_tangent(_exact_group, group, directions, pairs)
                        for group, directions, pairs in zip(primals, tangents, value, strict=True))


def _exact_group(left, right, decay, after):
    """One group's exact sum at its own factors (`_pair_factors`)."""
    return _pair_sum(_pair_factors(left, right, decay, after))


@custom_vmap
def _pair_dispatch(*groups):
    ordinary, flushed = zip(*(_ordinary_pairs(*group) for group in groups), strict=True)
    # A dot can overflow one channel before another cancels it. Keep the ordinary finite path, but let the
    # existing scaled sum decide any group's nonfinite result or flushed pre-product, every group's at once.
    repair = functools.reduce(jnp.logical_or, (tiny | jnp.any(~jnp.isfinite(pairs))
                                               for pairs, tiny in zip(ordinary, flushed, strict=True)))
    return lax.cond(repair, lambda: _exact_pairs(groups), lambda: tuple(ordinary))


_pair_dispatch.def_vmap(functools.partial(scalar_case_batch, _pair_dispatch))


_portable_pairs = contracted("test_a_decayed_pair_holds_its_derivatives")(
    declared_tangent(Protected(), _pair_dispatch, _portable_pair_jvp, symbolic_zeros=True))
"""Pairs `sum_k left_ik right_jk decay_ijk` (or `left_ik decay_ik right_jk after_jk` where `after` is
given) of each of its groups `(left, right, decay, after)`, a tuple of each group's: a dot of the decayed
factors, or where any group's flushes a decayed factor or ends nonfinite, every group's exact sum in one
(`_exact_pairs`); each group's tangent its own exact sum's (`_portable_pair_jvp`)."""


def _factored(left, right, between, joined, issue: Callable, role: str, *, back: bool = False,
              stride: int = 1):
    """A per-key decay's pairs `sum_k left_ik right_jk between_ijk` over update-space `SUB` tiles
    (`recurrence_algebra.SUB`), keeping exact reference rows `p = first * SUB - 1` for `stride > 1` so no
    strided tile shifts a decay boundary into early underflow, while enumerating only emitting queries."""
    from dew.nn.kernels import recurrence_algebra

    rows_count, cols_count = left.shape[0], right.shape[0]
    work = at_least_fp32(jnp.result_type(left, right, joined))
    if rows_count == 0:
        return jnp.zeros((0, cols_count), work)
    sub = recurrence_algebra.SUB
    blocks = -(-cols_count // sub)
    pad_cols = blocks * sub - cols_count
    if pad_cols:
        right = jnp.pad(right, ((0, pad_cols), (0, 0)))
        between, joined = (jnp.pad(x, ((0, pad_cols), (0, pad_cols), (0, 0)), constant_values=-0.0)
                           for x in (between, joined))
    if stride == 1:
        if pad_cols:
            left = jnp.pad(left, ((0, pad_cols), (0, 0)))
        sub_rows, active, tile_counts = sub, list(range(blocks)), [sub] * blocks
        own_left = left.reshape(blocks, sub, left.shape[-1])
        row_positions: list = [slice(first * sub, (first + 1) * sub) for first in range(blocks)]
    else:
        sub_rows = -(-sub // stride)
        spans = [(f, rs) for f in range(blocks)
                 if (rs := range((f * sub) // stride, min(rows_count, ((f + 1) * sub) // stride)))]
        active, tile_counts = [f for f, _ in spans], [len(rs) for _, rs in spans]
        row_positions = [[r * stride + stride - 1 for r in rs] for _, rs in spans]
        left_pad = jnp.concatenate([left, jnp.zeros((1, left.shape[-1]), left.dtype)], axis=0)
        own_left = jnp.stack([left_pad[jnp.asarray([*rs, *([rows_count] * (sub_rows - len(rs)))], jnp.int32)]
                              for _, rs in spans])
    own_right = right.reshape(blocks, sub, right.shape[-1])
    diag_right = own_right if len(active) == blocks else own_right[jnp.asarray(active, jnp.int32)]
    earlier = [(pos, first, start) for pos, first in enumerate(active) for start in range(first)]

    def row_slice(x, pos):
        where = row_positions[pos]
        if isinstance(where, slice):
            return x[where]
        taken = x[jnp.asarray(where, jnp.int32)]
        return jnp.pad(taken, ((0, sub_rows - len(where)), *((0, 0) for _ in range(x.ndim - 1))),
                       constant_values=-0.0)

    decay = jnp.stack([row_slice(joined, pos)[:, first * sub:(first + 1) * sub]
                       for pos, first in enumerate(active)])
    groups: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]] = [
        (own_left, diag_right, decay, None)]
    if earlier:
        rows = jnp.stack([own_left[pos] for pos, _, _ in earlier])
        keys = jnp.stack([own_right[start] for _, _, start in earlier])
        before = jnp.stack([row_slice(between, pos)[:, first * sub - 1] for pos, first, _ in earlier])
        after = jnp.stack(
            [between[first * sub - 1 + back, start * sub:(start + 1) * sub] for _, first, start in earlier])
        groups.append((rows, keys, before, after))
    if issue is _issued:
        diagonal, *off = _portable_pairs(*(tuple(None if x is None else x.astype(work) for x in group)
                                           for group in groups))
        off = off[0] if earlier else []
    else:
        diagonal = _portable_einsum("...ik,...ijk->...ij", own_left, diag_right[:, None] * decay)
        off = [issue(role, rows[place] * before[place], (keys[place] * after[place]).T)
               for rows, keys, before, after in groups[1:] if after is not None
               for place in range(len(earlier))]
    placed = {(first, start): index for index, (_, first, start) in enumerate(earlier)}
    zeros = jnp.zeros((sub_rows, sub), work)
    blocks_out = [jnp.concatenate([off[placed[first, start]] if start < first else
                                   diagonal[pos] if start == first else zeros
                                   for start in range(blocks)], axis=1)[:tile_counts[pos]]
                  for pos, first in enumerate(active)]
    return jnp.concatenate(blocks_out, axis=0)[:rows_count, :cols_count]


def spread(readers, values, keys, between, *, weights=None, issue: Callable | None = None):
    """Each token's earlier writes read along the state's values and decayed to it along its keys, `sum_{j <=
    i} (readers_i . values_j) keys_jk between_ijk` `[C, K]` (`linear_scan.Chunk.spread`): the reads a
    product `issue` makes (`scores`; the portable product where None, `_issued`), a pair no decay joins (a
    token's future, or one through a vanished decay) selected out. `weights` `[C, C]`, each pair's read
    multiplied before it is applied (log-linear's level weights, kernel-templates.md Appendix B), none where
    None. A scalar decay's pairs decay the reads, then a product applies them; a decay a key dimension's
    factor around each sub-chunk's reference as `_factored`'s (`recurrence_algebra.SUB`): an earlier
    sub-chunk's keys decayed to the reference `p` before the row's sub-chunk and read, the row's decay from it
    after, each factor at most 1; a sub-chunk's own pairs elementwise over its keys.

    A read that overflows, formed before its decay (the token order's, row 5426's contract), reads zero
    through a decay that underflows to zero, each key's by the pair's whole decay at that key (`_kept`): the
    term the recurrence decays to its range there, which float32's scores-then-decay order cannot form,
    where infinity times that zero was NaN (rows 9547, 9631 and train 1079's review F1). A NaN read reads
    NaN."""
    issue = issue or _issued
    active, scalar = jnp.any(~_crossed(between), axis=-1), between.shape[-1] == 1
    reads = jnp.where(active, issue("scores", readers, values.T), 0.0)
    if scalar:
        # Out before a weight multiplies it: an overflowing product times a level's zero weight is NaN.
        reads = _kept(reads, between, ~jnp.isnan(reads))[..., 0]
    if weights is not None:
        reads = reads * weights
    if scalar:
        return issue("apply", reads * between[..., 0], keys)
    return _each_decayed(reads, keys, between)


def _each_decayed(reads, rows, between):
    """`sum_{j <= i} reads_ij rows_jk between_ijk` `[C, K]`: pairs' reads `[C, C]` applied to the earlier
    tokens' `rows` `[C, K]`, each column decayed to the reader by its own `between` `[C, C, K]` (`spread`'s
    keys, `weighed`'s values along a decay across them), factored around each sub-chunk's reference
    (`recurrence_algebra.SUB`): an earlier sub-chunk's rows decayed to the reference `p` before the row's
    sub-chunk and read a column at a time, the row's decay from it after, each factor at most 1, which keeps a
    pair whose whole decay underflows; an overflowed read zero at each column its whole decay underflows
    (`_kept`)."""
    from dew.nn.kernels import recurrence_algebra

    count = rows.shape[0]
    sub = recurrence_algebra.SUB
    found = []
    for first in range(0, count, sub):
        own = slice(first, min(first + sub, count))
        mine = reads[own, own]
        row = _summed_pairs(_kept(mine, between[own, own], jnp.isinf(mine)), rows[own], between[own, own])
        if first:
            # The earlier sub-chunks' rows decayed to the reference before the row's sub-chunk, each pair's
            # read then the row's decay from the reference, each factor at most 1.
            reference, earlier = first - 1, reads[own, :first]
            kept = _kept(earlier, between[own, :first], jnp.isinf(earlier))
            row = row + _summed_pairs(kept, rows[:first] * between[reference, :first],
                                      between[own, reference][:, None, :])
        found.append(row)
    return jnp.concatenate(found, axis=0)


def _summed_pairs(reads, rows, decays):
    """`sum_j reads_ijk rows_jk decays_ijk` `[R, K]`, each pair's product formed before the sum in the order
    whose intermediate is a normal float32 (`precision.twice_scaled`): its read times its row, or times its
    decay first, so a pair's term overflows only where it does. Its rows read and summed first, two reads of
    2^127 under a decay of 1/4 to the reader summed past the largest before it, where each pair's term is
    2^125 (row 9029's head review)."""
    return jnp.sum(twice_scaled(reads, rows[None], decays), axis=1)


def _kept(reads, between, dropped):
    """Pairs' reads `[R, C]` a key at a time `[R, C, K]`, each of `dropped` `[R, C]` zero where that key's
    decay (`between` `[R, C, K]`, a scalar decay's `K` one) is zero, selected before the decay multiplies it:
    a live pair's decay that underflows (`_crossed`'s positive zero) weighs its read to zero, which, formed
    before that decay, may overflow, infinity times zero (a query's and a key's 2^70 under decays of
    exp(-160), head review of 512810acf F7). A scalar decay's pairs drop every read but a NaN, which reads NaN
    as the recurrence's (train 1079's review F1); a decay a key's the overflowed reads alone, each key's other
    reads its factors' product, which its whole decay loses (row 9549), across a sub-chunk too, where a read
    zeroed only at a decay zero at every key was NaN at a key whose decay alone was (row 9631)."""
    return jnp.where(dropped[..., None] & (between == 0), 0.0, reads[..., None])


def _lowered(overlaps):
    """`(I + overlaps)^-1` less its unit diagonal, `overlaps` strictly lower: the template's inverse by
    doubling (`recurrence_algebra.doubled` of `-overlaps`), each product a Dew product (`float32_matmul`),
    log2(C) levels of products where a forward substitution took C dependent row steps (the derived forward's
    every chunk 64 launches in sequence). The solve applies it with the unit diagonal outside the product
    (`_applied`, `given + L given`, as `weighted` adds it), so the product rounds the off-diagonal terms
    alone. Differentiated at every order (`_lowered_rule`): its reverse derivative, with `X = I + L`,
    `-X^T dL X^T` below the diagonal, its tangent the doubling's own."""
    return _lowered_rule()(overlaps)


def _doubled(overlaps, issue: Callable | None = None):
    """`_lowered`'s doubling, its products `issue`'s under the role `inverse_merge` (Dew's where none is
    given)."""
    # The template's algebra imports the compile point, which imports this package: read at a call.
    from dew.nn.kernels import recurrence_algebra

    if issue is None:
        return _below(recurrence_algebra.doubled(-overlaps, _issued))
    return _below(recurrence_algebra.doubled(-overlaps, lambda name, left, right: issue(
        "inverse_" + name, left, right)))


def _issued(name: str, left, right):
    """A derived scan's products as the portable math's (`recurrence_algebra.portable`), the doubling's
    among them (`recurrence_algebra.doubled`'s issuer); `transfer_decay` a transfer's columns scaled,
    `right * left`; a readout (`carry.EMIT_ROLES`) the portable math's (`recurrence_algebra.remembered` by
    its issuer), its gradient in what it reads summed from the chunk's last token (row 4466: from the first,
    the entering memory's gradient 1.9 times the portable math's distance from float64)."""
    if name == "transfer_decay":
        return right * left[None, :]
    if name in carry.EMIT_ROLES:
        from dew.nn.kernels import recurrence_algebra

        return recurrence_algebra.remembered(left, right, recurrence_algebra.portable, name)
    return _portable(left, right)


def _portable(left, right):
    """`left @ right` as the portable math issues it (`recurrence_algebra.portable`, at its
    `STATE_PRECISION`): the derived scan's products carry the recurrent state."""
    # The template's algebra imports the compile point, which imports this package: read at a call.
    from dew.nn.kernels import recurrence_algebra

    return recurrence_algebra.portable("product", left, right)


def _portable_einsum(subscripts: str, *operands):
    """`_portable`'s contraction as an einsum (`recurrence_algebra.portable_einsum`)."""
    from dew.nn.kernels import recurrence_algebra

    return recurrence_algebra.portable_einsum(subscripts, *operands)


def _inverse_cotangent(lower, d_lower):
    """The overlaps' cotangent of `(I + overlaps)^-1 - I` (`lower`) from its own: with `X = I + lower`,
    `-X^T d_lower X^T` below the diagonal."""
    back = _applied(lower.T, d_lower)
    return _below(-_applied(lower, back.T).T)


def _applied(lower, given):
    """`(I + lower) @ given`, the identity outside the product."""
    return given + _portable(lower, given)


def _below(square):
    """`square`'s strictly lower part."""
    return jnp.where(jnp.tril(jnp.ones(square.shape, bool), -1), square, 0.0)


@functools.cache
def _lowered_rule() -> Callable:
    """`_doubled` differentiated at every order (`generation.linear_tangent`): reverse mode by its inverse's
    own transpose (`_lowered`'s), forward mode and every order above it by the doubling's tangent, so a
    `jax.jvp` of the derived forms runs where a custom VJP alone refused it."""
    from dew.nn.kernels import generation

    def forward(overlaps):
        lower = _doubled(overlaps)
        return lower, lower

    def backward(lower, operands, d_lower):
        del operands
        return (_inverse_cotangent(lower, d_lower),)

    return contracted("test_the_derived_delta_rule_chunks_hold_their_orders")(
        generation.linear_tangent(forward, backward, _doubled, kind=Protected()))


@functools.partial(nested, static_argnames=("axis", "reverse", "wrap", "chunk"), inline=True)
def compensated(values, *, low=None, axis: int = 0, reverse: bool = False, restarts=None,
                wrap: Callable | None = None, chunk: int | None = None) -> tuple[jax.Array, jax.Array]:
    """`values`' inclusive prefix sums along `axis` (suffix sums where `reverse`), each a float and its
    rounding error (a compensated scan), each restarting where `restarts` holds (a segmented scan: an
    element of it the first of its segment's, in either direction: a suffix sums to its segment's last).
    `low`, where given, is each value's own low part, the values then double floats themselves (an exact
    product's pair, `two_product`: Mamba-3's turns). Each pair joined renormalized (`renormalized_add`), the
    hand math's sum: a pair left unrenormalized held a residual that a product XLA:CPU fused into its sum (a
    rated decay's `rate * beta`, an FMA) had left wrong, 1.5e-5 off a 16-token prefix (row 1966).
    A nested program (`dew.nn.nested`), traced once for its arguments' types within a trace: the associative
    scan otherwise traces its protected additions afresh at every level on every call, each chunk's walked
    sum among them. `wrap`, where given, maps each sum of two pairs to an equal one modulo its period (an
    angle less its whole turns, `templates.recurrence.turned`'s frames). `chunk`, where given, walks the
    prefixes in chunks of that many elements (`_chunk_walked`), every element read once, where an associative
    scan reads each at every level (Mamba-3's frames took a step 13% past its kernels on a GH200 so, row
    7402): prefixes alone, a reverse scan's none."""
    low = jnp.zeros_like(values) if low is None else low
    # Each value read as one where it is made (`uncontracted`, or its additions marked to round alone), once:
    # the scan's partial sums are its additions', which its combine reads unfenced (`renormalized_add`), where
    # a fence at every level split its fusions (row 8498). A wrapped sum is no addition's, so a scan that
    # wraps its sums fences each combine's (`compensated_add`).
    with rounding_alone():
        (values,) = uncontracted(values)

    def renormalized(left, right):
        with rounding_alone():
            return renormalized_add(left, right)

    joined = renormalized if wrap is None else (lambda left, right: wrap(compensated_add(left, right)))
    if chunk is not None:
        if reverse:
            raise ValueError("compensated's chunk walks prefixes alone: a reverse scan takes chunk=None")
        return _chunk_walked(values, low, axis, restarts, joined, chunk)

    def combine(left, right):
        summed = joined(left[:2], right[:2])
        if restarts is None:
            return summed
        # Where the right part restarts, the left's sums are not its segment's.
        kept = right[2]
        return (jnp.where(kept, right[0], summed[0]), jnp.where(kept, right[1], summed[1]),
                left[2] | right[2])

    if restarts is None:
        return lax.associative_scan(combine, (values, low), reverse=reverse, axis=axis)
    if reverse:
        # A reverse scan combines its elements from the last, so a segment restarts there at its last
        # element: the one before each segment's first, and the last of all (none of an empty axis).
        before = (slice(None),) * (axis % jnp.ndim(restarts))
        restarts = jnp.concatenate([restarts[(*before, slice(1, None))],
                                    jnp.ones_like(restarts[(*before, slice(0, 1))])], axis=axis)
    high, low, _ = lax.associative_scan(combine, (values, low, restarts), reverse=reverse, axis=axis)
    return high, low


def _chunk_walked(values, low, axis: int, restarts, joined: Callable,
                  chunk: int) -> tuple[jax.Array, jax.Array]:
    """`compensated`'s prefixes walked in chunks of `chunk` elements along `axis`, each pair `joined` to the
    next: each chunk's own a walk of its elements, each chunk's entering the walk of the chunks' ends, a
    segment's first (`restarts`) starting its sums from zero within its chunk and the chunks' walk from its
    chunk's end."""
    restarts = (jnp.zeros(jnp.shape(values), bool) if restarts is None
                else jnp.broadcast_to(jnp.asarray(restarts, bool), jnp.shape(values)))
    values, low, restarts = (jnp.moveaxis(x, axis, 0) for x in (values, low, restarts))
    length, rest = values.shape[0], values.shape[1:]
    if length == 0:
        return jnp.moveaxis(values, 0, axis), jnp.moveaxis(low, 0, axis)
    pad = (-length) % chunk
    chunks = (length + pad) // chunk

    def laid(x):
        x = jnp.pad(x, [(0, pad)] + [(0, 0)] * len(rest))
        return jnp.moveaxis(jnp.reshape(x, (chunks, chunk, *rest)), 1, 0)

    def within(total, token):
        value, part, restart = token
        total = tuple(jnp.where(restart, jnp.zeros((), each.dtype), each) for each in total)
        total = joined(total, (value, part))
        return total, total

    zero = jnp.zeros((chunks, *rest), values.dtype)
    flags = laid(restarts)
    _, local = lax.scan(within, (zero, zero), (laid(values), laid(low), flags))

    def across(entering, end):
        sums, broke = end
        leaving = joined(entering, sums)
        return tuple(jnp.where(broke, e, part) for e, part in zip(sums, leaving, strict=True)), entering

    ends = tuple(part[-1] for part in local)
    _, offsets = lax.scan(across, (zero[0], zero[0]), (ends, jnp.any(flags, axis=0)))
    seen = jnp.cumsum(flags.astype(jnp.int32), axis=0) > 0
    summed = joined(local, tuple(part[None] for part in offsets))
    high, low = (jnp.where(seen, part, whole) for part, whole in zip(local, summed, strict=True))

    def unlaid(part):
        return jnp.moveaxis(jnp.reshape(jnp.moveaxis(part, 0, 1), (chunks * chunk, *rest))[:length], 0, axis)

    return unlaid(high), unlaid(low)


class _Split(NamedTuple):
    """A decay `exp(x)` as three factors, each a normal float32 or one: `first`, `exp(max(x, -L))`, `second`,
    `exp(max(x - first's, -L))`, and `rest`, the remainder's (`L` its dtype's least normal's exponent,
    `_normal_floor`; `_exponents`), applied in turn (`_scaled`): each at most 1, so a value's product with
    them falls monotonically to its own. A decay alone past fp32's least normal (three gates of -40,
    `e^-120`) never zeroes a write of 2^100 whose decayed value (`e^-51`) is normal (row 9660), nor one past
    two normal factors' reach (2^-252: three gates of -58.375, `e^-175.125`) a state of 2^127 whose decayed
    value (`e^-87.09`, 1.5e-38) is normal, where two factors' second was subnormal and flushed to zero.
    Three normal factors reach 2^-378, past any finite value's way to a nonzero float32 (2^-277)."""

    first: jax.Array
    second: jax.Array
    rest: jax.Array


class _Decays(NamedTuple):
    """A chunk's decays from its tokens' exponents (`_decays`), each per key: `entering`, the decay from the
    chunk's start through each token, `exp(G_i)`; `to_last`, from after each token to the chunk's end,
    `exp(G_last - G_j)`; `whole`, the chunk's, `exp(G_last)`, each a decay a value takes alone (`_Split`);
    `between`, from after token `j` through token `i`, `exp(G_i - G_j)` for `j <= i` and zero above the
    diagonal, which pairs take beside their reads; and `entering_before` and `between_before`, `entering`'s
    and `between`'s a token back, through the token before each (`exp(G_{i-1})`, one at the first;
    `exp(G_{i-1} - G_j)` for `j < i`), as corrections reading the state a token enters read them
    (`linear_scan.Parts.before`): shifted from them, never a token's exponent taken away."""

    entering: _Split
    to_last: _Split
    whole: _Split
    between: jax.Array
    entering_before: _Split
    between_before: jax.Array


DECAYS = len(_Split._fields) * 4 + 2
"""The chunk function's leading operands: its decays (`_flat_decays`' leaves: `entering`, `to_last`, `whole`
and `entering_before` each a split's factors, then `between` and `between_before`), its tokens' values
after."""


def _flat_decays(decays: _Decays) -> tuple:
    """`decays`' arrays in the chunk function's order (`DECAYS` of them): each split decay's two factors,
    `entering`, `to_last`, `whole` and `entering_before`, then `between` and `between_before`."""
    return (*decays.entering, *decays.to_last, *decays.whole, *decays.entering_before, decays.between,
            decays.between_before)


def _decays_from(leaves: Sequence) -> _Decays:
    """`_flat_decays`' arrays as their decays."""
    width = len(_Split._fields)
    entering, to_last, whole, before = (_Split(*leaves[at * width:(at + 1) * width]) for at in range(4))
    return _Decays(entering, to_last, whole, leaves[4 * width], before, leaves[4 * width + 1])


def _scaled(value, decay):
    """`value` times a decay (`_Split`'s factors in turn, else the array)."""
    for factor in decay if isinstance(decay, _Split) else (decay,):
        value = value * factor
    return value


def _normal_floor(dtype, base2: bool) -> float:
    """The least exponent whose decay (`exp`, or `exp2` with `base2`) is a normal number of `dtype`."""
    return math.ceil(math.log(float(jnp.finfo(dtype).tiny)) / (math.log(2.0) if base2 else 1.0))


def _exponents(exponent, floor: float) -> tuple:
    """`exponent` (at most 0) as `_Split`'s three, each held from below at `floor` but the last (the rest),
    summing to it exactly (each a difference of a multiple of `exponent`'s ulp and an integer `floor`, its
    magnitude at most `exponent`'s)."""
    first = jnp.maximum(exponent, floor)
    second = jnp.maximum(exponent - first, floor)
    return first, second, exponent - first - second


def _token_factors(exponent, base2: bool) -> _Split:
    live, cut = vanished(exponent, base2)
    if not base2:
        return _factors(base2, live, ~cut)
    # A native exp2 at the least normal can round below it before multiplying the state.
    # Put back an exact integral power after exponentiating just the fractional remainder.
    def formed(part):
        power = jnp.floor(part)
        return _exp(base2, part - power) * float_bits.exact_power2(power.astype(jnp.int32), part.dtype)

    first, second, rest = map(formed, _exponents(live, jnp.finfo(exponent.dtype).minexp))
    return _Split(jnp.where(cut, -0.0, first), second, rest)


def _factors(base2: bool, exponent, kept) -> _Split:
    """`exp(exponent)` (`exp2` where `base2`) as its factors (`_Split`, `_exponents`) where `kept`, else a
    crossed decay's negative zero (`_crossed`) and ones; each exponent masked before its exponential."""
    exponent = jnp.where(kept, exponent, 0.0)
    first, *rest = (_exp(base2, part) for part in _exponents(exponent, _normal_floor(exponent.dtype, base2)))
    return _Split(jnp.where(kept, first, -0.0), *(jnp.where(kept, factor, 1.0) for factor in rest))


def scaled_exp(value, exponent):
    """`value` times `exp(exponent)`, `exponent` in natural units and at most 0 (a decay's: a walk's, a
    span's): the factor applied as three in turn (`_Split`'s, `_exponents`), the first two held at fp32's
    least normal exponent and the last the rest, each to fp32's rounding (`precision.accurate_exp`), so the
    product falls monotonically to the value's decayed one and keeps it where that is normal (row 9660: a
    decay of `e^-120` takes 2^100 to `e^-51`, which one exponential's underflow zeroed); an exponent of -inf
    zeroes a finite value and keeps a NaN or an infinite one NaN. Its derivatives are declared
    (`_scaled_exp_tangent`): the value's tangent and cotangent decayed alike, and the exponent's the
    direction or the cotangent times the decayed value, as the plain formula's."""
    return _scaled_exp(value, exponent)


def _scaled_exp_value(value, exponent):
    """`scaled_exp`'s value: the factors applied in turn, the exponent split in its own dtype, or in the
    product's where that is wider (an operand of another dtype, the product's as its arithmetic makes it),
    widened to it first: a wider value's decay split in a 16-bit exponent's dtype rounded to zero a factor its
    product keeps (the 2026-11-27 audit's K01)."""
    exponent = exponent if isinstance(exponent, jax.Array) else jnp.asarray(exponent)
    held = value if isinstance(value, jax.Array) else jnp.asarray(value)
    split = exponent.dtype
    if held.dtype != split:
        # The product's own type with its first factor as the split makes it (`_by_first`: a TPU's
        # exponential strong, a weak pair of one dtype keeping it, which `jnp.result_type` reads as the
        # current default's, a factor its floor promotes), its real lane: the exponent stays real.
        product = jnp.finfo(jax.eval_shape(_by_first, held, exponent).dtype).dtype
        if product.itemsize > split.itemsize:
            # Weak where the exponent is: its factors' type in the product is the parent's.
            exponent = lax_internal._convert_element_type(exponent, product,
                                                          weak_type=jax.typeof(exponent).weak_type)
            split = product
    for part in _exponents(exponent, _normal_floor(split, base2=False)):
        value = _by_exp(value, part)
    return value


def _by_first(value, exponent):
    """`value` by the first of `exponent`'s factors split at its own dtype's floor (`_exponents`), as
    `scaled_exp` applies it: the type its product has (one callable, so its type trace is reused)."""
    return _by_exp(value, _exponents(exponent, _normal_floor(exponent.dtype, base2=False))[0])


def _by_exp(value, exponent):
    """`value` by `exponent`'s exponential as `scaled_exp`'s factors multiply it: the type their product has
    (`_scaled_exp_value`'s)."""
    return value * accurate_exp(exponent)


def _scaled_exp_tangent(primals, tangents):
    """`scaled_exp`'s value and tangent, a linear map of the moving tangents with its transpose declared
    (`generation.linear_map`): the value's tangent and cotangent decayed by the same factors (the declared
    function again), and the exponent's the direction or the cotangent times the decayed value
    (`_times_decayed`), as the plain formula's `value * exp(exponent)` (Main's ruling on row 13750, 11-28:
    row 5426's envelope, `tests/contract_support.assert_contract`, finite wherever the plain formula is). A
    value the decay keeps normal holds the product in range (2^127 by 2^127 under `e^-90` or `e^-150`); one
    it underflows reads zero (1 under `e^-120` by 2^120). The range-exact product of the three, each term
    decayed as a scaled value's, took a GH200's log-linear bf16 training step 8.6 to 15.3 ms against this
    form's 4.4 (M-JS-307, 310, 312c, 314b). A symbolic zero tangent moves nothing (an overflowed value's zero
    tangent times it NaN)."""
    value, exponent = primals
    # The declared function again, so a derivative of this one meets this rule, no factor's product.
    out = _scaled_exp(value, exponent)

    def moved(held, index, direction):
        value, exponent = held
        return _scaled_exp(direction, exponent) if index == 0 else _times_decayed(exponent, value, direction)

    def pulled(held, index, cotangent):
        value, exponent = held
        return (_summed_to(_scaled_exp(cotangent, exponent), value) if index == 0
                else _summed_to(_times_decayed(exponent, value, cotangent), exponent))

    return out, _linear_tangent(primals, tangents, out, moved, pulled)


def _times_decayed_value(exponent, value, *factors):
    """`value` decayed by `exp(exponent)` (`scaled_exp`), then times each of `factors` in turn: the decay
    applied before any factor meets the value, and the product zero where a factor is (an overflowed
    decayed value times a zero cotangent or direction, `inf * 0`, was NaN: a reset's zero cotangent met
    an overflowed read's decay, train 1455's review)."""
    product = functools.reduce(jnp.multiply, factors, _scaled_exp(value, exponent))
    # A factor storing a zero (`float_bits.stored_zero`, a complex direction's both parts: train 1466's
    # review).
    vanishing = functools.reduce(jnp.logical_or, map(float_bits.stored_zero, factors), jnp.zeros((), bool))
    return jnp.where(vanishing, jnp.zeros_like(product), product)


def _times_decayed_tangent(primals, tangents):
    """`_times_decayed`'s value and tangent: its derivatives, `scaled_exp`'s second ones, which no training
    step takes, the range-exact product's (`_decayed_terms` of its one term: every order a sum of products
    decayed and landed once as a scaled value's), so no grouping of two directions and a factor, nor a sum of
    terms, leaves the range where the whole is in it (a cotangent and a direction of 2^100 met before
    `e^-60`, `2^200`; a value of 2^100 and a direction of 2^100 before a cotangent of `2^-100`, in either
    order of differentiation; head reviews)."""
    exponent, value, *factors = primals
    out = _times_decayed(exponent, value, *factors)
    return out, _decayed_terms_linear((tuple(range(1 + len(factors))),), primals, tangents, out)


def _linear_tangent(primals, tangents, out, moved, pulled, joined=None):
    """The tangent of a declared rule whose tangent is a sum of linear maps, one each moving tangent:
    `moved(primals, index, direction)` the map of tangent `index`, `pulled(primals, index, cotangent)` its
    transpose (`generation.linear_map`), a symbolic zero tangent none (`out`'s symbolic zero where every
    tangent is one); `joined(primals, live, directions)`, where given, the maps' sum at once."""
    from dew.nn.kernels import generation

    live = tuple(index for index, part in enumerate(tangents) if not isinstance(part, SymbolicZero))
    if not live:
        return SymbolicZero(jax.typeof(out).to_tangent_aval())

    def applied(held, directions):
        if joined is not None:
            return joined(held, live, directions).astype(out.dtype)
        parts = [moved(held, index, direction) for index, direction in zip(live, directions, strict=True)]
        return functools.reduce(jnp.add, parts).astype(out.dtype)

    # The map's working dtype, the rule's operands' promoted with fp32: each moving tangent enters the map in
    # it and its cotangent leaves in it, narrowed once outside, so a batch's or a mesh's sum of a broadcast
    # operand's cotangent (the map's transpose under `vmap`, a manual axis's) is taken in it: fp32 values
    # 256 and -255.5 under a shared bf16 exponent summed in bf16 read 0, not 0.5, and float64 values 2^130
    # and -2^130 + 2^126 summed in fp32 read inf less inf, not 2^126 (train 1398's and a head review).
    work = jnp.promote_types(jnp.result_type(*primals), jnp.float32)
    x64 = jax.config.x64_enabled

    def transposed(held, cotangent):
        # A wide partial sum may have been staged with x64 enabled locally around the forward.
        with jax.enable_x64() if x64 and not jax.config.x64_enabled else contextlib.nullcontext():
            return tuple(pulled(held, index, cotangent.astype(work)).astype(work) for index in live)

    moving = tuple(tangents[index].astype(work) for index in live)
    return generation.linear_map(applied, transposed, primals, moving)


def _decayed_terms(terms, exponent, *operands):
    """A sum of products times exp(exponent), widened before any Explicit partial sum is taken."""
    dtype = jnp.result_type(exponent, *operands)
    work = jnp.promote_types(dtype, jnp.float32)
    # A partial sum can overflow in its storage dtype before the scale rescues it. Take it outside the
    # nonlinear rule, so JAX also transposes this reshard back to the original operand's cotangent type.
    inputs = (exponent, *operands)
    wide = work == jnp.float32 and any(_wide_partial(x) for x in inputs)
    if wide:
        with jax.enable_x64():
            arrays = map(_widened_sum, inputs)
            found = float_bits.narrowed_float32(_decayed_products(terms, *arrays))
            return found.astype(dtype)
    arrays = (sharding.resolved_sum(jnp.asarray(x).astype(work)) for x in inputs)
    return _decayed_products(terms, *arrays).astype(dtype)


def _widened_sum(value):
    """Keep the partial sum and cast in one linear map, with no partial tag on its result."""
    if not sharding.holds_sum(value):
        return float_bits.widened_exactly(value, jnp.float64)

    from dew.nn.kernels import generation

    source = jax.typeof(value)

    def applied(_, moving):
        with jax.enable_x64():
            return sharding.resolved_sum(float_bits.widened_exactly(moving, jnp.float64))

    def transposed(_, cotangent):
        # Take the transpose of the collective with an ordinary FP32 value: the native transpose
        # restores the dual tag. No shard_map transpose gets a float64 tile outside its x64 context.
        returned = float_bits.narrowed_float32(cotangent).astype(source.dtype)
        return jax.linear_transpose(sharding.resolved_sum, source)(returned)[0]

    return generation.linear_map(applied, transposed, (), value, summed_first=True)


def _wide_partial(value) -> bool:
    """A float32 sum can exceed float32 before a following scale lowers it; float64 holds the collective."""
    aval = jax.typeof(value)
    if aval.dtype != jnp.float32:
        return False
    placed = sharding.explicit_placement(aval)
    return placed is not None and bool(placed.spec.unreduced)


def _decayed_terms_value(terms, exponent, *operands):
    """The sum over `terms` (each a tuple of indices into `operands`) of its operands' product, times
    `exp(exponent)` (`exponent` at most 0, every array broadcast together), with one rounding into the
    format, a scaled value's (`dew.algebra.scaled`): each operand exact as a significand and a power of two,
    the decay a power of two and the exponential of its remainder (`scaled.base2`), each term's product with
    the decay formed apart, the terms summed as scaled values (`scaled.add`), landed once. No partial
    product or sum leaves the format's range where the whole is in it: 2^127 by 2^127 under `e^-90`, 2^120
    by 1 under `e^-120`, 2^100 by 2^-120 under `e^-25`, a term past the range beside one it cancels. An
    exponent past the cutoff, -inf or fp32's most negative among them, decays a finite sum to zero (a
    non-finite one to NaN, no product of the operands formed: 2^127 by 2^127 at -inf is zero). A term one of
    whose operands is zero is zero, whatever the others (`_times_decayed_value`'s rule at every order)."""
    used = sorted({index for term in terms for index in term})
    # The decomposition and the sum stay wide: in fp16 the decay's base-two split doubled -10 and its
    # two-product splitter (4097) overflowed (train 1398's review of 9b6609de0).
    work = exponent.dtype
    exponent, *operands = sharding.placed_alike([exponent, *operands], broadcast=True)
    form = scaled.format_of(work)
    # The least power of two the decay holds: beneath it every sum of `terms` in the format (each product
    # below `2^(n (largest + 1))`, `n` its factors, the sum below the count of them) decays below the
    # format's least subnormal (`2^-reach`).
    cutoff = (max(map(len, terms)) * (form.largest + 1) + (len(terms) - 1).bit_length()) + form.reach + 1
    # A decay past the cutoff (-inf among them) decays every finite sum to zero, detected in natural units
    # before the base-two conversion, whose head overflowed at fp32's most negative exponent (its remainder
    # then -inf less -inf, NaN).
    gone = exponent < -(cutoff + 2) * math.log(2.0)
    high, low = scaled.base2(jnp.where(gone, 0.0, exponent))
    whole = jnp.round(high)
    # The remainder's exponential in [2^-1/2, 2^1/2], its power of two apart.
    remainder = accurate_exp(((high - whole) + low) * np.asarray(math.log(2.0), work))
    decay = scaled.normalized(remainder, jnp.clip(whole, -cutoff, 0).astype(jnp.int32), cutoff + 1)
    parts = {index: scaled.scaled(operands[index]) for index in used}
    # Each term zero where one of its factors stores a zero (its scaled significand's, read from its bits: a
    # subnormal a flushing comparison reads as zero is no zero), whatever the others (an overflowed value
    # times a zero cotangent, `inf * 0`, at any order of `_times_decayed`'s derivatives; train 1455's review).
    zeros = [functools.reduce(jnp.logical_or, [parts[index].significand == 0 for index in term])
             for term in terms]

    def product(term, zero) -> scaled.Scaled:
        formed = functools.reduce(scaled.mul, [parts[index] for index in term], decay)
        return scaled.Scaled(jnp.where(zero, 0.0, formed.significand), jnp.where(zero, 0, formed.exponent),
                             formed.reach)

    found = scaled.landed(functools.reduce(scaled.add, map(product, terms, zeros)))
    # A spent decay's sum NaN where a term no zero annihilates holds a non-finite operand.
    unbounded = functools.reduce(jnp.logical_or, [
        functools.reduce(jnp.logical_or, [~jnp.isfinite(operands[index]) for index in term]) & ~zero
        for term, zero in zip(terms, zeros, strict=True)])
    return jnp.where(gone, jnp.where(unbounded, np.asarray(np.nan, work), 0), found)


def _replaced(terms, operand: int, by: int) -> tuple:
    """`terms`' derivative by operand `operand`, written with operand `by` (its direction or cotangent):
    each term holding it once for each place it does, that place `by`."""
    return tuple((*term[:place], by, *term[place + 1:])
                 for term in terms for place, index in enumerate(term) if index == operand)


def _decayed_terms_tangent(terms, primals, tangents):
    """`_decayed_products`'s wide value and tangent (`_decayed_terms_linear`)."""
    out = _decayed_products(terms, *primals)
    return out, _decayed_terms_linear(terms, primals, tangents, out)


def _decayed_terms_linear(terms, primals, tangents, out):
    """The tangent of a sum of `terms`' products decayed by `exp(exponent)` at `primals`, its value `out`
    (the caller's, staged once), linear maps of the moving tangents (`_linear_tangent`), each the form again
    over the operands and the direction or cotangent, so every order meets `_decayed_terms`' rule again and
    no order forms a partial product or sum: an operand's tangent each term's in its place, and the
    exponent's beside each term's operands; the tangent's terms joined in one such sum, as the plain
    product's chain sums them before its last factors, where summed after them one term past fp32's
    largest overflowed (`2^0.5` times a decayed product of `-3.2e38` where float64's tangent is
    `-1.6e38`), and over `out`'s shape and placement (`_broadcast_to`): the derived terms alone lost a
    dimension a term without a moving operand gave (a scalar `c`'s tangent in `(a b + c) e^0` over `a` and
    `b` of two; a head review)."""

    def derivative(index, by):
        return tuple((*term, by) for term in terms) if index == 0 else _replaced(terms, index - 1, by)

    # An operand no term holds moves nothing: its derivative's terms none, a zero.
    def joined(held, live, directions):
        exponent, *operands = held
        extra = [*operands, *directions]
        derived = tuple(term for place, index in enumerate(live)
                        for term in derivative(index, len(operands) + place))
        if not derived:
            return jnp.zeros_like(out)
        return _broadcast_to(_decayed_terms(derived, exponent, *extra), out)

    def pulled(held, index, cotangent):
        exponent, *operands = held
        like = exponent if index == 0 else operands[index - 1]
        derived = derivative(index, len(operands))
        if not derived:
            return jnp.zeros_like(like, dtype=jnp.promote_types(like.dtype, jnp.float32))
        return _summed_to(_decayed_terms(derived, exponent, *operands, cotangent), like)

    return _linear_tangent(primals, tangents, out, None, pulled, joined)


def _broadcast_to(tangent, like):
    """`tangent` over `like`'s shape, varying over the manual mesh axes `like` varies over
    (`sharding.varying_like`), and placed as `like` is where an Explicit axis places it: a tangent formed
    from fewer operands than its primal, `_summed_to`'s dual."""
    return sharding.placed_like(sharding.varying_like(jnp.broadcast_to(tangent, like.shape), like), like)


def _summed_to(cotangent, like):
    """`cotangent` as `like`'s cotangent, every sum taken wide (`sharding.summed_like`)."""
    return sharding.summed_like(cotangent, like)


_decayed_products = contracted("test_a_decayed_sum_of_products_holds_every_order")(
    declared_tangent(Protected(), _decayed_terms_value, _decayed_terms_tangent, nondiff_argnums=(0,),
                     symbolic_zeros=True))


_times_decayed = contracted("test_a_decayed_value_times_factors_holds_every_order")(
    declared_tangent(Protected(), _times_decayed_value, _times_decayed_tangent, symbolic_zeros=True))


_scaled_exp = contracted("test_scaled_exp_holds_every_order")(
    declared_tangent(Protected(), _scaled_exp_value, _scaled_exp_tangent, symbolic_zeros=True))


def _decays(exponents, base2: bool) -> _Decays:
    """`exponents`' decays (`_Decays`, `exp` or `exp2` of the sums), each exponent a partial sum of the
    compensated prefix of its segment differenced from both parts (`_decays_value`): every exponent taken is
    at most zero, so each stays finite at any decay, at `tokens^2 keys` elementwise work a chunk (a sub-chunk
    factoring around a reference prefix is the faster equal form, the extraction's choice under a kernel
    cost)."""
    return _decays_of(exponents, base2)


def between(exponents, *, base2: bool = False) -> jax.Array:
    """`exponents` `[T, K]`'s decays of the spans after token `j` through token `i`, `[T, T, K]`, zero above
    the diagonal (`_decays`' `between`): compensated within each segment, a vanished token ending one, so no
    span's sum holds a -2**70 or two -2**127 (`_decays_value`)."""
    return _decays(exponents, base2).between


def vanished(exponents, base2: bool = False) -> tuple[jax.Array, jax.Array]:
    """`(live, cut)` of `exponents` (decays' natural logarithms, base 2's where `base2`): `live` the exponents
    with each vanished token's (`precision.vanishing`'s threshold: its decay zero) set to 0, and `cut` where
    a span restarts, at each vanished token. A prefix sums `live` and restarts at a `cut`, and a span reaching
    through a cut is zero, so no sum holds a vanished token's (two of -2**127 summed are -inf; one of -2**70
    loses a later -1 to its rounding). The one reading of the threshold: a walk's chunk (`_walked`), a
    chunk's spans (`_decays_value`) and a turned call's turns' gradient (`templates.recurrence.turned`) go
    through it, where three copies of it left the turned gradient's prefixes summing vanished tokens (row
    8426, audit KPM-02)."""
    cut = exponents <= vanishing(exponents.dtype, base2)
    return jnp.where(cut, 0.0, exponents), cut


def _walked(exponents, base2: bool) -> jax.Array:
    """A chunk's whole decay in natural units, per key, as a walk's state carries it (`Derived.step`,
    `merge`): its exponents' compensated sum, or the walk's vanished decay where a token's decay vanishes
    (`_held`; two of -2**127 summed are -inf, and its residual NaN)."""
    live, cut = vanished(exponents, base2)
    summed = _scanned(live)[-1] * (math.log(2.0) if base2 else 1.0)
    return _held(jnp.where(jnp.any(cut, axis=0), _vanished_walk(exponents.dtype), summed))


def _vanished_walk(dtype) -> float:
    """A walk's vanished decay in natural units: twice its dtype's vanished exponent (`vanishing`), so its
    factors applied in turn (`scaled_exp`) are zero, where a walk's decay of `e^-120` (three gates of -40)
    takes a state of 2^100 to a normal `e^-51`, which a floor at the vanished exponent itself (-105) zeroed
    (row 9660); its last factor at it normal (`e^-36` in fp32), so every decay above it is kept."""
    return 2.0 * vanishing(dtype, base2=False)


def _held(decay: jax.Array) -> jax.Array:
    """A walk's decay in natural units held from below at its vanished one (`_vanished_walk`): zero there,
    and a walk's sums of vanished chunks finite."""
    return jnp.maximum(decay, jnp.asarray(_vanished_walk(decay.dtype), decay.dtype))


def _decays_value(exponents, base2: bool) -> _Decays:
    """The decays (`_Decays`) of a chunk's tokens' exponents, each from the compensated prefix of its
    segment: a token whose exponent vanishes (`vanishing`, its decay and every decay through it zero) ends
    one and starts the next, taken as 0 within it, so no span's sum holds a vanished token's (a prefix
    holding -2**127 twice is -inf; one holding -2**70 loses a later -1 to its rounding, its decay 1 in place
    of `exp(-1)`), and each span through one is zero."""
    live, cut = vanished(exponents, base2)
    high, low = compensated(live, restarts=cut)
    segments = jnp.cumsum(cut.astype(jnp.int32), axis=0)
    count = exponents.shape[0]
    below = (jnp.arange(count)[:, None] >= jnp.arange(count)[None, :])[:, :, None]
    gaps = (high[:, None] - high[None, :]) + (low[:, None] - low[None, :])
    # A span holds a vanished token where its ends lie in two segments, or its start in the first's.
    joined = below & (segments[:, None] == segments[None, :])
    started, ending = segments == 0, segments == segments[-1]
    # Each exponent masked before its exponential, as each span's: one across a vanished token is no sum
    # of a live span's (`exp(100)` unselected is infinite, its derivative's zero times it NaN), and its
    # decay negative zero, which no exponential is (`_crossed`).
    between = jnp.where(joined, _exp(base2, jnp.where(joined, gaps, 0.0)), -0.0)
    entering = _factors(base2, high + low, started)
    return _Decays(entering=entering,
                   to_last=_factors(base2, (high[-1] - high) + (low[-1] - low), ending),
                   whole=_factors(base2, high[-1] + low[-1], started[-1]), between=between,
                   # A token back, `entering`'s and `between`'s shifted a row: through the tokens before the
                   # reader's alone, so a key whose decay vanishes at the reader is read whole (a document's
                   # start cuts them where the walk declares its resets, `_started`).
                   entering_before=_Split(*(_back(factor, first=1.0) for factor in entering)),
                   between_before=_back(between, first=-0.0))


def _started(decays: _Decays, resets) -> _Decays:
    """`decays` with their token-back decays (`entering_before`, `between_before`) cut at each document's
    start, `resets` `[C]` the walk's declared reset operand (`Scan.reset`; none where None): a correction
    reading the state a token enters reads a reset's zero, where its own exponent (`RESET_DECAY`) is no
    mark of one, a saturated gate's as deep."""
    if resets is None:
        return decays
    at = jnp.asarray(resets, bool)[:, None]
    entering = decays.entering_before
    return decays._replace(entering_before=_Split(jnp.where(at, -0.0, entering.first),
                                                  *(jnp.where(at, 1.0, factor) for factor in entering[1:])),
                           between_before=jnp.where(at[:, None], -0.0, decays.between_before))


def _back(array, first):
    """`array` a token back along its first axis (row `i` its row `i - 1`), its first row `first`."""
    return jnp.concatenate([jnp.full_like(array[:1], first), array[:-1]], axis=0)


def _forward_one(array):
    """`_back`'s transpose: row `i` row `i + 1`'s, its last row zero (its first row's dropped)."""
    return jnp.concatenate([array[1:], jnp.zeros_like(array[:1])], axis=0)


def _crossed(decay: jax.Array) -> jax.Array:
    """Where a chunk's decay (`_decays_value`'s) is cut: a span through a vanished token (a document's start,
    or a decay that alone underflows), or a pair's future, negative zero, which a live span's decay that
    underflows (positive zero) is not: the one reading the readout's select and the pairs' take."""
    # The sign bit read as the integer of its width's: `jnp.signbit` shifts by a constant, which a checked
    # `shard_map` refuses beside a varying decay.
    bits = jax.lax.bitcast_convert_type(decay, jnp.dtype(f"int{jnp.finfo(decay.dtype).bits}"))
    return (decay == 0) & (bits < 0)


def _decays_of(exponents, base2: bool) -> _Decays:
    return _decays_rule(base2)(exponents)


@functools.cache
def _decays_rule(base2: bool) -> Callable:
    """`_decays_value` differentiated at every order (`generation.linear_tangent`): reverse mode by
    `_decays_backward`, forward mode and every order above it by the decays' own tangent, so a `jax.jvp` of
    the derived forms runs where a custom VJP alone refused it."""
    from dew.nn.kernels import generation

    def forward(exponents):
        decays = _decays_value(exponents, base2)
        return decays, decays

    def backward(decays, operands, cotangents):
        del operands
        return _decays_backward(base2, decays, cotangents)

    return contracted("test_the_derived_delta_rule_chunks_hold_their_orders")(
        generation.linear_tangent(forward, backward, functools.partial(_decays_value, base2=base2),
                                  kind=Protected()))


def _decays_backward(base2: bool, decays: _Decays, cotangents: _Decays):
    """Each exponent's cotangent as the sum of the terms whose exponent sum holds it, never one added and
    taken away again (each decay's own derivative its value times its cotangent): `entering`'s from each
    token on, `to_last`'s from each token before, `whole`'s every one, `between`'s each pair spanning it,
    `j < s <= i`, summed over the rectangle by compensated scans. A difference of two prefix sums of these
    terms loses the deep decays' gradients near zero (the oracle's `summed_ranges`)."""
    weight = math.log(2.0) if base2 else 1.0
    entering, to_last, whole = (_split_term(decay, cotangent) for decay, cotangent in
                                ((decays.entering, cotangents.entering), (decays.to_last, cotangents.to_last),
                                 (decays.whole, cotangents.whole)))
    # A decay a token back (`entering_before`, `between_before`) is its row before's: its term that row's.
    entering = entering + _forward_one(_split_term(decays.entering_before, cotangents.entering_before))
    between = (cotangents.between * decays.between
               + _forward_one(cotangents.between_before * decays.between_before))
    if between.shape[-1] > 1:
        # A decay a key's pairs' terms `[C, C, K]` formed once, ahead of their scans: fused into the first,
        # XLA:CPU formed them again in its every step, Kimi delta attention's derived forward and backward
        # 14.7 s against 1.24 at 2 x 1024 tokens, 4 heads of 128 (row 1966's probe at ea6a839c5ba, a CPU
        # host); a decay a head's, its pairs a key's alone, ran 147 ms fused against 161 so.
        between = lax.optimization_barrier(between)
    from_on = _scanned(entering, reverse=True)
    before = _earlier(_scanned(to_last))
    # Rectangle sums: each row's terms left of a column, then the rows from a column's own row down.
    left = jnp.swapaxes(_earlier(_scanned(jnp.swapaxes(between, 0, 1))), 0, 1)
    spanning = jnp.diagonal(_scanned(left, reverse=True), axis1=0, axis2=1).T
    return ((from_on + before + spanning + whole[None]) * weight,)


def _split_term(decay: _Split, cotangent: _Split):
    """A split decay's term of its exponent's gradient: the factor whose exponent moves with it
    (`_exponents`), its first's where its exponent is above the floor (the others one), its second's where
    the remainder is (the first the floor's, a constant), its rest's below both."""
    moved_first = jnp.where(decay.second < 1, cotangent.second * decay.second, cotangent.first * decay.first)
    return jnp.where(decay.rest < 1, cotangent.rest * decay.rest, moved_first)



def _earlier(sums) -> jax.Array:
    """Inclusive prefix sums along the first axis made exclusive by a shift (zero first), so no term is
    added and taken away again."""
    return jnp.concatenate([jnp.zeros_like(sums[:1]), sums[:-1]])


def _scanned(values, *, reverse: bool = False) -> jax.Array:
    """`values`' inclusive prefix sums along their first axis (suffix sums where `reverse`), compensated."""
    high, low = compensated(values, reverse=reverse)
    return high + low


def _exp(base2: bool, x):
    """A scan's decays, `2^x` or `e^x`, to fp32's rounding under every form, not the run's
    (`precision.Numerics.forms`, `precision.accurate_exp`): the default path must meet its upstream's bound,
    and a v5e's default fp32 exp, 1.5e-6 from float64, held Mamba-2's portable scan at 12.8 times its float32
    on a CPU and its layer cell past transformers' bound, where accurate the scan is 1.25 times (row 7062); a
    CPU's default is as accurate."""
    return accurate_exp(x, base2=base2)
