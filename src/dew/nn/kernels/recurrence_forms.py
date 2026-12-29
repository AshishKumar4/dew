"""The portable route's chunk forms (docs/design/algebra.md §6.9): a recurrence's state `h` (keys by values)
updated a token at a time by the affine map its walk's operands state (`Transition`), read out each token, and
walked a chunk at a time by the compact WY form written from that map (`forms`).

A token's map, each part free of the state (`_update_parts`, `_readout_parts`):

    h_t = (I - s_t B_t C_t^T) D_t h_{t-1} E_t + B_t U_t^T,    o_t = Q_t^T h_t + R_t,

`D_t = exp(z_t)` a head's scalar or each key's, `E_t = exp(e_t)` along the values (two-sided GLA's, none
elsewhere): the gated delta rule's `B = beta k`, `U = v`, `C = k`, `s = 1`; an untied erase's `C` its own
correction `-c`; GLA's and Mamba-2's no correction (`s = 0`). An additive erase (RWKV7's) corrects along a
vector of its own `A` from the state the token enters, before its decay, `h_t = D_t h_{t-1} - s_t A_t (C_t^T
h_{t-1})^T + B_t U_t^T`. The readout reads the state along its values where `values_read` (`o_t = h_t Q_t +
R_t`: Oja's rule on its transposed state), the state entering its token where `reads` is "before" (RWKV-6's),
or after its decay apart from its group's writes where "apart" (Mamba-3's ranks); `R_t` is a token's own write
weighed a key (RWKV-6's bonus). Over a chunk, with `G` the exponents' inclusive prefix (per key),
`Gamma[i, j, k] = exp(G_ik - G_jk)` for `j <= i` and `gamma = exp(G)` (`decays.chunk_decays`), the inputs each
token's correction leaves, `W`, solve the unit lower-triangular system (its inverse by doubling, products
alone), each overlap a decayed contraction over keys (`decays.paired`):

    (I + diag(s) strictly_lower(sum_k C_ik B_jk Gamma_ijk)) W = U - diag(s) (C * gamma) h_in,
    o = (Q * gamma) h_in + lower(sum_k Q_ik B_jk Gamma_ijk) W + R,
    h_out = gamma_last h_in + sum_j (B_j * exp(G_last - G_j)) W_j^T,

Mamba-2's state-space dual where no token corrects (`W = U`). The solve is linear in the entering state, so
its inverse applies to each part apart (`Corrected.solved`, `Corrected.weights`): what a chunk computes that
reads no state is formed for every chunk at once (`prepare`), the state's carry alone in sequence (`step`),
then each chunk's outputs from the state entering it at once (`mapped`). An additive erase's erased values
solve their own system through the decays a token back, `(I + diag(s) strictly_lower(gram(C, A)')) X =
diag(s) ((C * gamma') h_in + strictly_lower(gram(C, B)') U)`, `h_out` its writes less `A^T X`.

A chunk's adjoint (`backward`) is its token update's, replayed per chunk (`replay`): the chunk walked token
by token from the state entering it and differentiated, each token's state cotangent erased before its
decay's is formed, where the forms' derivative cancelled independently rounded inverse, decay and readout
paths (row 1966: an aligned key's decay gradient past the token scan's error, its exact zero lost, NaNs near
float32's largest), and, differentiated by JAX, made a program half again the replay's and slower (a 128-token
delta rule's gradient, 3,078 HLO instructions against 2,164). A token a reset marks (`RESET`, a packed
document's first) takes the exponent `decays.RESET_DECAY` in place of its own, so every decay spanning it is
zero and every other its own: the forms and their adjoint unchanged, the exponent its reset replaced given
no gradient."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import EXACT_FLOAT32, at_least_fp32, widened
from dew.nn.sharding import varied_alike

from . import recurrence_algebra
from .decays import (
    RESET_DECAY,
    Decays,
    chunk_decays,
    crossed,
    each_decayed,
    exp,
    paired,
    read_at,
    spread,
    started,
    vanished,
)
from .recurrence_algebra import issued, portable_einsum

if TYPE_CHECKING:
    from .recurrence import Reads

RESET = "first"
"""The walk's reset operand: a packed document's first tokens, each entering a zero state."""

FORMS_HELD = 64
"""The chunk forms a process keeps (`forms`), its least recently taken dropped past them: its distinct
transitions, each a walk's."""


class Transition(NamedTuple):
    """A walk's token update and readout as its operands state them (`of`: their names, the state's keys and
    values, the working dtype and whether the decay is each key's), with the delta rule (`delta`), the
    readout's `scale`, where it reads (`reads`, `group`, `values_read`) and every how many updates
    (`readout_stride`): they determine its chunk forms (`forms`) and its derivatives, so equal layers and a
    sequence's transfers share one. Its operands: queries "q", keys "k", values "v", log decays "g", write
    gates "beta"; a correction's vector "c", an additive erase's "a" beside it, a decay along the values
    "e", a token's own write's weight "own", a coupled momentum's erase keys "p" and log decay "mu", and the
    resets (`RESET`)."""

    names: frozenset[str]
    width: int
    columns: int
    work: jnp.dtype
    per_key: bool
    delta: bool
    scale: float
    reads: Reads
    group: int
    values_read: bool
    readout_stride: int

    @classmethod
    def of(cls, operands, *, delta: bool, scale: float, reads: Reads = 'after', group: int = 1,
           values_read: bool = False, readout_stride: int = 1) -> Transition:
        keys, values = operands["k"], operands["v"]
        return cls(frozenset(operands), keys.shape[-1], values.shape[-1], keys.dtype,
                   operands["g"].ndim == keys.ndim, delta, scale, reads, group, values_read, readout_stride)

    @property
    def state(self) -> tuple[int, ...]:
        """The state's shape: keys by values, a coupled momentum's pair of them."""
        return (*((2,) if self.coupled else ()), self.width, self.columns)

    @property
    def coupled(self) -> bool:
        """Whether its state is a coupled momentum's pair (`recurrence_coupled`)."""
        return "p" in self.names

    @property
    def erased(self) -> bool:
        """Whether its corrections erase along a vector of their own from the state a token enters ("a")."""
        return "a" in self.names

    @property
    def corrected(self) -> bool:
        """Whether its tokens correct the state (`s = 1`): the delta rule, a correction's own vector, an
        erase."""
        return self.delta or "c" in self.names or self.erased

    @property
    def across(self) -> bool:
        """Whether its update decays the state along its values too ("e")."""
        return "e" in self.names

    @property
    def reset(self) -> bool:
        """Whether its tokens mark resets (`RESET`)."""
        return RESET in self.names

    @property
    def apart(self) -> int:
        """The tokens of the group a readout reads apart from (`Hooks.ranks`), 0 where it reads its whole
        state."""
        return self.group if self.reads == "apart" else 0

    @property
    def reader(self) -> tuple[np.floating | float, np.floating | None]:
        """The readout's scale as the reader takes it: a shrinking one (at most 1) applied to the reader at
        each read in the working dtype (`reader_scale`, the reader then unscaled), a magnifying one multiplied
        into the reader once, so its transpose never magnifies the state before a small cotangent; `(scale,
        magnified)`, either one where the other applies."""
        typed = np.dtype(at_least_fp32(self.work)).type(self.scale)
        return (typed, None) if abs(typed) <= 1.0 else (1.0, typed)


class Forms(NamedTuple):
    """A transition's chunk forms (`forms`): `prepare(chunk, window=None)` a chunk's values that read no
    state, which a walk forms for every chunk at once, or those of a document's segment of it (`window`,
    `(origin, through)`: every other token the identity, its resets cleared), as a forked walk loads and
    stores a document's memory mid-chunk; `step(h, prepared)` `(state, kept)`, the state after the chunk and
    what it solved that its outputs read again; `mapped(prepared, h, kept)` the chunk's outputs from the
    state entering it; `replay(chunk, h, walked=None)` the chunk walked token by token from the state
    entering it, `(outputs, state)`, with a walk's own hooks around each token (`walked`, `(before, after,
    carried)`, its carried value returned besides); `backward(chunk, h, d_state, d_outputs, walked=None)` its
    derivative: the cotangent of the state entering it and of each operand but the resets', and with a
    walk's hooks (`walked`, theirs and the cotangent of what the walk carries after the chunk) the
    cotangent of what it carries before."""

    prepare: Callable
    step: Callable
    mapped: Callable
    replay: Callable
    backward: Callable


class Plain(NamedTuple):
    """A chunk's values that read no state (`Forms.prepare`) where no token corrects it: the entering
    state's `reader` `[R, K]` (`[R, V]` where the readout reads along the values), decayed already where the
    decay is each key's and the read is along the keys, else read and then decayed by `reader_decay` `[R,
    d]`; the chunk's whole `decay` `[d]`; each token's readout part free of the state (`free`); the chunk's
    own writes from zero (`written`, `[K, V]`) and their readout (`local`); a decay along the values' factor
    on the read (`across_reader`) and on the state (`across`); and where its tokens read the state entering
    them, the first token's reader (`entering`)."""

    reader: jax.Array
    decay: jax.Array
    free: jax.Array
    written: jax.Array
    local: jax.Array
    reader_decay: jax.Array | None = None
    entering: jax.Array | None = None
    across_reader: jax.Array | None = None
    across: jax.Array | None = None


class Corrected(NamedTuple):
    """A chunk's values that read no state (`Forms.prepare`) where its tokens correct it, `Plain`'s readers,
    decays and free parts beside: the writes' keys decayed to the chunk's end (`keys`, `[C, K]`), whose
    product with the values the carry solves it takes; the system's inverse applied to the values (`solved`,
    `[C, V]`) and to the entering state's correcting readers (`weights`, `[C, K]`), the values the carry
    solves `solved - weights h`; and the pairs a solved readout reads (`scores` `[R, C]`, or a readout along
    the values' keys and decays, `spread_keys`, `between`)."""

    reader: jax.Array
    decay: jax.Array
    free: jax.Array
    keys: jax.Array
    solved: jax.Array
    weights: jax.Array
    reader_decay: jax.Array | None = None
    entering: jax.Array | None = None
    scores: jax.Array | None = None
    spread_keys: jax.Array | None = None
    between: jax.Array | None = None


class Erased(NamedTuple):
    """A chunk's values that read no state (`Forms.prepare`) where its tokens erase along vectors of their
    own (`_erased`), `Plain`'s readers, decays and free parts beside: the erase's keys decayed to the chunk's
    end (`keys`), the chunk's writes from zero (`written`) and their readout (`local`), the erased values'
    system's inverse applied to the earlier writes' reads (`solved`) and to the entering state's correcting
    readers (`weights`), the erased values `solved + weights h`, and the readers' pairs with the erase
    (`scores`)."""

    reader: jax.Array
    decay: jax.Array
    free: jax.Array
    keys: jax.Array
    written: jax.Array
    solved: jax.Array
    weights: jax.Array
    local: jax.Array
    scores: jax.Array
    reader_decay: jax.Array | None = None
    entering: jax.Array | None = None


type Prepared = Plain | Corrected | Erased
"""A chunk's values that read no state (`Forms.prepare`), by how its tokens correct the state."""


@functools.lru_cache(maxsize=FORMS_HELD)
def forms(form: Transition) -> Forms:
    """`form`'s chunk forms (the module's account) of a single state (a coupled pair's are
    `recurrence_coupled.forms`')."""
    reader_scale, magnified = form.reader

    def prepare(chunk, window=None):
        return _prepared(form, chunk, window, reader_scale, magnified)

    def mapped(prepared: Prepared, h, kept=None):
        return _mapped(form, prepared, h, kept)

    def replay(chunk, h, walked=None):
        # A walk's hooks load a document's own memory where a reset would have zeroed it.
        return _replayed(form, chunk, h, walked, reset=form.reset and walked is None,
                         reader_scale=reader_scale, magnified=magnified)

    return Forms(prepare, _stepped, mapped, replay, functools.partial(replay_backward, replay))


def replay_backward(replay: Callable, chunk, h, d_state, d_outputs, walked=None):
    """A chunk's adjoint (`Forms.backward`) through its token walk (`replay`): the cotangent of the state
    entering it and of each operand but the resets', and with a walk's hooks (`walked`, theirs and the
    cotangent of what the walk carries after the chunk) the cotangent of what it carries before."""
    # The resets' booleans held, no operand of the derivative.
    operands = {name: x for name, x in chunk.items() if name != RESET}
    if walked is None:
        _, pullback = jax.vjp(lambda h, operands: replay({**chunk, **operands}, h), h, operands)
        return pullback((d_outputs, d_state))
    before, after, carried, d_carried = walked
    _, pullback = jax.vjp(lambda h, operands, carried: replay({**chunk, **operands}, h,
                                                               (before, after, carried)),
                          h, operands, carried)
    return pullback((d_outputs, d_state, d_carried))


def _update_parts(form: Transition, token: Mapping, *, reset: bool) -> tuple:
    """One token's update `(exponent, B, U, s, C, E, A)` (the module's account) from its operands without the
    walked axis: the exponent in float32 at least, `[K]` or `[1]` (a narrower prefix loses a decay's digits
    to its partials' magnitude, and float16's overflows past six resets), a reset token's `RESET_DECAY`
    where `reset`; `E` zero where the update decays no values, `A` zero where its corrections run along
    `B`."""
    keys, beta = token["k"], token["beta"]
    exponent = jnp.reshape(widened(token["g"]), (-1,))
    if reset:
        exponent = jnp.where(token[RESET], RESET_DECAY, exponent)
    write = beta * keys
    zero = jnp.zeros_like(write)
    correction = -token["c"] if "c" in token else keys if form.delta else zero
    strength = jnp.asarray(1.0 if form.corrected else 0.0, write.dtype)
    across = token["e"] if form.across else jnp.zeros((form.columns,), write.dtype)
    erase = token["a"] if form.erased else zero
    return exponent, write, token["v"], strength, correction, across, erase


def _readout_parts(form: Transition, token: Mapping, magnified) -> tuple:
    """One readout's reader `Q` (the queries, a magnifying scale's multiplied in, `Transition.reader`) and
    its part free of the state `R`: a token's own write weighed a key, `scale (q * own * beta k) . 1 v`, where
    it weighs one, else zero."""
    queries = token["q"]
    reader = queries if magnified is None else jnp.asarray(magnified, queries.dtype) * queries
    if "own" in token:
        free = form.scale * jnp.sum(queries * token["own"] * token["beta"] * token["k"]) * token["v"]
    else:
        free = jnp.zeros((form.width if form.values_read else form.columns,), queries.dtype)
    return reader, free


def _chunk_parts(form: Transition, chunk: Mapping, *, reset: bool, magnified) -> tuple:
    """A chunk's token parts `(exponent, B, U, s, C, Q, R, E, A)`, each token's (`_update_parts`), its
    readouts' every `readout_stride`-th update's (`_readout_parts`)."""
    every = {name: x for name, x in chunk.items() if name == "own"}
    walked = {name: x for name, x in chunk.items() if name not in ("own", "q")}
    exponent, write, values, strength, correction, across, erase = jax.vmap(
        lambda token: _update_parts(form, {**token, **every}, reset=reset))(walked)
    stride = form.readout_stride
    rows = {name: read_at(x, stride) for name, x in walked.items()} | {"q": chunk["q"]}
    reader, free = jax.vmap(lambda token: _readout_parts(form, {**token, **every}, magnified))(rows)
    return exponent, write, values, strength, correction, reader, free, across, erase


def _windowed(parts: tuple, window, *, stride: int) -> tuple:
    """A chunk's token parts (`_chunk_parts`) with every token outside `window` (`(origin, through)`, its
    first and last, inclusive) the identity token: exponent 0 (a unit decay), no input, correction, reader or
    free readout, so its update leaves the state as it was and its output is zero."""
    origin, through = window
    place = jnp.arange(parts[0].shape[0])
    inside = (place >= origin) & (place <= through)
    read_inside = read_at(inside, stride)

    def kept(index: int, part):
        # The readout's reader and free part (places 5 and 6) on its rows, every other part on its tokens.
        rows = read_inside if index in (5, 6) else inside
        return jnp.where(rows.reshape(-1, *([1] * (jnp.ndim(part) - 1))), part, 0)

    return tuple(kept(index, part) for index, part in enumerate(parts))


def _decayed_reads(decay, value):
    """`value` times a chunk's `decay`, its rows a crossed decay takes (`decays.crossed`) selected out
    before the product: a memory past the largest read before a document's start is no 0 times inf, nor its
    gradient (row 8560); a live span's that underflows multiplies as the recurrence does."""
    return jnp.where(crossed(decay), 0.0, value) * decay


def _prepared(form: Transition, chunk, window, reader_scale, magnified) -> Prepared:
    """`Forms.prepare`'s values (`Prepared`, the module's account): a window's tokens with no resets."""
    reset = form.reset and window is None
    parts = _chunk_parts(form, chunk, reset=reset, magnified=magnified)
    stride = form.readout_stride
    if window is not None:
        parts = _windowed(parts, window, stride=stride)
    exponent, write, values, strength, correction, reader, free, across, erase = parts
    reader = reader_scale * reader
    resets = chunk[RESET] if reset else None
    decays = started(chunk_decays(exponent), resets)
    entering = None
    if form.reads == "before":
        # A token reading the state it enters reads the one the token before it left: the forms' reader of
        # each token its next token's (none where that one enters a zero state, a reset's), so each form's
        # output is the next token's; the first token's reader, whose read of the state entering the chunk
        # `_entered` makes. Every token's part free of the state is its own, added after (`_mapped`).
        if resets is not None:
            reader = jnp.where(resets[:, None], 0.0, reader)
        entering = reader[0]
        reader = jnp.concatenate([reader[1:], jnp.zeros_like(reader[:1])])
    read_entering = read_at(decays.entering, stride)
    if form.per_key and not form.values_read:
        memory_reader, reader_decay = _decayed_reads(read_entering, reader), None
    else:
        memory_reader, reader_decay = reader, read_entering
    scores = (None if form.values_read else
              paired(reader, write, decays.between, "scores", apart=form.apart, stride=stride))
    common = {"reader": memory_reader, "decay": decays.whole, "reader_decay": reader_decay, "free": free,
              "entering": entering}
    if form.erased:
        return Erased(**common, **_erased(reader, write, values, strength, correction, erase, decays, scores,
                                          form))
    if form.corrected:
        solved, weights = _solved(_inverse(strength, paired(correction, write, decays.between, "gram",
                                                            apart=1)),
                                  values, _rows(strength, _decayed_reads(decays.entering, correction)))
        if form.values_read:
            return Corrected(**common, keys=write * decays.to_last, solved=solved, weights=weights,
                             spread_keys=write, between=decays.between)
        return Corrected(**common, keys=write * decays.to_last, solved=solved, weights=weights, scores=scores)
    if form.across:
        along = chunk_decays(across)
        return Plain(**common, written=issued("carry", (write * decays.to_last).T, values * along.to_last),
                     local=each_decayed(scores, values, along.between, stride=stride),
                     across_reader=read_at(along.entering, stride), across=along.whole)
    local = (spread(reader, values, write, decays.between, issue=_read_locally, stride=stride)
             if form.values_read else issued("readout_local", scores, values))
    return Plain(**common, written=issued("carry", (write * decays.to_last).T, values), local=local)


def _erased(reader, write, values, strength, correction, erase, decays: Decays, scores,
            form: Transition) -> dict:
    """An additive erase's prepared values (`Erased`): its erased values' system through the decays a token
    back, its inverse applied to the entering state's correcting readers (`weights`) and to the earlier
    writes' reads (`solved`), its erase's keys decayed to the chunk's end (`keys`), its writes from zero
    (`written`), the readout of its writes (`local`) and its readers' pairs with its erase (`scores`)."""
    inverse = _inverse(strength, paired(correction, erase, decays.between_before, "gram", apart=1, back=True))
    given = issued("apply", _rows(strength, paired(correction, write, decays.between_before, "gram", apart=1,
                                                   back=True)), values)
    solved, weights = _solved(inverse, given, _rows(strength, _decayed_reads(decays.entering_before,
                                                                             correction)))
    return {"keys": erase * decays.to_last, "written": issued("carry", (write * decays.to_last).T, values),
            "solved": solved, "weights": weights, "local": issued("readout_local", scores, values),
            "scores": paired(reader, erase, decays.between, "scores", apart=form.apart,
                             stride=form.readout_stride)}


def _rows(strength, x):
    """`x`'s rows each scaled by its token's correction's `strength`."""
    return strength[:, None] * x


def _inverse(strength, overlaps):
    """The solve's inverse less its unit diagonal, `(I + diag(s) strictly_lower(overlaps))^-1 - I`
    (`_lowered`)."""
    return _lowered(_rows(strength, overlaps))


def _solved(inverse, values, weights) -> tuple:
    """The solve's inverse applied to its sides apart (its unit diagonal outside the product, `given + L
    given`): to the values and to the entering state's correcting readers."""
    return (values + issued("apply", inverse, values), weights + issued("apply", inverse, weights))


def _read_locally(name: str, left, right):
    """A readout along the values' products (`decays.spread`'s `issue`), each a readout of the chunk's
    values (`recurrence_algebra.READOUTS`)."""
    del name
    return issued("readout_local", left, right)


def _stepped(h, prepared: Prepared):
    """The state after a prepared chunk and the values it solved (`Forms.step`): the entering state decayed
    (each key a crossed decay takes selected out first, so a memory past the largest before a document's
    start is no 0 times inf), along its values too where it decays them, and the chunk's writes; its
    corrected values `solved - weights h` (an erase's erased values `solved + weights h`), which its outputs
    read again; none where its tokens correct nothing."""
    decayed = jnp.where(crossed(prepared.decay)[:, None], 0.0, h) * prepared.decay[:, None]
    match prepared:
        case Erased():
            kept = prepared.solved + issued("correct", prepared.weights, h)
            leaving = decayed + prepared.written - issued("carry", prepared.keys.T, kept)
        case Corrected():
            kept = prepared.solved - issued("correct", prepared.weights, h)
            leaving = decayed + issued("carry", prepared.keys.T, kept)
        case Plain():
            kept = None
            if prepared.across is not None:
                decayed = decayed * prepared.across[None, :]
            leaving = decayed + prepared.written
    return leaving, kept


def _mapped(form: Transition, prepared: Prepared, h, kept):
    """A chunk's outputs from the state `h` entering it and the values its step solved (`Forms.mapped`): the
    entering state's read through its readers' decays, the readout of the chunk's values, and each token's
    part free of the state; where its tokens read the state entering them, each output the next token's, the
    first's read of `h` before them (`_entered`)."""
    memory = issued("readout_memory", prepared.reader, h.T if form.values_read else h)
    if prepared.reader_decay is not None:
        memory = _decayed_reads(prepared.reader_decay, memory)
    match prepared:
        case Erased():
            outputs = (memory + prepared.local) - issued("readout_local", prepared.scores, kept)
        case Corrected() if form.values_read:
            outputs = memory + spread(prepared.reader, kept, prepared.spread_keys, prepared.between,
                                      issue=_read_locally, stride=form.readout_stride)
        case Corrected():
            outputs = memory + issued("readout_local", prepared.scores, kept)
        case Plain():
            if prepared.across_reader is not None:
                memory = memory * prepared.across_reader
            outputs = memory + prepared.local
    if prepared.entering is not None:
        outputs = _entered(outputs, prepared.entering, form.values_read, h)
    return outputs + prepared.free


def _entered(outputs, reader, values_read: bool, h):
    """A chunk's outputs whose tokens read the state entering them (`Plain.entering`): the forms' outputs each
    the next token's, the first token's read (`reader`) of the state `h` entering the chunk before them."""
    first = scaled_read(h, reader, values_read, 1.0)
    return jnp.concatenate([first[None].astype(outputs.dtype), outputs[:-1]])


def scaled_read(h, reader, values_read: bool, scale: np.floating | float, *, row_sum: bool = False):
    """A scaled read along the state's keys or values, its rank-one part (`h` a pair `(b, u)`) contracted
    before it is formed."""
    # The coupled token's ordinary read is a sum of elementwise products, not a dot.
    if row_sum:
        return jnp.sum((scale * reader)[:, None] * h, axis=0)
    # As in the reference, scale the reader before the product. A NumPy scalar has a
    # declared precision whereas a Python float takes the precision of the reader.
    reader, *state = varied_alike((reader, *h) if isinstance(h, tuple) else (reader, h))
    reader = (jnp.asarray(scale) if isinstance(scale, np.floating) else scale) * reader
    if isinstance(h, tuple):
        left, right = state
        return (portable_einsum("j,j,i->i", reader, right, left) if values_read
                else portable_einsum("i,i,j->j", reader, left, right))
    return portable_einsum("j,ij->i" if values_read else "i,ij->j", reader, state[0])


def carry_type(h, *parts) -> jnp.dtype:
    """The type a token walk carries its state in: the state's and its update's parts' (each token's decay,
    input and values, its correction's strength and vector, its decay along the values and its erase's
    vector; its readout's none), float32 at least, so operands wider than the state widen it once (a float32
    state's walk over float64 operands, x64's)."""
    return at_least_fp32(jnp.result_type(h, *parts))


def one_token(along: Mapping) -> dict:
    """The type of one token of operands laid along their first axis, even where there are no tokens to
    index."""
    return {name: jax.ShapeDtypeStruct(x.shape[1:], x.dtype, weak_type=jax.typeof(x).weak_type)
            for name, x in along.items()}


def _by_stride(values, count: int, stride: int):
    """The updates for each emitted row, with no extra axis at unit stride."""
    if stride == 1:
        return values
    return jax.tree.map(lambda x: x.reshape(count // stride, stride, *x.shape[1:]), values)


def _replayed(form: Transition, chunk: Mapping, h, walked, *, reset: bool, reader_scale, magnified) -> tuple:
    """The chunk walked token by token from the state `h` entering it (`Forms.replay`), each readout row read
    after its last update (`readout_stride`), a walk's hooks (`walked`) around each token.

    Keep operand arithmetic inside each step so a reader scale or gate meets
    its adjoint before the products, including in second derivatives. Shared
    operands enter as rows so their adjoints sum outside the scan.
    """
    stride = form.readout_stride
    updates = {name: x for name, x in chunk.items() if name not in ("own", "q")}
    count = next(iter(updates.values())).shape[0]
    updates |= {name: jnp.broadcast_to(x, (count, *x.shape)) for name, x in chunk.items() if name == "own"}
    queries = chunk["q"]
    group = form.apart
    # Only the update widens the carry.
    carried = carry_type(h, *(part.dtype for part in jax.eval_shape(
        lambda token: _update_parts(form, token, reset=reset), one_token(updates))))
    h = h.astype(carried)

    def advance(h, apart, step, t, emits: bool):
        exponent, write, values, strength, correction, across, erase = _update_parts(form, step, reset=reset)
        readout = _readout_parts(form, step, magnified) if emits else None
        # A reset clears the entering read. A vanishing decay only clears what
        # passes through the decay, so select those rows before multiplying.
        entered = h
        if reset and (form.erased or form.reads == "before"):
            entered = jnp.where(step[RESET], 0.0, h)
        _, cut = vanished(exponent)
        h = jnp.where(cut[:, None], 0.0, h)
        decay = jnp.broadcast_to(exp(exponent), (h.shape[0],))
        factors = decay[:, None]
        if form.across:
            h = h * exp(across)[None, :]
        if group:
            apart = jnp.where(t % group == 0, h, jnp.where(cut[:, None], 0.0, apart)) * factors
        early = group or form.reads == "before"
        h, output = _replay_step(form, h, write, values, strength, correction, erase, entered, decay, factors,
                                 reader_scale, None if early else readout)
        if early and readout is not None:
            read = scaled_read(apart if group else entered, readout[0], form.values_read, reader_scale)
            output = read + readout[1]
        return h, apart, output

    def row(state, inputs):
        h, apart, own = state
        index, substeps, query = inputs
        output = None
        # A nested scan reordered the substeps' decay gradients beyond the
        # token reference's error. The stride is static even for a forked walk.
        for place in range(stride):
            t = None if index is None else index * stride + place
            step = substeps if stride == 1 else jax.tree.map(lambda x, at=place: x[at], substeps)
            # An emitting update reads its row's query beside its own operands, which a walk's hooks see.
            emits = place == stride - 1
            if emits:
                step = {**step, "q": query}
            if walked is not None:
                h, step, own = walked[0](t, h, step, own)
                h = h.astype(carried)
            h, apart, output = advance(h, apart, step, t, emits)
            if walked is not None:
                output, own = walked[1](t, h, output, own)
        return (h, apart, own), output

    indices = jnp.arange(count // stride) if walked is not None or group else None
    initial = (h, h if group else None, None if walked is None else walked[2])
    (h, _, own), outputs = lax.scan(row, initial, (indices, _by_stride(updates, count, stride), queries))
    return (outputs, h) if walked is None else (outputs, h, own)


def _replay_step(form: Transition, h, write, values, strength, correction, erase, entered, decay, factors,
                 scale, readout: tuple | None = None):
    """Update the state and optionally emit a readout, keeping each precision split explicit."""
    along = form.values_read
    if form.erased:
        # The correction reads the state the token enters, before its decay (RWKV7's erase); its adjoint
        # meets the entering state's cotangent beside the decay's, mirrored. The token's own update, its
        # write less its erase along its own vector, is read apart from the state it enters, whose decay a
        # read along the keys takes on the query, as the decode step reads them
        # (`dew.nn.kernels.recurrence.update`): read through the decayed state's own rounding, a packed
        # additive erase's worst gradient row was past the decode step's.
        read = jnp.sum(correction[:, None] * entered, axis=0)
        update = write[:, None] * values[None, :] - erase[:, None] * (strength * read)[None, :]
        if readout is None:
            return h * factors + update, None
        query, free = readout
        if along:
            h = h * factors + update
            return h, scaled_read(h, query, along, scale) + free
        output = scaled_read(h, query * decay, along, scale) + scaled_read(update, query, along, scale) + free
        return h * factors + update, output
    if not form.per_key:
        # A correction only where the form has one: replayed absent (zero strength and reads), its transpose
        # still multiplied the memory's cotangent by the zero write key and summed it over the keys, so an
        # overflowing cotangent at one key (an inf the recurrence a token at a time also reaches) spread NaN
        # to every key (row 15313).
        transition = h
        if form.corrected:
            read = jnp.sum(correction[:, None] * h, axis=0)
            transition = h - write[:, None] * (strength * read)[None, :]
        # The scalar decay as a product of no contraction: the same multiply forward, its decay's cotangent
        # one contraction over the state where a reduction of rounded products took a turned call's
        # forked log decay gradient past the token walk's (a read of the decayed reader instead
        # underflows a reader the state's magnitude rescues); exact float32, as the multiply it stands for.
        transitioned = lax.dot_general(transition, decay[0].astype(transition.dtype), (((), ()), ((), ())),
                                       precision=EXACT_FLOAT32)
        h = transitioned + write[:, None] * values[None, :]
        if readout is None:
            return h, None
        return h, (scaled_read(transitioned, readout[0], along, scale)
                   + scaled_read((write, values), readout[0], along, scale) + readout[1])
    decayed = h * factors
    if form.corrected:
        values = values - strength * jnp.sum(correction[:, None] * decayed, axis=0)
    h = decayed + write[:, None] * values[None, :]
    return (h, None) if readout is None else (h, scaled_read(h, readout[0], along, scale) + readout[1])


def _lowered(overlaps):
    """`(I + overlaps)^-1` less its unit diagonal, `overlaps` strictly lower: the inverse by doubling
    (`recurrence_algebra.doubled` of `-overlaps`), each product the portable math's, log2(C) levels of
    products where a forward substitution took C dependent row steps (a chunk's 64 launches in sequence).
    The solve applies it with the unit diagonal outside the product (`_solved`, `given + L given`), so the
    product rounds the off-diagonal terms alone. Differentiated at every order (`_lowered_rule`): its reverse
    derivative, with `X = I + L`, `-X^T dL X^T` below the diagonal, its tangent the doubling's own."""
    return _lowered_rule()(overlaps)


def _doubled(overlaps):
    """`_lowered`'s doubling, its products the portable math's (`recurrence_algebra.issued`'s "merge")."""
    return _below(recurrence_algebra.doubled(-overlaps, issued))


def _inverse_tangent(lower, d_overlaps):
    """The tangent of `(I + overlaps)^-1 - I` (`lower`) along `d_overlaps`, the inverse's law: with
    `X^-1 = I + lower`, `d(X^-1) = -X^-1 d_overlaps X^-1`, strictly lower as both are. Linear in its
    direction, so its reverse is its transpose (`_lowered_rule`), derived, never stated beside it."""
    return _below(-_applied(lower, _applied(lower.T, _below(d_overlaps).T).T))


def _applied(lower, given):
    """`(I + lower) @ given`, the identity outside the product."""
    return given + recurrence_algebra.portable("product", lower, given)


def _below(square):
    """`square`'s strictly lower part."""
    return jnp.where(jnp.tril(jnp.ones(square.shape, bool), -1), square, 0.0)


@functools.cache
def _lowered_rule() -> Callable:
    """`_doubled` differentiated at every order (`derivatives.bind`, a stated reverse): reverse mode by the
    transpose of the inverse's law (`_inverse_tangent`), forward mode and every order above it by the
    doubling's tangent, so a `jax.jvp` of the forms runs where a custom VJP alone refused it."""
    def forward(overlaps):
        lower = _doubled(overlaps)
        return lower, lower

    def pulled(lower, operands, d_lower, live):
        # The law's transpose (`jax.linear_transpose`): the overlaps' cotangent derived from the tangent.
        if not live:
            return ()
        return jax.linear_transpose(functools.partial(_inverse_tangent, lower), operands[0])(d_lower)

    return bind(Statement("test_the_derived_delta_rule_chunks_hold_their_orders", meaning=_doubled),
                Realization(_doubled, pulled=pulled, forward=forward))
