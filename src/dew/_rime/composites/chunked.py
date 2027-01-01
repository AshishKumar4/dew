"""The chunked delta rule's Rime launches (`rime.recurrence_chunk_{wu,h,o,wu_bwd}` forward and the WY form's
backward, `rime.recurrence_chunk_bwd_{dq_dh,wy_key}` the rest of the backward), each a `stablehlo.composite`
whose decomposition is its launch's meaning in at least fp32 (rime-ptx `chunk_fwd.rs`, `chunk_bwd.rs`).

Every operand lies as a layer holds it, `[B, T, H, D]`: the queries and keys a key head's (`Hk`), the rest a
value head's (`Hv`, each key head read by `Hv / Hk` of them); a head's decay its tokens' natural-log steps
`F32 [B, T, Hv]` (`step_exponents`: each exponent a sum of the steps it spans, `_exponents`), a key
dimension's each chunk's cumulative base-2 log decays `[B, T, Hv, Dk]` (a document's within it from its own
first token, its products reading one document's differences alone); a correction's reads of its own (`[B,
T, Hk, Dk]`, an erase along a read: the WY launch's Gram rows and `W`'s keys, else the keys); the write gates
`F32 [B, T, Hv]`. The live state is `F32 [B, Hv, Dk, Dv]`. Its history `[B, Hv, NC, Dk, Dv]` is fp32 where
the adjoint consumes it and in the tokens' dtype where only the output product reads it; a launch keeping its
intermediates `whole` holds its states, scores and their adjoints' tapes and products' operands in fp32, its
tokens in their own dtype. A row's chunks
are a table, `int32 [B, NC, 4]` (`table`): each chunk's first token, its tokens and the documents starting at
its rows, a 64-bit mask over its last two words (bit `r` row `r`, `_documents`), the chunks past a row's last
of no tokens. Row zero's bit starts a document whose state enters as zero; a later row's starts one within the
chunk: each product keeps to one document's rows, the entering state meets the chunk's first document alone
(`W`'s rows past it zero) and the leaving state is its last document's. A launch over rows whose tokens run in
turn reads no table (`has_chunks` false), its decomposition their dense one (`dense_table`).

A forked call's walks (`slots_given`, `slots_held`) read a table of memories in the entering state's place,
its given ones `F32 [B, S', Hv, Dk, Dv]`, and a forks table after the chunk table, `int32 [B, NC, 2]`: each
document's first chunk the slot it enters (one-based over the given memories, then the held; zero, a zero
memory; -1 at every other chunk), its last the held slot it leaves its final in (zero elsewhere and for none);
the states' walk returns the held memories `F32 [B, H, Hv, Dk, Dv]` after its results, zero until stored, and
the gradient's walk the given memories' gradient in the entering state's and the held ones' after its own."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import rime as _rime
from jax import lax

from dew.nn.precision import widened
from dew.nn.sharding import varying_like

from .common import SCHEMA, _emit, _take_optional

CHUNK: int = _rime.RECURRENCE_CHUNK
"""The tokens of a chunk, Rime's chunked launches' as Rime states it."""

DIM_QUANTUM: int = SCHEMA["recurrence_dim_quantum"]
"""The multiple a chunked launch's key and value widths take, its products' tensor-core tiles' as Rime
states it."""

_MASK_WORDS = _rime.CHUNK_TABLE_WORDS - 2
"""The words after the first token and length, one bit per document start, low word first."""

_WORD_BITS = jnp.iinfo(jnp.int32).bits

RCP_LN2: float = 1 / math.log(2)
"""1 / ln 2: Rime's chunked launches exponentiate their decays in base two (`ex2`)."""


def aligned_table(first, count, opens):
    """Chunks that start or continue a single document each. Only the first bit can be set."""
    return jnp.stack([first, count, opens.astype(jnp.int32), *([jnp.zeros_like(first)] * (_MASK_WORDS - 1))],
                     axis=-1)


def dense_table(batch: int, length: int, starts=None) -> jax.Array:
    """The chunk table of rows whose `length` tokens run in turn, `int32 [B, ceil(T / C), 4]`: chunks of
    `CHUNK` tokens, the last a tail. `starts` marks each document's first token where given. Build
    the mask from iotas so a decomposition never hands its composite an extra constant operand."""
    first = jnp.arange(0, length, CHUNK, dtype=jnp.int32)
    count = jnp.minimum(CHUNK, length - first)
    if starts is None:
        row = aligned_table(first, count, jnp.zeros_like(first))
        return jnp.broadcast_to(row, (batch, *row.shape))
    marked = jnp.pad(jnp.asarray(starts, jnp.int32), ((0, 0), (0, first.size * CHUNK - length)))
    columns = marked.reshape(batch, first.size, CHUNK)
    words = jnp.pad(columns, ((0, 0), (0, 0), (0, _MASK_WORDS * _WORD_BITS - CHUNK)))
    bits = jnp.left_shift(words.reshape(batch, first.size, _MASK_WORDS, _WORD_BITS),
                          lax.iota(jnp.int32, _WORD_BITS))
    mask = jnp.sum(bits, axis=-1, dtype=jnp.int32)
    span = jnp.broadcast_to(jnp.stack([first, count], axis=-1), (batch, first.size, 2))
    return jnp.concatenate([span, mask], axis=-1)


def document_starts(table):
    """Each chunk's mask as one integer per token, including the chunk's first row."""
    bits = jnp.right_shift(table[..., 2:, None], lax.iota(jnp.int32, _WORD_BITS)) & 1
    return bits.reshape(*table.shape[:2], _MASK_WORDS * _WORD_BITS)[..., :CHUNK]


def _documents(table):
    """Each chunk row's document within its chunk, `int32 [B, NC, C]`: the documents its table's mask starts
    at its rows past the first up to it, zero for the one its first row begins or continues, so two rows lie
    in one document where theirs are equal. Formed of iotas in the trace that reads it, as the dense table
    is."""
    marks = document_starts(table)
    return jnp.cumsum(marks, axis=-1) - marks[..., :1]


def _reset(table):
    """Whether each chunk starts a document, `[B, NC]`: its mask's first row, its state entering as zero."""
    return (table[..., 2] & 1) != 0


def _ends(documents):
    """Each chunk's rows of its first document, `[B, NC, C]`, which its entering state meets; of its last,
    which its leaving state is; and whether it is one document throughout, `[B, NC]`, its entering state
    reaching its leaving one (`_documents`)."""
    return documents == 0, documents == documents[..., -1:], documents[..., -1] == 0


def _laid(table, length: int):
    """A table's rows `[B, NC, C]`: each chunk row's token (a row past the chunk's tokens its last token's, a
    chunk of none its first's), whether it is one of the chunk's tokens, and each chunk's last row."""
    first, tokens = table[..., 0], table[..., 1]
    rows = jnp.arange(CHUNK, dtype=jnp.int32)
    held = rows < tokens[..., None]
    at = jnp.clip(first[..., None] + jnp.minimum(rows, jnp.maximum(tokens[..., None] - 1, 0)), 0, length - 1)
    return at, held, jnp.maximum(tokens - 1, 0)


def _chunked(x, at, held=None):
    """`x` `[B, T, ...]` at a table's rows (`_laid`), `[B, NC, C, ...]` in at least fp32: zero past a chunk's
    tokens where `held` is given, else each such row its chunk's last token's (a decay's)."""
    batch, chunks, rows = at.shape
    taken = jnp.take_along_axis(x, at.reshape(batch, -1, *([1] * (x.ndim - 2))), axis=1)
    taken = taken.reshape(batch, chunks, rows, *x.shape[2:]).astype(jnp.promote_types(x.dtype, jnp.float32))
    if held is None:
        return taken
    return jnp.where(held.reshape(*held.shape, *([1] * (x.ndim - 2))), taken, 0)


def _tokened(y, at, held, length: int, dtype):
    """`y` `[B, NC, C, ...]` at its tokens `[B, T, ...]` in `dtype` (`_chunked`'s inverse), each token its one
    chunk row's."""
    batch = y.shape[0]
    place = jnp.where(held, at, length).reshape(batch, -1)
    flat = y.reshape(batch, -1, *y.shape[3:]).astype(dtype)
    rows = jnp.arange(batch)[:, None]
    return jnp.zeros((batch, length, *y.shape[3:]), dtype).at[rows, place].set(flat, mode="drop")


def _carried(*operands) -> jnp.dtype:
    """The dtype a walk's carried states take of the `operands` its steps read (its chunks, its given states;
    None where not given): at least fp32, as the launches hold them (`widened`), and every operand's where one
    is wider (a float64 reference's tokens over a given fp32 state), so each step's state is its carry's."""
    return jnp.result_type(jnp.float32, *(x.dtype for x in operands if x is not None))


def _grouped(x, heads: int):
    """A key head's operand `[..., Hk, D]` at each of the `heads` value heads reading it (`h // (Hv / Hk)`).
    """
    return jnp.repeat(x, heads // x.shape[-2], axis=-2)


READOUTS = ("after", "before", "apart")
"""The state a chunk's query reads (Rime's `ChunkReadout`): after its token's update, before it, or after its
decay apart from the writes of its group of `ranks` tokens."""


def _queried(gc, readout: str):
    """Each token's query's exponent, `[B, NC, C, Hv(, Dk)]` of the chunk's cumulative ones `gc`: its own, or
    before its update its token's before, zero at a chunk's first (no exponent negated)."""
    if readout != "before":
        return gc
    return jnp.concatenate([jnp.zeros_like(gc[:, :, :1]), gc[:, :, :-1]], axis=2)


def _read(readout: str, ranks: int):
    """Whether a chunk's token `i` reads token `j`'s write, `[C, C]`: `j <= i` after its update, `j < i`
    before it, `j / R < i / R` apart from its group's. Formed of iotas in the trace that reads it, as the
    dense table is (`dense_table`): no constant a decomposition closes over."""
    i, j = (lax.broadcasted_iota(jnp.int32, (CHUNK, CHUNK), axis) for axis in (0, 1))
    return {"after": j <= i, "before": j < i, "apart": j // ranks < i // ranks}[readout]


class _Exponents(NamedTuple):
    """A chunk's base-two exponents of its decay as its launches read them (`_exponents`): each row's from the
    chunk's start `own` `[B, NC, C, Hv(, Dk)]`, each query's `queried` (`_queried`), each pair's `relative`,
    `gq_i - g_j` `[B, NC, Hv, C, C(, Dk)]`, each row's to the chunk's last token `to_end` `[B, NC, C, Hv(,
    Dk)]` and the chunk's own `fall` `[B, NC, Hv(, Dk)]`."""

    own: jax.Array
    queried: jax.Array
    relative: jax.Array
    to_end: jax.Array
    fall: jax.Array


def _exponents(g, at, held, last, shape: tuple[int, ...], *, per_key: bool, steps: bool,
               readout: str = "after") -> _Exponents:
    """A chunk's exponents (`_Exponents`) of a launch's decay `g` at a table's rows (`_laid`), each query's
    the one its `readout` names: zero where `g` is None (`shape`'s); a head's natural-log steps where `steps`
    (`step_exponents`), each exponent the sum of the base-two steps it spans alone (`_spans`), so a pair's, a
    row's to the chunk's end and their transposes sum each step's own terms, never the difference of two
    sums that share them, which a decay near zero leaves to the rounding of the sums (row 21335); else each
    chunk's cumulative exponents, every other their differences."""
    if steps:
        pairs, own = _spans(_chunked(g, at, held) * RCP_LN2)
        # Before its update a query reads its token's before's exponent: the pairs of the row above.
        relative = (jnp.concatenate([jnp.zeros_like(pairs[..., :1, :]), pairs[..., :-1, :]], axis=-2)
                    if readout == "before" else pairs)
        index = jnp.broadcast_to(last[:, :, None, None, None], (*pairs.shape[:3], 1, CHUNK))
        to_end = jnp.moveaxis(jnp.take_along_axis(pairs, index, axis=-2)[..., 0, :], 2, 3)
        return _Exponents(own, _queried(own, readout), relative, to_end, _fall(own, last, per_key=False))
    gc = _chunked(g, at) if g is not None else jnp.zeros(shape, jnp.float32)
    gq = _queried(gc, readout)
    g, gq = jnp.moveaxis(gc, 2, 3), jnp.moveaxis(gq, 2, 3)
    relative = gq[..., :, None, :] - g[..., None, :, :] if per_key else gq[..., :, None] - g[..., None, :]
    fall = _fall(gc, last, per_key)
    return _Exponents(gc, _queried(gc, readout), relative, fall[:, :, None] - gc, fall)


def _decays(exponents: _Exponents, documents, *, per_key: bool, readout: str = "after", ranks: int = 1):
    """`2^(gq_i - g_j)` of a chunk's rows `j` of one document (`_documents`) that row `i` reads (`_read`),
    `[B, NC, Hv, C, C]` (`[..., C, C, Dk]` a key dimension's), zero elsewhere (`_Exponents.relative`)."""
    read = _read(readout, ranks)
    read = read[..., None] if per_key else read
    one = (documents[..., :, None] == documents[..., None, :])[:, :, None]
    read = read & (one[..., None] if per_key else one)
    return jnp.where(read, jnp.exp2(jnp.where(read, exponents.relative, 0)), 0)


def _product_operand(x, dtype):
    """Round a tensor-core operand to the token type, then accumulate in at least fp32."""
    return widened(x.astype(dtype))


def _scores(a, b, exponents: _Exponents, documents, per_key: bool, readout: str = "after", ranks: int = 1):
    """`sum_d a_i,d b_j,d 2^(gq_i - g_j)` of a chunk's rows `j` of one document that `i` reads (`_decays`),
    `[B, NC, Hv, C, C]`: `a`, `b` `[B, NC, C, Hv, D]`."""
    decays = _decays(exponents, documents, per_key=per_key, readout=readout, ranks=ranks)
    if per_key:
        return jnp.einsum("bnihd,bnjhd,bnhijd->bnhij", a, b, decays)
    return jnp.einsum("bnihd,bnjhd->bnhij", a, b) * decays


def _fall(gc, last, per_key: bool):
    """Each chunk's exponent at its last token, `[B, NC, Hv(, Dk)]`."""
    index = last.reshape(*last.shape, 1, 1, *([1] if per_key else []))
    index = jnp.broadcast_to(index, (*gc.shape[:2], 1, *gc.shape[3:]))
    return jnp.take_along_axis(gc, index, axis=2)[:, :, 0]


def _decayed(state, fall, per_key: bool):
    """A state `[B, Hv, Dk, Dv]` (or its adjoint) through a chunk's decay, `2^g_last`: a head's `fall` `[B,
    Hv]`, a key dimension's `[B, Hv, Dk]` each key's row."""
    return state * jnp.exp2(fall)[..., None] if per_key else state * jnp.exp2(fall)[..., None, None]


def _scaled(x, g):
    """`x` `[..., D]` by `2^g`, a head's `g` `[...]` or a key dimension's `[..., D]`."""
    return x * jnp.exp2(g if g.ndim == x.ndim else g[..., None])


def _leaving(x, to_end, leaving):
    """Scale each write to the chunk's end within its last document (`_Exponents.to_end`). Earlier documents
    contribute zero. Their cumulative exponents have a different origin, so a difference
    across the reset can overflow even before multiplication by a zero key or adjoint."""
    live = leaving.reshape(*leaving.shape, *((1,) * (to_end.ndim - leaving.ndim)))
    return _scaled(x, jnp.where(live, to_end, -jnp.inf))


def _spans(steps):
    """A head's chunk exponents from its tokens' base-two steps `[B, NC, C, Hv]` (zero past its tokens): each
    row pair's, the steps past row `j` up to row `i` summed `[B, NC, Hv, C, C]`, and each row's own from the
    chunk's start `[B, NC, C, Hv]`, sums of the steps alone, so their transposes sum each step's terms with no
    difference of two sums that share them (`_exponents`)."""
    rows = jnp.arange(CHUNK)
    upto = jnp.where(rows[None, :] <= rows[:, None], jnp.moveaxis(steps, 2, 3)[..., None, :], 0)
    reaching = jnp.flip(jnp.cumsum(jnp.flip(upto, -1), -1), -1)
    pairs = jnp.concatenate([reaching[..., 1:], jnp.zeros_like(reaching[..., :1])], axis=-1)
    return pairs, jnp.moveaxis(reaching[..., 0], -1, 2)


def _wu_meaning(k, v, beta, g, reads, table, *, decay: str, step_exponents: bool):
    """The WY launch's meaning: each chunk's `A = tril(beta_i R_i.K_j 2^(g_i - g_j), -1)` of one document's
    rows (`R` the reads, else the keys), its inverse `T = (I + A)^-1`, `W = T (beta R 2^g)` (its rows past the
    chunk's first document zero, the entering state none of theirs) and `U = T (beta V)`, each in the tokens'
    dtype; `k` and `reads` a value head's; a head's exponents its steps' sums where `step_exponents`
    (`_exponents`)."""
    length, per_key = v.shape[1], decay == "per_key_dim"
    at, held, last = _laid(table, length)
    documents = _documents(table)
    entering, _, _ = _ends(documents)
    kc, vc, bc = (_chunked(x, at, held) for x in (k, v, beta))
    rc = kc if reads is None else _chunked(reads, at, held)
    exponents = _exponents(g, at, held, last, bc.shape, per_key=per_key, steps=step_exponents)
    gc = exponents.own
    a = jnp.tril(_scores(rc, kc, exponents, documents, per_key), -1) * jnp.moveaxis(bc, 2, 3)[..., None]
    eye = jnp.eye(CHUNK, dtype=a.dtype)
    inverse = jax.scipy.linalg.solve_triangular(eye + a, jnp.broadcast_to(eye, a.shape), lower=True,
                                                unit_diagonal=True)
    weighted = _scaled(rc, gc) * (bc * entering[..., None])[..., None]
    w = jnp.einsum("bnhij,bnjhd->bnihd", inverse, weighted)
    u = jnp.einsum("bnhij,bnjhd->bnihd", inverse, vc * bc[..., None])
    rows = jnp.moveaxis(inverse, 2, 3)
    return (_tokened(w, at, held, length, v.dtype), _tokened(u, at, held, length, v.dtype),
            _tokened(rows, at, held, length, v.dtype))


def _wu_decomp(*operands, decay: str, has_reads: bool = False, has_chunks: bool = False,
               step_exponents: bool = False, key_tape: bool = False, **attrs):
    del attrs
    k, v, beta = operands[:3]
    (g, reads, table), _ = _take_optional(operands, 3, decay != "none", has_reads, has_chunks)
    table = dense_table(v.shape[0], v.shape[1]) if table is None else table
    heads = v.shape[2]
    reads = None if reads is None else _grouped(reads, heads)
    formed = _wu_meaning(_grouped(k, heads), v, beta, g, reads, table, decay=decay,
                         step_exponents=step_exponents)
    if not key_tape:
        return formed
    return (*formed, _key_tape(_grouped(k, heads), g, table, k.dtype))


def _key_tape(k, g, table, dtype):
    """Each key as its chunk's state reads it, `K 2^(g_last - g)` `[B, T, Hv, Dk]` in `dtype` (the keys'),
    its rows past its chunk's last document zero (`_leaving`): the WY launch's `key_tape`, which the state
    walk and its adjoint read in the keys' place (`_h_decomp`, `_dq_dh_decomp`) where a decay per key
    dimension would have them read its every exponent."""
    length = k.shape[1]
    at, held, last = _laid(table, length)
    _, leaving, _ = _ends(_documents(table))
    exponents = _exponents(g, at, held, last, (), per_key=True, steps=False)
    return _tokened(_leaving(_chunked(k, at, held), exponents.to_end, leaving), at, held, length, dtype)


def _stepped(decay: str, *, gradient: bool = False) -> dict[str, bool]:
    """A launch's decay attributes: a head's its tokens' natural-log steps (`step_exponents`), its backward's
    decay gradient each step's own (`step_decay`, which `gradient` launches state beside it); a key
    dimension's each chunk's cumulative exponents."""
    if decay != "per_head":
        return {}
    return {"step_exponents": True, **({"step_decay": True} if gradient else {})}


def _whole(whole: bool) -> dict[str, bool]:
    """A launch's `whole` attribute: its states', scores' and their adjoints' tapes and products in fp32."""
    return {"whole": True} if whole else {}


def recurrence_chunk_wu(k, v, beta, g=None, reads=None, chunks=None, *, decay: str = "per_head",
                        key_tape: bool = False, accurate: bool | None = None, uses_pdl: bool = False):
    """Emit `rime.recurrence_chunk_wu`: `(W, U, inverse)` of keys `[B, T, Hk, Dk]`, values `[B, T, Hv, Dv]`,
    write gates and the decays (`decay`, `_stepped`), a correction's reads of its own and a packed row's chunk
    table where given; with `key_tape` (a decay per key dimension) the keys as the state reads them after
    them (`_key_tape`)."""
    ops = [x for x in (k, v, beta, g, reads, chunks) if x is not None]
    return _emit("rime.recurrence_chunk_wu", _wu_decomp, *ops, decay=decay, has_reads=reads is not None,
                 has_chunks=chunks is not None, **({"key_tape": True} if key_tape else {}),
                 **_stepped(decay), accurate=accurate, uses_pdl=uses_pdl)


def _slots(forks, given: int, held: int, entries: int, turns) -> dict[str, int]:
    """The walk's table of given and held memories, with the entry writes
    and paired key rotations a forked call uses. An unforked call has no table."""
    if forks is None:
        return {}
    return {'slots_given': given, 'slots_held': held, **({'slots_entries': entries} if entries else {}),
            **({'slots_turns': turns.shape[-2]} if turns is not None else {})}


def _turned(memory, frame, *, transpose: bool = False):
    """A slot load in the entering document's basis, or its transpose for the slot's adjoint.
    The entry write already belongs to this basis and bypasses both rotations.
    """
    if frame is None:
        return memory
    from dew.nn.kernels.decays import rotated

    cos, sin = frame[..., None, :, 0], frame[..., None, :, 1]
    return rotated(memory, cos, -sin if transpose else sin, axis=-2)


def _forks(forks, batch: int, chunks: int):
    """Each chunk's forks entry (`int32 [B, NC, 2 or 3]`, a forked call's): the slot it enters, the held slot
    it leaves and the document whose entry write it adds (-1 for none, and every chunk without entries), as
    the walks hold them to the table; for an unforked call none entered or left."""
    if forks is None:
        none = jnp.full((batch, chunks), -1, jnp.int32)
        return none, jnp.zeros((batch, chunks), jnp.int32), none
    entered = forks[..., 2] if forks.shape[-1] > 2 else jnp.full(forks.shape[:2], -1, jnp.int32)
    return forks[..., 0], forks[..., 1], entered


def _entry(entries, document):
    """Each row's document's entry write `[B, Hv, Dk, Dv]` at `document` `[B]` of `entries` `[B, D, Hv, Dk,
    Dv]` (-1, none)."""
    taken = jnp.take_along_axis(entries, jnp.maximum(document, 0)[:, None, None, None, None], axis=1)[:, 0]
    return jnp.where((document >= 0)[:, None, None, None], taken, 0.0)


def _slot(memories, slot):
    """Each row's memory `[B, Hv, Dk, Dv]` at its one-based `slot` `[B]` of `memories` `[B, S, Hv, Dk, Dv]`
    (zero, a zero memory)."""
    taken = jnp.take_along_axis(memories, jnp.maximum(slot - 1, 0)[:, None, None, None, None], axis=1)[:, 0]
    return jnp.where((slot > 0)[:, None, None, None], taken, 0.0)


def enter_slot(state, stored, given, entries, some, load, document, frame):
    """Load a fork's selected memory at a document boundary in its frame, then add its entry."""
    memory = _turned(_slot(jnp.concatenate([given, stored], axis=1), load), frame)
    if entries is not None:
        memory = memory + _entry(widened(entries), document)
    return jnp.where((some & (load >= 0))[:, None, None, None], memory, state)


def leave_slot(stored, after, some, store):
    """Publish the final memory of each nonempty document that leaves a slot."""
    rows = jnp.arange(stored.shape[0])
    destination = jnp.where(some & (store > 0), store - 1, stored.shape[1])
    # Each row addresses at most one slot. Its transpose can read that slot directly
    # without saving a table-shaped overwrite mask for each chunk.
    return stored.at[rows, destination].set(after, mode="drop", unique_indices=True)


def _h_decomp(*operands, decay: str, delta_rule: bool = True, has_write_gate: bool = False,
              has_state_in: bool = False, has_state_out: bool = False, has_chunks: bool = False,
              slots_given: int = 0, slots_held: int = 0, slots_entries: int = 0, slots_turns: int = 0,
              whole: bool = False, step_exponents: bool = False, key_tape: bool = False,
              **attrs) -> tuple[jax.Array, ...]:
    """The state launch's meaning: each chunk's entering state `H_c` in the tokens' dtype, as the readout and
    the backward's products read it (zero where it starts a document; a forked call's document its slot's),
    `V_new = U - W H_c` in the tokens' dtype (the linear rule's, without
    `delta_rule`, `U` as it comes, no `V_new` returned), `H_{c+1} = 2^g_last H_c + (K 2^(g_last - g))^T
    V_new` of its last document (`_ends`: `H_c`'s term none where a document starts past its first row, the
    keys before its last document none), a chunk of no tokens leaving the state as it is, its entering state
    zero. With `has_state_out` the walk returns the last state and each forked document's held memory.
    Each document adds its entry write (`slots_entries`, after the optional turns) to its initial memory.
    The linear rule's write gate (`has_write_gate`, after `U`) scales its decayed keys,
    `K 2^(g_last - g) beta`. Each `H_c` fp32 where `whole`; a head's exponents its steps' sums where
    `step_exponents` (`_exponents`). With `key_tape` its keys are the WY launch's tape (`_key_tape`), decayed
    already, of which it reads each chunk's last exponent alone."""
    del attrs
    k, *rest = operands
    w, u = (rest[0], rest[1]) if delta_rule else (None, rest[0])
    first = 3 if delta_rule else 2
    (gate, g, h0, table, forks, turns, entries), _ = _take_optional(
        operands, first, has_write_gate, decay != "none", has_state_in, has_chunks, slots_given > 0,
        slots_turns > 0, slots_entries > 0)
    batch, length, heads, dv = u.shape
    per_key = decay == "per_key_dim"
    table = dense_table(batch, length) if table is None else table
    at, held, last = _laid(table, length)
    _, leaving, spanning = _ends(_documents(table))
    kc, uc = (_chunked(x, at, held) for x in (_grouped(k, heads), u))
    wc = jnp.zeros_like(kc[..., :1]) if w is None else _chunked(w, at, held)
    exponents = _exponents(g, at, held, last, uc.shape[:4], per_key=per_key, steps=step_exponents)
    bc = _chunked(gate, at) if gate is not None else jnp.ones(uc.shape[:4], jnp.float32)
    fall = exponents.fall
    kept = (kc if key_tape else _leaving(kc, exponents.to_end, leaving)) * bc[..., None]
    shape = (batch, heads, k.shape[-1], dv)
    tape = jnp.float32 if whole else u.dtype
    held_as = _carried(kc, uc, wc, exponents.own, bc, h0, entries)
    first_held = None if h0 is None else h0.astype(held_as)
    given = None if forks is None else first_held
    h = jnp.zeros(shape, held_as) if first_held is None or forks is not None else first_held
    stored = jnp.zeros((batch, slots_held, *shape[1:]), held_as)

    def step(carry, chunk):
        state, stored = carry
        kept_, wc_, uc_, fall_, spanning_, starts, tokens, load, store, document, frame = chunk
        some = tokens > 0
        if given is None:
            state = jnp.where(starts[:, None, None, None], 0.0, state)
        else:
            state = enter_slot(state, stored, given, entries, some, load, document, frame)
        corrected = uc_
        if w is not None:
            read = jnp.einsum("bihd,bhdv->bihv", wc_, _product_operand(state, u.dtype))
            corrected = _product_operand(uc_ - read, u.dtype)
        carried = _decayed(state, fall_, per_key) * spanning_[:, None, None, None]
        after = carried + jnp.einsum("bihd,bihv->bhdv", kept_, corrected)
        stored = leave_slot(stored, after, some, store)
        some = some[:, None, None, None]
        entering = jnp.where(some, state, 0.0).astype(tape)
        return (jnp.where(some, after, state), stored), (entering, corrected)

    tokens = table[..., 1]
    starts = _reset(table) & (tokens > 0)
    loads, stores, adds = _forks(forks, batch, table.shape[1])
    xs = jax.tree.map(lambda x: jnp.moveaxis(x, 1, 0),
                      (kept, wc, uc, fall, spanning, starts, tokens, loads, stores, adds, turns))
    # The carries vary over every manual axis the chunks and memories they read do (a checked map's rows).
    read = (*xs, *(() if given is None else (given,)), *(() if entries is None else (entries,)))
    (final, stored), (entering, rows) = lax.scan(step, tuple(varying_like(c, *read) for c in (h, stored)), xs)
    states = jnp.moveaxis(entering, 0, 2)
    corrected = (_tokened(jnp.moveaxis(rows, 0, 1), at, held, length, u.dtype),) if delta_rule else ()
    return (states, *corrected, *((final,) if has_state_out else ()), *((stored,) if slots_held else ()))



def recurrence_chunk_h(k, w, u, g=None, h0=None, chunks=None, forks=None, entries=None, *, beta=None,
                       turns=None, held: int = 0, decay: str = "per_head", has_state_out: bool = False,
                       independent: bool = False, whole: bool = False, key_tape: bool = False,
                       accurate: bool | None = None, uses_pdl: bool = False):
    """Emit `rime.recurrence_chunk_h`: `(H_c [B, Hv, NC, Dk, Dv], V_new[, H_final][, held])` of keys, the WY
    launch's `W` and `U`, the cumulative decays and the entering state where given, a packed row's table where
    given; a forked call's `forks` table and `h0` its given memories `[B, S', Hv, Dk, Dv]`, `held` the slots
    its documents leave their finals in, `entries` `F32 [B, D, Hv, Dk, Dv]` where given each document's entry
    write, added after rotating the loaded memory by `turns` (`F32 [B, NC, Hv, A, 2]`, each adjacent key
    pair's cosine and sine) where given. Without `W` the linear rule's
    (`delta_rule` false): `U` its values as the states take them, no `V_new`, its write gate `beta` `F32 [B,
    T, Hv]` where given scaling its decayed keys (`has_write_gate`). Independent documents load
    only given memories and store in the slot indexed by their last chunk. Each can run in parallel.
    Each chunk's entering state is in the tokens' dtype, the tape fla's chunked rule keeps (its result type
    selects that storage in the lowering), fp32 where `whole`; the live and returned memories stay in the
    accumulation dtype. With `key_tape`, `k` is the WY launch's key tape `[B, T, Hv, Dk]` (`_key_tape`)."""
    ops = [x for x in (k, w, u, beta, g, h0, chunks, forks, turns, entries) if x is not None]
    gated = {} if beta is None else {'has_write_gate': True}
    linear = {} if w is not None else {'delta_rule': False, **gated}
    return _emit("rime.recurrence_chunk_h", _h_decomp, *ops, decay=decay, **linear,
                 has_state_in=h0 is not None, has_state_out=has_state_out, has_chunks=chunks is not None,
                 independent=independent, **({"key_tape": True} if key_tape else {}),
                 **_slots(forks, 0 if h0 is None else h0.shape[1], held,
                          0 if entries is None else entries.shape[1], turns),
                 **_whole(whole), **_stepped(decay), accurate=accurate, uses_pdl=uses_pdl)


def _o_decomp(*operands, decay: str, has_own: bool = False, has_chunks: bool = False, readout: str = "after",
              ranks: int = 1, wide: bool = False, score_tape: bool = False, query_tape: bool = False,
              whole: bool = False, step_exponents: bool = False, has_write_gate: bool = False, **attrs):
    """The output launch's meaning: `O = (Q 2^gq) H_c + (Q K^T 2^(gq_i - g_j), read) V_new` in the tokens'
    dtype, or fp32 where its caller reads it `wide`, the queries scaled as the layer reads them, each reading
    the state its `readout` names (`_read`, `_queried`) of its document's writes alone, and the entering state
    only in its chunk's first document (`_ends`); with `has_own` (a readout before the update), each token's
    own write weighed in the diagonal that readout leaves empty, `(q_i^T diag(own) k_i) v_i`, undecayed, the
    score in the tokens' dtype as every other; the states and scores fp32 where `whole`, a head's exponents
    its steps' sums where `step_exponents` (`_exponents`). The linear rule's write gate (`has_write_gate`,
    after the states) scales each written token's column of the scores in fp32 before their one rounding,
    `V_new` the values as they come, as it scales the states' launch's keys (`_h_decomp`)."""
    del attrs
    q, k, corrected, states = operands[:4]
    (gate, g, own, table), _ = _take_optional(operands, 4, has_write_gate, decay != "none", has_own,
                                              has_chunks)
    batch, length, heads, _ = corrected.shape
    per_key = decay == "per_key_dim"
    table = dense_table(batch, length) if table is None else table
    at, held, last = _laid(table, length)
    documents = _documents(table)
    first, _, _ = _ends(documents)
    qc, kc, vc = (_chunked(x, at, held) for x in (_grouped(q, heads), _grouped(k, heads), corrected))
    exponents = _exponents(g, at, held, last, vc.shape[:4], per_key=per_key, steps=step_exponents,
                           readout=readout)
    tape = jnp.float32 if whole else q.dtype
    seen = _scaled(qc, exponents.queried) * first[..., None, None]
    entering = jnp.einsum("bnihd,bhndv->bnihv", seen, _product_operand(states, tape))
    scores = _scores(qc, kc, exponents, documents, per_key, readout, ranks)
    if gate is not None:
        scores = scores * jnp.moveaxis(_chunked(gate, at), 2, -1)[..., None, :]
    scores = _product_operand(scores, tape)
    within = jnp.einsum("bnhij,bnjhv->bnihv", scores, vc)
    if own is not None:
        diagonal = _product_operand(jnp.einsum("bnihd,hd,bnihd->bnih", qc, widened(own), kc), tape)
        within = within + diagonal[..., None] * vc
    out = _tokened(entering + within, at, held, length, jnp.float32 if wide else corrected.dtype)
    tapes = ((_tokened(jnp.swapaxes(scores, 2, 3), at, held, length, tape),) if score_tape else ()) + (
        (_tokened(seen, at, held, length, q.dtype),) if query_tape else ())
    return (out, *tapes) if tapes else out


def _readout(readout: str, ranks: int) -> dict:
    """A launch's readout attributes (`readout`, `ranks`), none after the update, the launches' own."""
    return {} if readout == "after" else {"readout": readout, "ranks": ranks}


def recurrence_chunk_o(q, k, corrected, states, g=None, chunks=None, *, beta=None, own=None,
                       decay: str = "per_head", readout: str = "after", ranks: int = 1, wide: bool = False,
                       score_tape: bool = False, query_tape: bool = False, whole: bool = False,
                       accurate: bool | None = None, uses_pdl: bool = False):
    """Emit `rime.recurrence_chunk_o`: each token's output of the scaled queries, keys, `V_new` and each
    chunk's entering state, the cumulative decays, a packed row's table where given, each query reading the
    state its `readout` names (`READOUTS`, apart from each group of `ranks` tokens' writes); `own` `F32 [Hv,
    Dk]` where given each token's own write's weight (RWKV6's bonus, `has_own`), read before the update; in
    the tokens' dtype, or fp32 where its caller reads it `wide` (an epilogue's sum, a sequence split's earlier
    shards' states), rounded once there. With `score_tape`, also return the masked scores before
    the own-write term, one token row at a time, for the state adjoint; with `query_tape` (a decay per key
    dimension), after them each query as it reads the entering state, `Q 2^gq` of its chunk's first document
    `[B, T, Hv, Dk]` in its dtype, which the state adjoint reads in the queries' place (`_dq_dh_decomp`); the
    states and scores fp32 where `whole`. The linear rule's write gate `beta` `F32 [B, T, Hv]` where given
    (`has_write_gate`), `corrected` its values as they come (`_o_decomp`)."""
    ops = [x for x in (q, k, corrected, states, beta, g, own, chunks) if x is not None]
    weighed = {} if own is None else {"has_own": True}
    gated = {} if beta is None else {"delta_rule": False, "has_write_gate": True}
    return _emit("rime.recurrence_chunk_o", _o_decomp, *ops, decay=decay, **weighed, **gated,
                 has_chunks=chunks is not None, **_readout(readout, ranks),
                 **({"wide": True} if wide else {}), **({"score_tape": True} if score_tape else {}),
                 **({"query_tape": True} if query_tape else {}), **_whole(whole), **_stepped(decay),
                 accurate=accurate, uses_pdl=uses_pdl)


def _wu_bwd_decomp(*operands, decay: str, has_reads: bool = False, has_chunks: bool = False,
                   step_exponents: bool = False, **attrs):
    """The WY launch's transpose: the gradients of the keys (a value head's), values, write gates and, with a
    decay, its operand's (a head's each natural-log step's under `step_exponents`, its exponents the steps'
    sums, whose pullback sums each step's terms with no difference: `_exponents`, row 21335; a key
    dimension's the cumulative exponents'), and with reads of the correction's own theirs (a value head's),
    from `W`'s and `U`'s, the WY launch's meaning's pullback."""
    del attrs
    k, v, beta = operands[:3]
    (g, reads), at = _take_optional(operands, 3, decay != "none", has_reads)
    _inverse, dw, du = operands[at:at + 3]
    (table,), _ = _take_optional(operands, at + 3, has_chunks)
    table = dense_table(v.shape[0], v.shape[1]) if table is None else table
    heads = v.shape[2]
    wide = {"k": _grouped(k, heads).astype(jnp.float32), "v": v.astype(jnp.float32),
            "beta": beta.astype(jnp.float32)}
    if g is not None:
        wide["g"] = g.astype(jnp.float32)
    if reads is not None:
        wide["reads"] = _grouped(reads, heads).astype(jnp.float32)

    def meaning(wide):
        return _wu_meaning(wide["k"], wide["v"], wide["beta"], wide.get("g"), wide.get("reads"), table,
                           decay=decay, step_exponents=step_exponents)

    (w, u, a), pulled = jax.vjp(meaning, wide)
    (grads,) = pulled((dw.astype(w.dtype), du.astype(u.dtype), jnp.zeros_like(a)))
    formed = [grads["k"].astype(k.dtype), grads["v"].astype(v.dtype),
              grads["beta"].astype(widened(beta).dtype)]
    if g is not None:
        formed.append(grads["g"].astype(widened(g).dtype))
    if reads is not None:
        formed.append(grads["reads"].astype(reads.dtype))
    return tuple(formed)


def recurrence_chunk_wu_bwd(k, v, beta, inverse, dw, du, g=None, reads=None, chunks=None, *,
                            decay: str = "per_head", accurate: bool | None = None, uses_pdl: bool = False):
    """Emit `rime.recurrence_chunk_wu_bwd`: `(dK [B, T, Hv, Dk], dV, dbeta[, dG][, dR [B, T, Hv, Dk]])` of the
    WY launch's operands and inverse, `W`'s and `U`'s gradients, a correction's reads of its own and a packed
    row's table where given; with reads, `dK` the keys' through the Gram's columns alone; `dG` its decay
    operand's (`_stepped`, `_wu_bwd_decomp`)."""
    ops = [x for x in (k, v, beta, g, reads, inverse, dw, du, chunks) if x is not None]
    return _emit("rime.recurrence_chunk_wu_bwd", _wu_bwd_decomp, *ops, decay=decay,
                 has_reads=reads is not None, has_chunks=chunks is not None,
                 **_stepped(decay, gradient=True), accurate=accurate, uses_pdl=uses_pdl)


def _dq_dh_decomp(*operands, decay: str, delta_rule: bool, has_state_out: bool = False,
                  has_chunks: bool = False, slots_given: int = 0, slots_held: int = 0, slots_entries: int = 0,
                  slots_turns: int = 0, score_tape: bool = False, key_tape: bool = False,
                  query_tape: bool = False, readout: str = "after", ranks: int = 1, q_scale: float = 1.0,
                  wide: bool = False, whole: bool = False, step_exponents: bool = False, **attrs):
    """The carry back's meaning, from the last chunk: each chunk's adjoint of the state it leaves `dH_{c+1}`
    in the tokens' dtype, the entering state's `dH_0`, and `dV_new = S^T dO + K_dec dH_{c+1}` (`S` the
    chunk's decayed scores of the state each query reads, `_scores`; `K_dec = K 2^(g_last - g)`) in the
    tokens' dtype, or fp32 where its caller reads it `wide` (a linear rule's values' gradient, which a skip's
    adds to before it rounds); `dH_c = 2^g_last dH_{c+1} + Q_dec^T dO` (`Q_dec = Q 2^gq`, `_queried`), less
    `W^T dV_new` (its product's operand in the tokens' dtype) under the delta rule, zero
    leaving a chunk that starts a document, a chunk of no tokens passing it on, its own zero; each the
    forward's of its chunk's documents (`_ends`: the scores one document's, `K_dec`'s rows its last
    document's, `Q_dec`'s its first's, `dH_{c+1}`'s term none where a document starts past its first row). A
    forked call's document adds the gradient of the state it entered to its slot's, and leaves the state
    before it none; a storing one's last chunk takes its held slot's up: the given memories' gradients in the
    entering state's place, the held ones' after, and where its documents add entry writes (`slots_entries`)
    each one's gradient, the state's it entered, after them (zero for a document entering no chunk). Its
    scores, adjoint tape and products' operands fp32 where `whole`; a head's exponents its steps' sums where
    `step_exponents` (`_exponents`). With `key_tape` and `query_tape` (beside `score_tape`, a decay per key
    dimension's), `k` and `q` are the WY and output launches' tapes (`_key_tape`, `_o_decomp`'s), decayed and
    masked already, of which it reads each chunk's last exponent alone."""
    del attrs
    q, k, dout = operands[:3]
    (w, g, dh_final, saved, table, forks, turns), _ = _take_optional(
        operands, 3, delta_rule, decay != "none", has_state_out, score_tape, has_chunks,
        slots_given > 0, slots_turns > 0)
    batch, length, heads, dv = dout.shape
    per_key, dk = decay == "per_key_dim", q.shape[-1]
    table = dense_table(batch, length) if table is None else table
    at, held, last = _laid(table, length)
    documents = _documents(table)
    entering, leaving, spanning = _ends(documents)
    qc, kc, doc = (_chunked(x, at, held) for x in (_grouped(q, heads), _grouped(k, heads), dout))
    wc = _chunked(w, at, held) if w is not None else jnp.zeros_like(kc)
    exponents = _exponents(g, at, held, last, doc.shape[:4], per_key=per_key, steps=step_exponents,
                           readout=readout)
    tape = jnp.float32 if whole else q.dtype
    if saved is None:
        scores = _product_operand(_scores(qc, kc, exponents, documents, per_key, readout, ranks) * q_scale,
                                  tape)
    else:
        scores = jnp.swapaxes(_chunked(saved, at, held), 2, 3)
    fall = exponents.fall
    kept = kc if key_tape else _leaving(kc, exponents.to_end, leaving)
    # A query tape holds its queries as the output launch read them, scaled already (Rime scales none).
    seen = qc if query_tape else _scaled(qc, exponents.queried) * entering[..., None, None] * q_scale
    held_as = _carried(qc, kc, doc, wc, exponents.own, dh_final)
    carry0 = jnp.zeros((batch, heads, dk, dv), held_as) if dh_final is None else dh_final.astype(held_as)
    slots = slots_given + slots_held
    dslots = jnp.zeros((batch, slots, heads, dk, dv), held_as)
    dentries = jnp.zeros((batch, slots_entries, heads, dk, dv), held_as)
    rows = jnp.arange(batch)

    def back(carry, chunk):
        dh, dslots, dentries = carry
        s, kept_, seen_, do_, w_, fall_, spanning_, starts, tokens, load, store, document, frame = chunk
        some = tokens > 0
        if forks is not None:
            dh = dh + _slot(dslots, jnp.where(some & (store > 0), slots_given + store, 0))
        reads = jnp.einsum("bhij,bihv->bjhv", s, do_)
        writes = jnp.einsum("bjhd,bhdv->bjhv", kept_, _product_operand(dh, tape))
        dcorrected = _product_operand(reads + writes, dout.dtype)
        carried = _decayed(dh, fall_, per_key) * spanning_[:, None, None, None]
        before = carried + jnp.einsum("bihd,bihv->bhdv", seen_, do_)
        if delta_rule:
            before = before - jnp.einsum("bjhd,bjhv->bhdv", w_, dcorrected)
        if forks is None:
            before = jnp.where(starts[:, None, None, None], 0.0, before)
        else:
            entered = some & (load >= 0)
            slot = jnp.where(entered & (load > 0), load - 1, slots)
            dslots = dslots.at[rows, slot].add(_turned(before, frame, transpose=True), mode="drop",
                                                unique_indices=True)
            added = jnp.where(entered & (document >= 0), document, slots_entries)
            dentries = dentries.at[rows, added].set(before, mode="drop", unique_indices=True)
            before = jnp.where(entered[:, None, None, None], 0.0, before)
        some = some[:, None, None, None]
        return (jnp.where(some, before, dh), dslots, dentries), (jnp.where(some, dh, 0.0).astype(tape),
                                                                 reads + writes if wide else dcorrected)

    starts, tokens = _reset(table), table[..., 1]
    loads, stores, adds = _forks(forks, batch, table.shape[1])
    chunks = (scores, kept, seen, doc, wc, fall, spanning, starts, tokens, loads, stores, adds, turns)
    xs = jax.tree.map(lambda x: jnp.moveaxis(x, 1, 0), chunks)
    # The carries vary over every manual axis the chunks they read do (a checked map's rows).
    carry = tuple(varying_like(c, *xs) for c in (carry0, dslots, dentries))
    (dh0, dslots, dentries), (exits, dcorrected) = lax.scan(back, carry, xs, reverse=True)
    dcorrected = _tokened(jnp.moveaxis(dcorrected, 0, 1), at, held, length,
                          jnp.float32 if wide else dout.dtype)
    if forks is None:
        return jnp.moveaxis(exits, 0, 2), dh0, dcorrected
    dgiven, dheld = dslots[:, :slots_given], dslots[:, slots_given:]
    return (jnp.moveaxis(exits, 0, 2), dgiven, dcorrected, *((dheld,) if slots_held else ()),
            *((dentries,) if slots_entries else ()))


def recurrence_chunk_bwd_dq_dh(q, k, dout, w=None, g=None, dh_final=None, chunks=None, forks=None, *,
                               turns=None, given: int = 0, held: int = 0, entries: int = 0,
                               decay: str = "per_head",
                               delta_rule: bool = True, readout: str = "after", ranks: int = 1,
                               q_scale: float = 1.0, taped: tuple = (), whole: bool = False,
                               accurate: bool | None = None, uses_pdl: bool = False, wide: bool = False):
    """Emit `rime.recurrence_chunk_bwd_dq_dh`: `(dH_{c+1} [B, Hv, NC, Dk, Dv], dH_0, dV_new)`, `dH_{c+1}` the
    tape the WY-key backward reads in the tokens' dtype (fla's `chunk_bwd_dhu`'s), of the scaled
    queries, keys, the output's gradient, `W` under the delta rule, the cumulative decays, the final state's
    gradient where given and a packed row's table where given; a forked call's `forks` table over `given`
    memories and `held`, `dH_0` the given memories' gradients `[B, S', Hv, Dk, Dv]`, the held ones' after, and
    its `entries` documents' entry writes' after them; each query reading the state its `readout` names
    (`recurrence_chunk_o`'s); `dV_new` fp32 where its caller reads it `wide`; its tape fp32 where `whole`.
    `taped` holds the output launch's masked scores where given (`score_tape`) and, a decay per key
    dimension's, after them its query and the WY launch's key tapes, read in `q`'s and `k`'s place
    (`_dq_dh_decomp`): `(scores,)` or `(scores, queries, keys)`, so no tape is read without the scores beside
    it, as Rime reads none."""
    scores, *read = taped or (None,)
    q, k = read or (q, k)
    ops = [x for x in (q, k, dout, w, g, dh_final, scores, chunks, forks, turns) if x is not None]
    return _emit("rime.recurrence_chunk_bwd_dq_dh", _dq_dh_decomp, *ops, decay=decay, delta_rule=delta_rule,
                 q_scale=float(q_scale), has_state_out=dh_final is not None, has_chunks=chunks is not None,
                 **({"score_tape": True} if scores is not None else {}),
                 **({"key_tape": True, "query_tape": True} if read else {}),
                 **_slots(forks, given, held, entries, turns), **_readout(readout, ranks),
                 **({"wide": True} if wide else {}), **_whole(whole), **_stepped(decay), accurate=accurate,
                 uses_pdl=uses_pdl)


def _exclusive_sums(x, axis: int):
    """`x`'s sums along `axis` of the entries before each, zero at the first: a prefix of no difference."""
    shifted = jnp.moveaxis(x, axis, -1)
    shifted = jnp.concatenate([jnp.zeros_like(shifted[..., :1]), shifted[..., :-1]], axis=-1)
    return jnp.moveaxis(jnp.cumsum(shifted, axis=-1), -1, axis)


def _step_decays(qc, kc, ds, decays, entered, leaving, through, last, readout: str):
    """Each chunk token's natural-log step's gradient `[B, NC, C, Hv]` of a head's decay (`_wy_key_decomp`'s
    `step_exponents`), mamba_ssm's (`_chunk_scan_bwd_ddAcs_stable`): a step `k` scales every product whose
    exponent spans it, `2^(gq_i - g_j)` for `j < k <= q(i)`, `q(i)` the token whose exponent query `i` reads
    (`_queried`: its own, before its update its token's before), so its gradient sums those products' terms
    alone: the chunk's scores' (`dS_ij Q_i.K_j 2^(gq_i - g_j)`, `ds` and `decays` of one document's read
    pairs), the entering state's reads by the queries past it (`Q_i.entered_i`), the writes before it to the
    leaving state (`K_j.leaving_j`) and the state passing the whole chunk (`through`, `<H_c, dH_{c+1}>
    2^g_last` where one document spans it); none past the chunk's `last` token."""
    rows = jnp.arange(CHUNK)
    queried = rows - (readout == "before")
    # Whether query `i`'s exponent spans step `k`: `k <= q(i)`, its lower end past `j` taken with the sums.
    reach = queried[:, None] >= rows[None, :]
    scores = widened(ds) * decays * jnp.einsum("bnihd,bnjhd->bnhij", qc, kc)
    spanned = jnp.sum(jnp.where(reach, _exclusive_sums(scores, -1), 0), axis=-2)
    reads = jnp.moveaxis(jnp.sum(qc * entered, axis=-1), 2, 3)
    entering = jnp.sum(jnp.where(reach, reads[..., :, None], 0), axis=-2)
    writes = _exclusive_sums(jnp.sum(kc * leaving, axis=-1), 2)
    steps = jnp.moveaxis(spanned + entering, 2, 3) + writes + through[:, :, None]
    return jnp.where((rows <= last[..., None])[..., None], steps, 0)


def _wy_key_decomp(*operands, decay: str, delta_rule: bool, has_chunks: bool = False, readout: str = "after",
                   ranks: int = 1, whole: bool = False, step_exponents: bool = False,
                   has_write_gate: bool = False, **attrs):
    """The per-chunk backward's meaning, a value head's gradients in the tokens' dtype: `dQ` through the
    entering state and the chunk's scores (`dS = dO V_new^T`, each query reading the state its `readout`
    names), `dK` through the exit state's adjoint and the scores, `dW = -dV_new H_c^T` under the delta rule,
    and the cumulative exponents' `dG = ln 2 (Q dQ - K dK)`, before the update a query's term its token's
    before's (whose exponent it reads), the chunk's last token adding its end's terms; each the forward's of
    its chunk's documents (`_ends`: the scores one document's, `dQ`'s entering term its first document's
    rows', `dK`'s exit term its last's, the entering state's end term none where a document starts past its
    first row). A head's decay its steps (`step_exponents`): its last output each token's own natural-log
    step's gradient (`_step_decays`, the `step_decay` its launch states beside it), every term a product
    whose exponent spans the step, summed with no difference, where the cumulative exponents' terms cancel
    inside their reverse sum to a step's (a score's own pair in `Q dQ` and in `K dK`, each pair spanning no
    step between its ends) to the rounding of a product a step's gradient is orders below under a decay near
    zero or a saturated gate (row 21335). The entering states and exit adjoints its products read in fp32
    where `whole`, else in the tokens' dtype. The linear rule's write gate (`has_write_gate`, after `dV_new`'s
    place) scales each written token's values in fp32 before any product reads them, `V_new` the values as
    they come (`_o_decomp`'s)."""
    del attrs
    q, k, corrected, dout, states, exits = operands[:6]
    (dcorrected, gate, g, table), _ = _take_optional(operands, 6, delta_rule, has_write_gate, decay != "none",
                                                     has_chunks)
    batch, length, heads, _ = corrected.shape
    per_key = decay == "per_key_dim"
    table = dense_table(batch, length) if table is None else table
    at, held, last = _laid(table, length)
    documents = _documents(table)
    first, leaving, spanning = _ends(documents)
    qc, kc, vc, doc = (_chunked(x, at, held)
                       for x in (_grouped(q, heads), _grouped(k, heads), corrected, dout))
    if gate is not None:
        vc = vc * _chunked(gate, at)[..., None]
    exponents = _exponents(g, at, held, last, vc.shape[:4], per_key=per_key, steps=step_exponents,
                           readout=readout)
    entering, dh = (_product_operand(states, jnp.float32 if whole else q.dtype),
                    _product_operand(exits, jnp.float32 if whole else k.dtype))
    fall = exponents.fall
    decays = _decays(exponents, documents, per_key=per_key, readout=readout, ranks=ranks)
    ds = jnp.einsum("bnihv,bnjhv->bnhij", doc, vc)
    if per_key:
        intra_q = jnp.einsum("bnhij,bnjhd,bnhijd->bnihd", ds, kc, decays)
        intra_k = jnp.einsum("bnhij,bnihd,bnhijd->bnjhd", ds, qc, decays)
    else:
        intra_q = jnp.einsum("bnhij,bnjhd->bnihd", ds * decays, kc)
        intra_k = jnp.einsum("bnhij,bnihd->bnjhd", ds * decays, qc)
    entered = _scaled(jnp.einsum("bnihv,bhndv->bnihd", doc, entering), exponents.queried)
    dq = entered * first[..., None, None] + intra_q
    inter_k = _leaving(jnp.einsum("bnjhv,bhndv->bnjhd", vc, dh), exponents.to_end, leaving)
    dk = inter_k + intra_k
    grads = [_tokened(dq, at, held, length, q.dtype), _tokened(dk, at, held, length, k.dtype)]
    if dcorrected is not None:
        dw = -jnp.einsum("bnihv,bhndv->bnihd", _chunked(dcorrected, at, held), entering)
        grads.append(_tokened(dw, at, held, length, k.dtype))
    if g is not None and step_exponents:
        # The scalar state inner product reads the live tapes in full precision.
        held_states = jnp.einsum("bhndv,bhndv->bnh", widened(states), widened(exits)) * spanning[..., None]
        steps = _step_decays(qc, kc, ds, decays, entered * first[..., None, None], inter_k,
                             held_states * jnp.exp2(fall), last, readout)
        grads.append(_tokened(steps, at, held, length, widened(g).dtype))
    elif g is not None:
        # The scalar state inner product reads the live tapes in full precision.
        held_states = (jnp.einsum("bhndv,bhndv->bnhd", widened(states), widened(exits))
                       * spanning[..., None, None])
        end = jnp.sum(kc * inter_k, axis=2) + held_states * jnp.exp2(fall if per_key else fall[..., None])
        queried = qc * dq
        if readout == "before":
            # A query reads its token's before's exponent: its term that token's, none past a chunk's last.
            queried = jnp.concatenate([queried[:, :, 1:], jnp.zeros_like(queried[:, :, :1])], axis=2)
        terms = queried - kc * dk
        at_last = (jnp.arange(CHUNK) == last[..., None])[..., None, None]
        terms = terms + jnp.where(at_last, end[:, :, None], 0)
        dg = jnp.log(2.0) * (terms if per_key else jnp.sum(terms, axis=-1))
        grads.append(_tokened(dg, at, held, length, widened(g).dtype))
    return tuple(grads)


def recurrence_chunk_bwd_wy_key(q, k, corrected, dout, states, exits, dcorrected=None, g=None, chunks=None,
                                *, beta=None, decay: str = "per_head", delta_rule: bool = True,
                                readout: str = "after", ranks: int = 1, whole: bool = False,
                                accurate: bool | None = None, uses_pdl: bool = False):
    """Emit `rime.recurrence_chunk_bwd_wy_key`: `(dQ, dK[, dW][, dG])`, a value head's, of the scaled queries,
    keys, `V_new`, the output's gradient, each chunk's entering state (`H_c`) and exit adjoint (`dH_{c+1}`),
    `dV_new` under the delta rule, the decays (`_stepped`: `dG` a head's each token's step's gradient,
    `_step_decays`) and a packed row's table where given; each query reading the state its `readout` names
    (`recurrence_chunk_o`'s); its tapes read in fp32 where `whole`; the linear rule's write gate `beta` where
    given, `corrected` its values as they come (`recurrence_chunk_o`'s)."""
    ops = [x for x in (q, k, corrected, dout, states, exits, dcorrected, beta, g, chunks) if x is not None]
    gated = {} if beta is None else {"has_write_gate": True}
    return _emit("rime.recurrence_chunk_bwd_wy_key", _wy_key_decomp, *ops, decay=decay, delta_rule=delta_rule,
                 **gated, has_chunks=chunks is not None, **_readout(readout, ranks), **_whole(whole),
                 **_stepped(decay, gradient=True), accurate=accurate, uses_pdl=uses_pdl)
