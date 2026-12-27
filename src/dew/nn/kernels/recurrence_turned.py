"""A turned call of the chunked op (`recurrence.Hooks.turns`, Mamba-3's rotating basis) on unturned launches.

The chunked op's launches (Rime's, the TPU's scan, the portable math's) take no turn. A turned call's queries
and keys are turned into each document's own frame (`frames`: its turns through each token, from the
document's first), so the launch's pairs and memories read their relative turn, `q_s . R(Phi_u - Phi_s) k_u`,
as the turned recurrence does, and its final memory is turned back by its document's last angle (`call`).
The turns' gradient is formed in the crossing form (`turn_gradient`): a token's turn moves each pair it lies
between, `u < t <= s`, and no other, so its cotangent sums those pairs' terms alone. Formed as a suffix sum of
each token's frame cotangent (the turned keys' and queries' gradients against their quarter turns,
mamba_ssm's `angle_dt` backward), its terms are each a turned key's or query's size and cancel to the
launch's rounding of those gradients (row 7419)."""
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra import scan
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.documents import within_documents
from dew.nn.kernels import generation
from dew.nn.kernels.chunked_launch import AlignedDocuments, Forked, entry_write, first_tokens
from dew.nn.kernels.recurrence_algebra import prefix_difference, suffix_sums, sums_before
from dew.nn.kernels.recurrence_forked import exit_cotangents
from dew.nn.precision import at_least_fp32, compensated_add
from dew.nn.scatter import gather_positions
from dew.nn.sharding import placed_like, rows_like

TWO_PI = (np.float32(2 * np.pi), np.float32(2 * np.pi - float(np.float32(2 * np.pi))))
"""2 pi as fp32's nearest and what it drops, a turn's whole in double float."""

CHUNK = 64
"""The crossing form's chunk: its own pairs taken in halves (`_halves`), the rest through its memories."""


def _wrapped(angle):
    """A double-float angle `(high, low)` within 5 pi of zero (a sum of two within pi or two pi) less its
    whole turns, within pi of zero: at most two, each turn's parts' product exact (`TWO_PI` times one or
    two), so no residual rests on a product's rounding, which XLA's contraction of a multiply into its
    neighbouring add moves under jit, which loses Dekker's product of a document's whole count of turns
    its residual and every frame its precision (row 7419)."""
    turns = jnp.round(angle[0] * np.float32(1 / (2 * np.pi)))
    return compensated_add(angle, (-turns * TWO_PI[0], -turns * TWO_PI[1]))


def _wide(x) -> jax.Array:
    """`x` in at least fp32, its own dtype where wider (a float64 truth's)."""
    x = jnp.asarray(x)
    return x.astype(at_least_fp32(x.dtype))


def frames(turn, starts=None, *, plain: bool = False) -> tuple[jax.Array, ...]:
    """Each token's frame `[B, T, ..., A]`, its document's turns through it (`turn` `[B, T, ..., A]`; `starts`
    `[B, T]` each document's first token, where given), as a tuple of its parts. Where `plain`
    (`plain_frames`), mamba_ssm's prefix of the turns as given (`_plain_frames`), one part. Else a double
    float `(high, low)`: each turn within pi of zero first (`scan.within_pi`), their compensated prefix
    (`scan.compensated` walked in chunks of `CHUNK`, its whole turns taken off at every sum, `_wrapped`)
    within pi of zero, which holds an angle to 2^-48 of pi, its whole turns' 2 pi each to 2^-48 of itself:
    past 2^20 tokens' turns, their drift below fp32's rounding of a turned key."""
    turn = jnp.asarray(turn)
    turn = turn.astype(at_least_fp32(turn.dtype))
    starts = jnp.zeros(turn.shape[:2], bool) if starts is None else jnp.asarray(starts, bool)
    if plain:
        return (_plain_frames(turn, starts),)
    restarts = jnp.reshape(starts, (*starts.shape, *(1,) * (turn.ndim - 2)))
    return scan.compensated(scan.within_pi(turn), axis=1, restarts=restarts, wrap=_wrapped, chunk=CHUNK)


def plain_frames(dtype) -> bool:
    """Whether a call of `dtype` queries and keys takes its frames plain (`frames`): a 16-bit call's under
    the run's fast forms, as mamba_ssm's Mamba-3 casts its queries and keys to bf16
    (mamba3_siso_combined.py:384-392), whose rounding, 2^-8, a plain fp32 prefix's (a chunk's turns within
    64 pi, 2^-17 of it) stays far below. An fp32 call's frames compensated, as the accurate forms' every
    call: the fp32 recurrence its oracle, mamba_ssm taking no fp32 form (test_recurrence_chunk's `TURNED`)."""
    return generation.numerics().forms != 'accurate' and jnp.dtype(dtype).itemsize == 2


def _plain_frames(turns, starts) -> jax.Array:
    """mamba_ssm's Mamba-3 angle prefix (its `angle_dt` kernel) of the `turns` `[B, T, ..., A]`: each
    chunk of `CHUNK` summed in plain fp32 (`within_documents`, restarting at each document's first token,
    `starts` `[B, T]`), the sum carried from the chunks before added to its tokens before its first restart,
    each sum and each carried one less their whole turns (`2 pi floor(x / 2 pi)`). The chunks' carries a
    segmented scan of their last sums (`jax.lax.associative_scan`, a chunk where a document began its own
    sum's restart), a handful of passes over the chunks' sums: carried a chunk a step, their walk was a loop
    of two launches a chunk, 0.15 ms of a 4096-token Mamba-3 forward's on an H100. The starts placed as the
    turns' rows are where an Explicit axis splits them (`rows_like`)."""
    batch, length = turns.shape[:2]
    chunks = -(-length // CHUNK)
    # 2 pi in the turns' own dtype: a float64 truth's turns wrapped by fp32's would drift 1.7e-7 a turn.
    whole = np.asarray(2 * np.pi, turns.dtype)

    def wrapped(x):
        return x - whole * jnp.floor(x / whole)

    def chunked(x):
        # `[B, CHUNK, chunks, ...]`: each chunk's tokens along the axis `within_documents` sums, the rows'
        # axis split from none.
        x = jnp.pad(x, [(0, 0), (0, chunks * CHUNK - length)] + [(0, 0)] * (x.ndim - 2))
        return jnp.swapaxes(x.reshape(batch, chunks, CHUNK, *x.shape[2:]), 1, 2)

    def carried(earlier, later):
        # The carry past two runs of chunks: the later's own where a document began in it, else both's.
        (sum_a, began_a), (sum_b, began_b) = earlier, later
        return jnp.where(began_b, sum_b, wrapped(sum_a + sum_b)), began_a | began_b

    begins = chunked(rows_like(starts, turns))
    # `[B, chunks, CHUNK, ...]` each token's sum within its chunk, and whether a document began at or
    # before it there.
    local = jnp.swapaxes(within_documents(chunked(turns), begins), 1, 2)
    begun = jnp.swapaxes(jnp.cumsum(begins, axis=1) > 0, 1, 2)
    begun = begun.reshape(*begun.shape, *(1,) * (turns.ndim - 2))
    # The sum each chunk leaves `[B, chunks, ...]`, then the one each enters: the chunk before's, none first.
    leaving, _ = jax.lax.associative_scan(carried, (local[:, :, -1], begun[:, :, -1]), axis=1)
    entering = jnp.concatenate([jnp.zeros_like(leaving[:, :1]), leaving[:, :-1]], axis=1)
    out = wrapped(local + jnp.where(begun, 0.0, entering[:, :, None]))
    return out.reshape(batch, chunks * CHUNK, *turns.shape[2:])[:, :length]


def call(launch: Callable, query, key, value, g, beta, state, skip, turn, starts, *, scale: float,
         group: int, documents=None, held: int = 0, entry=None,
         context=None) -> tuple[jax.Array, jax.Array]:
    """`launch(context, query, key, value, g, beta, state, skip, entry, turning)`'s `(output, final memory)`
    (an unturned launch's, `context` the arrays it reads beside them, an operand of the rule, closed over by
    none of its maps; its memories `[B, H, K, V]`) of a call whose state turns its first `A` key pairs each
    token by `turn` `[B, T, H, A]` (`recurrence.Hooks.turns`), `starts` `[B, T]` each document's first token
    or None, a readout apart from its token's `group` of writes where `group` is past one (`recurrence.Hooks`'
    'apart'): each document read in its own last token's frame, its queries and keys turned by their own turns
    less its last's (`frames`, `_in_last_frame`), in at least fp32 and rounded once to their dtype, and the
    memory it enters turned in by minus its own turns, so a document's arithmetic reads no other's turns and
    the final memory each leaves is in its own last frame, the recurrence's. A forked call (`documents`, its
    `(firsts, loads, stores)` or `(firsts, loads, stores, adds)` `[B, D]` and `held` stored slots,
    `chunked_launch.Forked`'s; `state` its table's given memories `[B, S', H, K, V]`; `entry` its documents'
    entry writes `(key [B, D, R, H, K], value [B, D, R, H, V], weight [B, D, H])` or None) has its walk turn
    each memory a document takes up as it loads it (`launch`'s `turning`, `chunked_launch.Forked.turning`)
    and its entry keys with it. Its gradient takes the launch's through the frames, its cotangents halved
    into the launch and its gradients doubled out (exact), so a gradient's components in a frame, up to its
    norm, stay finite where the true frame's are; its turns' in the crossing form (`turn_gradient`,
    `_laid_documents`), carrying each document's loaded and added slots across the table."""
    starts = _documents_starts(starts, documents, value.shape[1])
    rule = _turned(launch, scale, group, held)
    return rule(query, key, value, g, beta, state, skip, entry, turn, starts, documents, context)


def bound(query, key, value, state, entry, turn, starts, documents) -> tuple:
    """The operands `call` gives its launch, `(query, key, state, entry, turning)`: its queries, keys, memory
    entering and entry keys in its documents' frames and a forked call's load rotation (`_framed`)."""
    framed, turning, _ = _framed(query, key, state, entry, turn,
                                 _documents_starts(starts, documents, value.shape[1]), documents)
    return (*framed, turning)


def _documents_starts(starts, documents, length: int):
    """A call's documents' first tokens: a forked call's documents begin at their first slots (`documents`'
    `firsts`), whatever `starts` it gave (a call giving its firsts alone read as one
    document); another's `starts`."""
    return starts if documents is None else first_tokens(documents[0], length)


def _turned_primal(launch, scale, group, held, query, key, value, g, beta, state, skip, entry, turn, starts,
                   documents, context) -> tuple[jax.Array, jax.Array]:
    del scale, group, held
    framed, turning, _ = _framed(query, key, state, entry, turn, starts, documents)
    return launch(context, *framed[:2], value, g, beta, framed[2], skip, framed[3], turning)


def _in_last_frame(local, starts, documents):
    """Each token's frame in its document's last token's (`local`, `frames`' each document's own turns from
    its first token, less its last's) as rotations `(cos, sin)` `[B, T, H, A]`, and the rotation each
    document turns the memory it enters by, minus its own turns: a forked call's documents' `[B, D, H, A]`
    (`documents`' firsts), else the first document's `[B, 1, H, A]`. Read so, a recent write's key turns by
    nearly nothing and a final memory is its document's last frame's, the recurrence's own, not read in
    frames from a document's first token and turned back, which loses the final memory under a short-lived
    decay (test_recurrence_chunk's long documents), nor in a row's last token's, which reads later
    documents' turns (row 7419)."""
    length = local[0].shape[1]
    if starts is None:
        # One document a row: its last token the row's, each part's last row read as itself (no gather).
        last = owned = tuple(part[:, -1:] for part in local)
    else:
        place = jnp.arange(length)
        # A token ends its document where the next begins one, a row's last token its own: placed as the rows.
        begins = jnp.asarray(starts, bool)
        ends = rows_like(jnp.concatenate([begins[:, 1:], jnp.ones_like(begins[:, :1])], axis=1), local[0])
        lasts = jax.lax.cummin(jnp.where(ends, place[None], length), axis=1, reverse=True)
        last = tuple(gather_positions(part, lasts) for part in local)
        if documents is None:
            # The first document's last token, whose frame the memory entering is turned into.
            ending = lasts[:, :1]
        else:
            firsts = jnp.asarray(documents[0], jnp.int32)
            following = jnp.concatenate([firsts[:, 1:], jnp.full_like(firsts[:, :1], length)], axis=1)
            ending = jnp.clip(following - 1, 0, length - 1)
        owned = tuple(gather_positions(part, ending) for part in local)
    # A plain frame's difference plain, its rotation one angle's (`scan.rotation`); a double float's exact.
    relative = ((local[0] - last[0],) if len(local) == 1
                else compensated_add(local, tuple(-part for part in last)))
    return scan.rotation(*relative), scan.rotation(*(-part for part in owned))


def _memory_axis(rotation, memory):
    """A row's rotation `[B, 1, H, A]` laid against a memory's key axis: `[B, H, 1, A]` for a call's memory
    `[B, H, K, V]`, `[B, 1, H, 1, A]` for a table's `[B, S', H, K, V]`."""
    if memory.ndim == 4:
        return tuple(part[:, 0, :, None, :] for part in rotation)
    return tuple(part[:, :, :, None, :] for part in rotation)


def _framed(query, key, state, entry, turn, starts, documents):
    """A turned call's launch operands in its documents' frames (`_in_last_frame`): its queries and keys,
    its memory entering (a forked call's table as given) and its entry write's keys, as `(query, key, state,
    entry)`; the load rotation a forked call's walk turns each memory it takes up by (`Forked.turning`, None
    for another call); and the frames' `((cos, sin), owned)` its derivative reads."""
    local = frames(turn, starts, plain=plain_frames(jnp.result_type(query, key)))
    rotations = _in_last_frame(local, starts, documents)
    turning = None
    if documents is None:
        # The memory entering, its first document's, in that document's last frame.
        query, key, state = _in_frames(query, key, state, rotations)
    else:
        # Each document's memory turned in as its walk takes it up, its entry keys with it.
        query, key, _ = _in_frames(query, key, None, rotations)
        turning = owned = rotations[1]
        if entry is not None:
            entry = (_turned_in(entry[0], *(part[:, :, None] for part in owned)), *entry[1:])
    return (query, key, state, entry), turning, rotations


def _turned_in(x, cos, sin, *, axis: int = -1):
    """`x` with its pairs along `axis` turned by `(cos, sin)` in at least fp32 and rounded back to its dtype:
    an operand in its frame as a launch reads it, or a cotangent in it turned back (`sin` negated)."""
    return scan.rotated(_wide(x), cos, sin, axis=axis).astype(x.dtype)


def _in_frames(query, key, state, rotations):
    """`(query, key, state)` of a call as its launch reads them (`_turned_in`): its queries and keys in their
    documents' last frames and its memory entering (None for none) in its first document's, by
    `_in_last_frame`'s `rotations`; `_framed`'s, and the fast turns' gradient's again
    (`_frames_turn_gradient`), recomputed rather than kept."""
    (cos, sin), owned = rotations
    query, key = (_turned_in(x, cos, sin) for x in (query, key))
    return query, key, None if state is None else _turned_in(state, *_memory_axis(owned, state), axis=-2)


def _turned_forward(launch, scale, group, held, query, key, value, g, beta, state, skip, entry, turn, starts,
                    documents, context) -> tuple[tuple[jax.Array, jax.Array], tuple]:
    """`_turned_primal` with its launch's pullback: the derivative's forward alone traces the launch for one
    (a forward-only call launches as inference does)."""
    del scale, group, held
    (q, k, framed_state, framed_entry), turning, ((cos, sin), owned) = _framed(query, key, state, entry, turn,
                                                                              starts, documents)
    (out, final), pullback = jax.vjp(lambda *operands: launch(context, *operands, turning), q, k, value, g,
                                     beta, framed_state, skip, framed_entry)
    kind = jnp.zeros((), turn.dtype)
    return (out, final), (pullback, query, key, value, g, beta, state, entry, turn, starts, documents, cos,
                          sin, owned, kind)


def _turned_backward(launch, scale, group, held, residuals, cotangents):
    del launch
    (pullback, query, key, value, g, beta, state, entry, turn, starts, documents, cos, sin, owned,
     turn_kind) = residuals
    d_out, d_final = cotangents

    def doubled(x):
        return None if x is None else x * 2

    # Halved into the launch, doubled out after their frames: exact, and a gradient's components in a
    # document's frame (each up to its norm) stay finite where the true frame's do (the turned contract near
    # fp32's largest, test_contracts_recurrence).
    d_query, d_key, d_value, d_g, d_beta, d_state, d_skip, d_entry = pullback(
        tuple(d * 0.5 for d in (d_out, d_final)))
    unturned = [doubled(_turned_in(d, cos, -sin)) for d in (d_query, d_key)]
    d_state_framed = d_state
    if d_state is not None and documents is None:
        cos_in, sin_in = _memory_axis(owned, d_state)
        d_state = _turned_in(d_state, cos_in, -sin_in, axis=-2)
    if d_entry is not None:
        keys = _turned_in(d_entry[0], owned[0][:, :, None], -owned[1][:, :, None])
        d_entry = tuple(doubled(part) for part in (keys, *d_entry[1:]))
    if documents is None and plain_frames(jnp.result_type(query, key)):
        *framed, entering = _in_frames(query, key, state, ((cos, sin), owned))
        d_turn = 2 * _frames_turn_gradient(framed, (d_query, d_key), entering, d_state_framed, starts,
                                           pairs=cos.shape[-1])
    else:
        d_turn = turn_gradient(query, key, value, d_out, g, beta, state, d_final, turn, starts,
                               scale=scale, group=group, pairs=cos.shape[-1], documents=documents, held=held,
                               entry=entry)
    return (*unturned, *(doubled(d) for d in (d_value, d_g, d_beta, d_state, d_skip)), d_entry,
            d_turn.astype(turn_kind.dtype), None, None)


def _none_along(mark):
    """A cotangent of none along `mark`: float0 zeros of an integer or boolean mark, a float one's zeros."""
    if jnp.issubdtype(jnp.result_type(mark), jnp.inexact):
        return jnp.zeros_like(mark)
    return np.zeros(np.shape(mark), jax.dtypes.float0)


def _turned(launch, scale: float, group: int, held: int) -> Callable:
    """`call`'s rule over `launch`, bound as a launch of `_turned_primal` (`derivatives.bind`): its reverse
    mode the crossing form's (`_turned_forward`, `_turned_backward`), the launches opaque within, and its
    tangent `_turned_primal`'s, the frames' and the launch's own (the portable walk's token replay), so
    forward mode and every higher order run where the launch's derivative does, where a custom VJP alone
    refused a jvp of the portable math (row 8573). A call no derivative reaches runs `_turned_primal`,
    launching as inference does, building no pullback and saving nothing; every order past the first
    differentiates the crossing form as written (`Realization.traced`), its launches by their own rules."""

    def forward(*operands):
        return _turned_forward(launch, scale, group, held, *operands)

    def pulled(saved, operands, cotangent, live):
        # The live leaves' cotangents, of the crossing form's and the marks' (starts, documents' and the
        # launch's context's, none: never live), read leaf by leaf beside the operands'.
        *cotangents, _, _ = _turned_backward(launch, scale, group, held, saved, cotangent)
        every = jax.tree.leaves((*cotangents, *jax.tree.map(_none_along, operands[-3:])))
        return tuple(every[index] for index in live)

    def portable(*operands):
        return _turned_primal(launch, scale, group, held, *operands)

    return bind(Statement("test_a_turned_call_holds_every_order", meaning=portable),
                Realization(portable, launch=True, forward=forward, pulled=pulled, primal=portable,
                            traced=True))


def _crossed(x, y):
    """Each pair's `(J x) . y` `[..., A]` of `x` and `y` `[..., 2 A]` (`J` a quarter turn, `i` on a pair
    `x_2a + i x_2a+1`): a pair's score's derivative in its reader's frame, `x` the reader's side."""
    x, y = (jnp.reshape(t, (*t.shape[:-1], -1, 2)) for t in (x, y))
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def _split(x, trailing: int, *, blocks: int, half: int):
    """`x` `[..., C, *trailing]` as `[..., blocks, 2, half, *trailing]`, each block's two halves."""
    lead = x.shape[:x.ndim - 1 - trailing]
    return jnp.reshape(x, (*lead, blocks, 2, half, *x.shape[x.ndim - trailing:]))



def _crossing_tiles(d_out, value, ids, teams, log, beta, *, group, scale):
    """The strict lower triangle of group pairs: one batched score product of G(G-1)/2
    rectangles, never the full C*C. Prefix/decay and group/document masks follow the same
    packed ordering. Every later/earlier group pairing is computed exactly once.
    """
    count = value.shape[-2] // group
    dst, src = np.tril_indices(count, -1)

    def grouped(x, trailing):
        return x.reshape(*x.shape[:x.ndim - 1 - trailing], count, group, *x.shape[x.ndim - trailing:])

    def side(x, ix, trailing):
        return jnp.take(grouped(x, trailing), ix, axis=-2 - trailing)

    left, right = side(d_out, dst, 1), side(value, src, 1)
    scores = jnp.einsum('...piv,...pjv->...pij', left, right)
    kept = ((side(teams, dst, 0)[..., :, None] > side(teams, src, 0)[..., None, :])
            & (side(ids, dst, 0)[..., :, None] == side(ids, src, 0)[..., None, :]))
    # The prefixes' difference exact, its high word rounded once (`prefix_difference`): their high words a
    # compensated scan's, the difference of two lying past a factor of two of each other (a pair from its
    # chunk's first token) rounded, and the pair's decay off by that rounding (row 16485).
    lag = prefix_difference(tuple(side(g, dst, 0)[..., :, None] for g in log),
                            tuple(side(g, src, 0)[..., None, :] for g in log))[0]
    weight = jnp.where(kept, scale * side(beta, src, 0)[..., None, :], 0.)
    return jnp.where(kept, scores, 0.) * jnp.exp(jnp.where(kept, lag, -jnp.inf)) * weight


def _midpoint_pairs(tiles, blocks, half, group):
    """View the packed lower triangle in each block's later-half × earlier-half order."""
    groups = half // group
    start = 2 * groups * np.arange(blocks)[:, None]
    left = start + np.arange(groups)
    right = left + groups
    indices = (right * (right - 1) // 2)[:, :, None] + left[:, None, :]
    rows = jnp.take(tiles, indices, axis=-3).swapaxes(-3, -2)
    return rows.reshape(*tiles.shape[:-3], blocks, half, half)


def _halves(query, key, phi, value, d_out, log, beta, ids, teams, *, scale: float, group: int) -> jax.Array:
    """The crossing sums of a chunk's own pairs `[..., C, A]`: each token `t`'s `sum_{u < t <= s} dA_su (J
    q_s) . k_u`, `dA_su = scale beta_u exp(G_s - G_u) (do_s . v_u)` over pairs of one document (`ids`) and of
    later groups (`teams`, each token's group, a readout apart from its group's writes), by halves: a block's
    later half's pairs with its earlier half's cross each token of either half they lie between, rotated into
    the block midpoint's frame (`phi` less the earlier half's last angle, so readers and writers sum disjoint
    turns and share no prefix under second-order differentiation, row 8656), as a suffix over the later half
    of `(J q_s) . sum_u dA_su k_u` and a prefix over the earlier half of `(J sum_s dA_su q_s) . k_u`; each
    half's own pairs are the next level's. Every term summed crosses its token: no term cancels another.
    The pair-score pass (`do @ v^T`, double-float log-decay lag, `exp`, and gate weights) runs once per chunk
    (row 7672), and each bisection level slices its own disjoint diagonal blocks so off-block tangents never
    enter a block's contraction. `query` and `key` `[..., C, 2 A]` unrotated, `phi` the chunk's within-chunk
    double-float turn prefix `(high, low)` `[..., C, A]`, `value` and `d_out` `[..., C, V]`, `log` the log
    decays' prefix `G` as a double float (`prefix_difference` its pairs') and `beta` `[...,
    C]`, `ids` and `teams` `[..., C]` broadcast against them."""
    length = query.shape[-2]
    total = jnp.zeros((*query.shape[:-1], query.shape[-1] // 2), query.dtype)
    if length <= group:
        return total
    doc, team = (jnp.broadcast_to(t, beta.shape) for t in (ids, teams))
    da = _crossing_tiles(d_out, value, doc, team, log, beta, group=group, scale=scale)
    limit = np.float32(2.0 ** 125)
    size = length
    while size > group:
        half = size // 2
        blocks = length // size
        split = functools.partial(_split, blocks=blocks, half=half)
        q, k = (split(x, 1) for x in (query, key))
        p = tuple(split(part, 1) for part in phi)
        # Slice only each block's own (right-half, left-half) submatrix so the block axis stays outside
        # every contraction and an overflowing tangent in one block never leaks into another.
        pairs = _midpoint_pairs(da, blocks, half, group)
        neg_mid = tuple(-part[..., 0, -1:, :] for part in p)
        p_later = compensated_add(tuple(part[..., 1, :, :] for part in p), neg_mid)
        p_earlier = compensated_add(tuple(part[..., 0, :, :] for part in p), neg_mid)
        q_raw, k_raw = q[..., 1, :, :], k[..., 0, :, :]
        sq, inv_q = _rotated_scale(q_raw)
        sk, inv_k = _rotated_scale(k_raw)
        q_later = scan.rotated(q_raw * sq, *scan.rotation(*p_later)).astype(query.dtype)
        k_earlier = scan.rotated(k_raw * sk, *scan.rotation(*p_earlier)).astype(key.dtype)
        small_p = jax.lax.stop_gradient(jnp.abs(pairs) <= limit)
        p_big = jnp.where(small_p, 0.0, pairs)
        p_small_k = jnp.where(small_p, pairs * jnp.swapaxes(inv_k, -1, -2), 0.0)
        k_inv = jnp.where(jax.lax.stop_gradient(jnp.abs(k_earlier) <= limit), k_earlier * inv_k, k_earlier)
        k_side = (jnp.einsum('...ij,...jk->...ik', p_small_k, k_earlier)
                  + jnp.einsum('...ij,...jk->...ik', p_big, k_inv))
        later = suffix_sums(_crossed(q_later, k_side) * inv_q)
        p_small_q = jnp.where(small_p, pairs * inv_q, 0.0)
        q_inv = jnp.where(jax.lax.stop_gradient(jnp.abs(q_later) <= limit), q_later * inv_q, q_later)
        q_side = (jnp.einsum('...ij,...ik->...jk', p_small_q, q_later)
                  + jnp.einsum('...ij,...ik->...jk', p_big, q_inv))
        terms = _crossed(q_side, k_earlier) * inv_k
        earlier = sums_before(terms)
        level = jnp.stack([earlier, later], axis=-3)
        total = total + jnp.reshape(level, (*level.shape[:-4], length, level.shape[-1]))
        size = half
    return total


def _frames_turn_gradient(framed, cotangents, entering, d_entering, starts, *, pairs: int) -> jax.Array:
    """The cotangent `[B, T, H, A]` of each token's turn of a call whose frames are plain (`plain_frames`,
    no forked table), from its frames' derivatives as mamba_ssm's backward forms it (angle_dt's suffix sum
    of each token's angle cotangent): its queries and keys `framed` `[B, T, H, K]` as the launch read them,
    each in its document's last frame, turned by `Phi_t - Phi_last` (`_in_last_frame`), and their
    cotangents; the memory `entering` `[B, H, K, V]` turned by the first document's `-Phi_last`, and its
    cotangent (both None for none); the first `pairs` pairs of each turned. A turned pair `y` moved by its
    angle moves the loss by `(J y) . dy` (`_crossed`), each token's `c_t` its query's and key's; a
    document's last angle takes every token's back off and the memory entering's, and a token's turn moves
    the frames of its document's tokens from it on, so a token's cotangent is minus its document's `c`
    before it, plus the memory's on the first document's. Its terms each a turned key's or query's size,
    cancelling to the launch's rounding of their gradients, as mamba_ssm's do; the crossing form sums no
    cancelling term (`turn_gradient`)."""
    def crossed(x, dx):
        return _crossed(_wide(x)[..., :2 * pairs], _wide(dx)[..., :2 * pairs])

    queries, keys = (crossed(x, dx) for x, dx in zip(framed, cotangents, strict=True))
    each = queries + keys
    begins = rows_like(jnp.zeros(each.shape[:2], bool) if starts is None else jnp.asarray(starts, bool), each)
    gradient = each - within_documents(each, begins)
    if entering is not None:
        # The memory's angle cotangent, its key pairs' summed over its values, on the first document's tokens.
        moved = -jnp.sum(crossed(jnp.swapaxes(entering, -1, -2), jnp.swapaxes(d_entering, -1, -2)), axis=-2)
        # A token of the first document: no document begins after the row's first token and by it.
        first = jnp.cumsum(begins, axis=1) - begins[:, :1] == 0
        gradient = gradient + jnp.where(first[:, :, None, None], moved[:, None], 0.0)
    return gradient


def turn_gradient(query, key, value, d_out, g, beta, state, d_final, turn, starts, *, scale: float,
                  group: int, pairs: int, documents=None, held: int = 0, entry=None) -> jax.Array:
    """The cotangent of each token's turn `[B, T, H, A]` of a turned call (`call`), in the
    crossing form: `sum_{u < t <= s} dA_su (J q_s) . k_u` over its pairs, `dA_su` a pair's score's cotangent
    (`scale beta_u` times its decays and `do_s . v_u`, of later groups of `group` where a readout is apart
    from its group's writes), `query` and `key` the unrotated queries and keys `[B, T, H, K]`, `value` and
    `d_out` `[B, T, H, V]`, `g` the log decays and `beta` the write gates `[B, T, H]`, `d_final` the final
    memory's cotangent or each stored memory's in its last frame, `turn` `[B, T, H, A]`, `starts` `[B, T]` or
    None. Each chunk works in its own local frame (its entering memory in its opening frame, its leaving
    cotangent in its closing frame, and each level of `_halves` in its block midpoint's frame). This way
    every contraction's two sides sum
    disjoint turns and cancel no shared prefix in first or second order (row 8656)."""
    turned = 2 * pairs
    # Chunks of whole groups, a power of two of them, so a group never straddles two chunks' memories.
    chunk = group * 2 ** max((CHUNK // group).bit_length() - 1, 0)
    rows = (query, key, value, d_out, g, beta, turn)
    if documents is None:
        walked = _packed(*rows, state, d_final, starts, scale=scale, turned=turned, group=group, chunk=chunk)
    else:
        walked = _laid_documents(*rows, state, d_final, documents, entry, scale=scale, turned=turned,
                                 held=held, group=group, chunk=chunk)
    ((q, k, phi, v, do, log, b, ids, teams, sides, memories_pair, leaving_pair, passes, chunk_rot),
     unlaid) = walked
    memories, mem_scales = memories_pair
    leaving, cot_scales = leaving_pair
    (readers, rem_q, reads), (writers, rem_k, writes) = sides
    own = _halves(q, k, phi, v, do, log, b, ids, teams, scale=scale, group=group)
    # A memory's contraction over the tokens of its document that read it, a cotangent's over those that
    # write it (`reads`, `writes`, each chunk's document's alone, a structure, not the readers' values, so
    # every order's derivative stays): another document's token taken out before the products, where a
    # discarded memory of 2^127 times its cotangent was inf and its zero reader made it NaN (row 8519).
    read_out = jnp.where(reads[..., None], do, 0.0)
    written_in = jnp.where(writes[..., None], v, 0.0)
    read_mat, read_post = _scaled_einsum(memories, read_out, rem_q * mem_scales)
    # Scanned: a token's sum meets no term of the tokens before it, a nonfinite one among them (an entering
    # memory of 2^126 times its cotangent) left out, where a triangle's dot multiplied it by zero.
    entered = suffix_sums(_crossed(readers, read_mat) * read_post)
    write_mat, write_post = _scaled_einsum(leaving, written_in, rem_k * cot_scales)
    terms = -(_crossed(writers, write_mat) * write_post)
    left = sums_before(terms)
    c_cos, c_sin = chunk_rot
    decayed = passes * memories
    p_fac, p_inv = _rotated_scale(jnp.swapaxes(decayed, -1, -2))
    p_fac, p_inv = jnp.swapaxes(p_fac, -1, -2), jnp.swapaxes(p_inv, -1, -2)
    passed = scan.rotated(decayed * p_fac, c_cos[..., None, :], -c_sin[..., None, :], axis=-2)
    total_scale = mem_scales * cot_scales * p_inv
    left_small = jax.lax.stop_gradient(
        jnp.max(jnp.abs(leaving), axis=(-2, -1), keepdims=True)
        <= jnp.max(jnp.abs(passed), axis=(-2, -1), keepdims=True))
    one_f = jnp.asarray(1.0, leaving.dtype)
    l_scaled = leaving * jnp.where(left_small, total_scale, one_f)
    p_scaled = passed * jnp.where(left_small, one_f, total_scale)
    through = jnp.sum(_crossed(jnp.swapaxes(l_scaled, -1, -2), jnp.swapaxes(p_scaled, -1, -2)), axis=-2)
    return unlaid(own + entered + left + through[..., None, :])

def _chunked(x, chunks: int, chunk: int):
    """`[B, L, ...]` as `[B, H, chunks, C, ...]`, heads after the batch (`[B, chunks, C]` where it has no
    heads)."""
    x = jnp.reshape(x, (x.shape[0], chunks, chunk, *x.shape[2:]))
    return jnp.moveaxis(x, 3, 1) if x.ndim > 3 else x


def _walk(step, carry, *xs, reverse: bool = False):
    """A scan of `step` over the chunks' axis (2) of each of `xs`, its outputs' laid there again."""
    _, ys = jax.lax.scan(step, carry, tuple(jnp.moveaxis(x, 2, 0) for x in xs), reverse=reverse)
    return jax.tree.map(lambda y: jnp.moveaxis(y, 0, 2), ys)



def _rotated_scale(x):
    """Exact power-of-two factor (0.5 where any component exceeds 2^125, else 1.0) and its inverse so a 2-D
    rotation's <=sqrt(2) growth cannot overflow before a weight enters."""
    limit = np.float32(2.0 ** 125)
    half, one = jnp.asarray(0.5, x.dtype), jnp.asarray(1.0, x.dtype)
    factor = jax.lax.stop_gradient(jnp.where(jnp.max(jnp.abs(x), axis=-1, keepdims=True) > limit, half, one))
    return factor, one / factor


def _reduced_turn(turn, work):
    """Reduce `turn` within pi in at least fp32, preserving wider angle dtypes (e.g. float64 under x64)
    through prefix sums and trigonometry."""
    return scan.within_pi(jnp.asarray(turn, jnp.promote_types(at_least_fp32(turn.dtype), work)))


def _scaled_einsum(mat, vec, rem):
    """Contract `mat` `[..., K, V]` with `vec` `[..., C, V]` scaled by `rem` `[..., C, 1]`, returning
    `(product, post_scale)`: `rem` enters before contracting where `|vec| * rem <= 2^125`, else stays in
    `post_scale` to apply after the cross product so `2^127 * rem` never overflows before a small paired
    component absorbs it."""
    limit = np.float32(2.0 ** 125)
    one = jnp.asarray(1.0, rem.dtype)
    small = jax.lax.stop_gradient(jnp.max(jnp.abs(vec), axis=-1, keepdims=True) <= limit / rem)
    pre, post = jnp.where(small, rem, one), jnp.where(small, one, rem)
    return jnp.einsum('bhnkv,bhncv->bhnck', mat, vec * pre), post


def _chunk_frames(g_laid, turn_laid, cut_laid):
    """Chunk-local log-decay prefix, turn-angle prefix, and closing rotation from laid operands and
    restarts."""
    log = scan.compensated(g_laid, axis=-1, restarts=cut_laid)
    phi = scan.compensated(turn_laid, axis=-2,
                           restarts=jnp.broadcast_to(cut_laid[..., None], turn_laid.shape))
    return log, phi, scan.rotation(phi[0][..., -1, :], phi[1][..., -1, :])


def _transfer(state, kept, added, cos_c, sin_c):
    """Rotate a chunk's scaled `(matrix, scale)` by `(cos_c, sin_c)` and add `added`, halving before
    rotating whenever `kept * matrix` exceeds 2^125 so `sqrt(2)` never overflows."""
    matrix, m_scale = state
    decayed = kept * matrix
    limit, floor = np.float32(2.0 ** 125), np.float32(2.0 ** 124)
    half, one, two = (jnp.asarray(v, matrix.dtype) for v in (0.5, 1.0, 2.0))
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(decayed), axis=(-2, -1), keepdims=True))
    halve = peak > limit
    reset = (peak == 0.0) & (m_scale > one)
    grow = (m_scale > one) & (peak > 0.0) & (peak <= floor)
    rot_fac = jnp.where(halve, half, jnp.where(reset, m_scale, jnp.where(grow, two, one)))
    new_scale = jnp.where(reset, one, m_scale * (one / rot_fac))
    rotated = scan.rotated(decayed * rot_fac, cos_c[..., None, :], sin_c[..., None, :],
                           axis=-2).astype(matrix.dtype)
    return rotated + added * (one / new_scale), new_scale


def _sides(q, k, phi, log, b, reads, writes, scale: float):
    """A chunk's scaled readers and writers with any unabsorbed inverse rotation scale `(readers, rem_q)`
    and `(writers, rem_k)` kept apart: absorb `inv` into the bounded weight when `|weight| <= 0.5` so
    `|weight * inv| <= 1` and neither side overflows."""
    sq, inv_q = _rotated_scale(q)
    sk, inv_k = _rotated_scale(k)
    q_open = scan.rotated(q * sq, *scan.rotation(*phi)).astype(q.dtype)
    phi_to_end = compensated_add(phi, tuple(-part[..., -1:, :] for part in phi))
    k_close = scan.rotated(k * sk, *scan.rotation(*phi_to_end)).astype(k.dtype)
    half, one = jnp.asarray(0.5, q.dtype), jnp.asarray(1.0, q.dtype)
    w_q = (scale * jnp.exp(jnp.where(reads, log[0] + log[1], -jnp.inf)))[..., None]
    abs_q = jax.lax.stop_gradient(jnp.abs(w_q) <= half)
    readers = q_open * jnp.where(abs_q, w_q * inv_q, w_q)
    rem_q = jnp.where(abs_q, one, inv_q)
    lag = prefix_difference(tuple(part[..., -1:] for part in log), log)[0]
    w_k = (b * jnp.exp(jnp.where(writes, lag, -jnp.inf)))[..., None]
    abs_k = jax.lax.stop_gradient(jnp.abs(w_k) <= half)
    writers = k_close * jnp.where(abs_k, w_k * inv_k, w_k)
    rem_k = jnp.where(abs_k, one, inv_k)
    return (readers, rem_q), (writers, rem_k)

def _packed(query, key, value, d_out, g, beta, turn, state, d_final, starts, *, scale: float, turned: int,
            group: int, chunk: int):
    """`turn_gradient`'s chunks of a call of packed documents, each from a zero memory but a row's first
    (`state`): its tokens in `chunk`-token chunks (padded), each token's document's id (`starts`' count
    through it), and the memories entering each chunk (in its opening frame) and their cotangents leaving it
    (in its closing frame), walked over a row's chunks, a document's memory crossing no other's."""
    work = at_least_fp32(jnp.result_type(query, key, value, d_out))
    batch, length, heads, _ = query.shape
    pad = (-length) % chunk
    chunks = (length + pad) // chunk

    def padded(x):
        return jnp.pad(x, [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2))

    def laid(x):
        return _chunked(padded(x), chunks, chunk)

    q, k = (laid(jnp.asarray(x, work)[..., :turned]) for x in (query, key))
    v, do = (laid(jnp.asarray(x, work)) for x in (value, d_out))
    # Each chunk's log decays' prefix restarts at each document's first token: summed across a chunk's
    # documents, a pair of a later one took its decays as a difference of the earlier ones' (PaTH's row
    # 7609: a first document's -2^30 rounded the next one's to nothing). A token whose decay vanishes cuts
    # a head's as a document's start does (`scan.vanished`).
    given = jnp.zeros((batch, length), bool) if starts is None else jnp.asarray(starts, bool)
    begins = rows_like(given, query)
    g, cut = scan.vanished(jnp.asarray(g, work))
    cut = cut | begins[..., None]
    cut_laid = laid(cut)
    log, phi, chunk_rot = _chunk_frames(laid(g), laid(_reduced_turn(turn, work)), cut_laid)
    b = laid(jnp.asarray(beta, work))
    # The ids summed over the padded cuts, so a pad takes its row's last id; and the groups of the pads' ranks
    # held at the row's last: each pad its last real token's, as an edge pad's, which slices every axis of an
    # array and so its sharded batch rows, refused under an `Explicit` mesh.
    ids = _chunked(jnp.cumsum(padded(cut.astype(jnp.int32)), axis=1), chunks, chunk)
    # Each token's group: a row's tokens' ranks in turn from its first, each document beginning a token.
    ranks = jnp.minimum(jnp.arange(length + pad), length - 1) // group
    teams = _chunked(rows_like(jnp.broadcast_to(ranks, (batch, length + pad)), query), chunks, chunk)[:, None]
    before = jnp.concatenate([jnp.zeros_like(ids[..., :1, -1]), ids[..., :-1, -1]], axis=-1)
    reads, writes = ids == before[..., None], ids == ids[..., -1:]
    (readers, rem_q), (writers, rem_k) = _sides(q, k, phi, log, b, reads, writes, scale)
    # A chunk its memory passes through whole: one document's, no decay of it vanished.
    whole = jnp.where(ids[..., -1] == before, log[0][..., -1] + log[1][..., -1], -jnp.inf)
    passes = jnp.exp(whole)[..., None, None]
    written = jnp.einsum('bhnck,bhncv->bhnkv', writers, v * rem_k)
    read = jnp.einsum('bhnck,bhncv->bhnkv', readers, do * rem_q)
    entering = (rows_like(jnp.zeros((batch, heads, turned, v.shape[-1]), work), query) if state is None
                else jnp.asarray(state, work)[:, :, :turned])
    unit = rows_like(jnp.ones((batch, heads, 1, 1), work), query)

    def forward(carry, chunk):
        kept, wrote, cos_c, sin_c = chunk
        return _transfer(carry, kept, wrote, cos_c, -sin_c), carry

    def backward(carry, chunk):
        kept, reader, cos_c, sin_c = chunk
        return _transfer(carry, kept, reader, cos_c, sin_c), carry

    memories = _walk(forward, (entering, unit), passes, written, *chunk_rot)
    leaving = _walk(backward, (jnp.asarray(d_final, work)[:, :, :turned], unit), passes, read, *chunk_rot,
                    reverse=True)

    def unlaid(total):
        total = jnp.reshape(jnp.moveaxis(total, 1, 3), (batch, chunks * chunk, heads, total.shape[-1]))
        return total[:, :length]

    sides = ((readers, rem_q, reads), (writers, rem_k, writes))
    return (q, k, phi, v, do, log, b, ids, teams, sides, memories, leaving, passes, chunk_rot), unlaid

def _laid_documents(query, key, value, d_out, g, beta, turn, given, d_final, documents, entry, *,
                    scale: float, turned: int, held: int, group: int, chunk: int):
    """`turn_gradient`'s chunks of a forked call: each document laid from a chunk's edge (padded to whole
    chunks, as the launches lay it), the memories entering each chunk (in its opening
    frame) walked through the call's table (a document's first chunk enters its `loads` slot's memory, its
    `adds` slot's where given, and its entry write, its last leaves its final in its `stores` slot; slot zero
    none, the next `S'` the given memories `given`, then the stored ones), and their cotangents (in each
    chunk's closing frame) walked back. A stored slot gathers the contributions from each document that
    reads it via `loads` or `adds`, added to its own where the call returns that memory."""
    work = at_least_fp32(jnp.result_type(query, key, value, d_out))
    firsts, loads, stores, *extra = documents
    firsts, loads, stores = (jnp.asarray(t, jnp.int32) for t in (firsts, loads, stores))
    adds = None if not extra or extra[0] is None else jnp.asarray(extra[0], jnp.int32)
    batch, length, heads, _ = query.shape
    count = firsts.shape[1]
    aligned = AlignedDocuments.of(Forked(firsts, loads, stores, None, held, adds), length, chunk)
    chunks = aligned.document.shape[1]
    offset = jnp.arange(chunk, dtype=jnp.int32)
    real = offset < aligned.taken[..., None]
    # Each token appears exactly once. A gap reads zero and writes past the end of its row.
    tokens = jnp.where(real, aligned.start[..., None] + offset, length).reshape(batch, -1)

    def laid(x):
        found = jax.vmap(lambda row, at: row.at[at].get(mode="fill", fill_value=0))(x, tokens)
        return _chunked(found, chunks, chunk)

    q, k = (laid(jnp.asarray(x, work)[..., :turned]) for x in (query, key))
    v, do = (laid(jnp.asarray(x, work)) for x in (value, d_out))
    # A token whose decay vanishes cuts its chunk's prefix (`scan.vanished`): a span through it is none.
    g, cut = scan.vanished(jnp.asarray(g, work))
    cut_laid = laid(cut)
    log, phi, chunk_rot = _chunk_frames(laid(g), laid(_reduced_turn(turn, work)), cut_laid)
    seen = jnp.cumsum(cut_laid.astype(jnp.int32), axis=-1)
    b = laid(jnp.asarray(beta, work))
    on = real[:, None]
    reads, writes = on & (seen == 0), on & (seen == seen[..., -1:])
    (readers, rem_q), (writers, rem_k) = _sides(q, k, phi, log, b, reads, writes, scale)
    head, alive, last, final = aligned.document, aligned.alive, aligned.last, aligned.final
    first = aligned.loads >= 0
    whole = jnp.where(seen[..., -1] == 0, log[0][..., -1] + log[1][..., -1], -jnp.inf)
    passes = (alive[:, None] * jnp.exp(whole))[..., None, None]
    written = jnp.einsum('bhnck,bhncv->bhnkv', writers, v * rem_k)
    read = jnp.einsum('bhnck,bhncv->bhnkv', readers, do * rem_q)
    shape = (batch, heads, turned, v.shape[-1])
    opened = rows_like(jnp.zeros((batch, count, *shape[1:]), work), query)
    if entry is not None:
        # Each document's entry write, its terms summed aligned (`chunked_launch.entry_write`): formed one at
        # a time, a rank-two write of 2^80 keys and 2^80 values that cancels was inf - inf.
        key, value, weight = (jnp.asarray(t, work) for t in entry)
        opened = entry_write(jnp.moveaxis(key[..., :turned], 2, 3), jnp.moveaxis(value, 2, 3),
                             weight[..., None, None])
    entries = jnp.moveaxis(gather_positions(opened, head), 1, 2)
    given_slots = given.shape[1]
    slots = 1 + given_slots + held
    table = jnp.concatenate([rows_like(jnp.zeros((batch, 1, *shape[1:]), work), query),
                             jnp.asarray(given, work)[..., :turned, :],
                             rows_like(jnp.zeros((batch, held, *shape[1:]), work), query)], axis=1)
    into = jnp.maximum(aligned.loads, 0)

    out = jnp.where(aligned.stores > 0, given_slots + aligned.stores, 0)
    added = None if adds is None else jnp.where(first, jnp.take_along_axis(adds, head, axis=1), 0)
    entering_flags = [first, last, final, into, *(() if added is None else (added,)), out]
    empty = rows_like(jnp.zeros(shape, work), query)
    unit = rows_like(jnp.ones((batch, heads, 1, 1), work), query)
    table_unit = rows_like(jnp.ones((batch, slots, heads, 1, 1), work), query)
    memories = _walk(functools.partial(_entering, has_adds=adds is not None),
                     (empty, unit, table, table_unit),
                     *(x[:, None] for x in entering_flags), passes, written, entries, *chunk_rot)
    d_last, d_table = exit_cotangents(jnp.asarray(d_final, work)[..., :turned, :], empty,
                                     table[:, 1 + given_slots:])
    into_stored = jnp.where(into > given_slots, into - given_slots, 0)
    leaving_flags = [first, last, final, into_stored]
    if added is not None:
        leaving_flags.append(jnp.where(added > given_slots, added - given_slots, 0))
    leaving_flags.append(aligned.stores)
    dt_unit = rows_like(jnp.ones((batch, held, heads, 1, 1), work), query)
    leaving = _walk(functools.partial(_leaving, held=held, has_adds=adds is not None, d_final=d_last),
                    (empty, unit, d_table, dt_unit), *(x[:, None] for x in leaving_flags), passes, read,
                    *chunk_rot, reverse=True)

    def unlaid(total):
        values = jnp.moveaxis(total, 1, 3).reshape(batch, chunks * chunk, heads, total.shape[-1])
        out = placed_like(jnp.zeros((batch, length, heads, total.shape[-1]), values.dtype), values)
        return jax.vmap(lambda row, at, x: row.at[at].set(x, mode="drop"))(out, tokens, values)

    # A chunk's tokens apart where a vanished decay cuts them (each chunk one document's).
    ids = head[:, None, :, None] * (chunk + 1) + seen
    # Each token's group, counted from its document's first token (a chunk's edge).
    teams = ((aligned.within[..., None] + offset) // group)[:, None]
    sides = ((readers, rem_q, reads), (writers, rem_k, writes))
    return (q, k, phi, v, do, log, b, ids, teams, sides, memories, leaving, passes, chunk_rot), unlaid


def _slot_pair(table, scales, slots):
    """Each row's memory and power of two from its own slot, with the row a batch dimension."""
    return gather_positions(table, slots)[:, 0], gather_positions(scales, slots)[:, 0]


def _store_slot(table, slots, value):
    """Write one slot per batch row; the row index is never a scattered coordinate."""
    return jax.vmap(lambda row, slot, x: jax.lax.dynamic_update_index_in_dim(row, x, slot, axis=0))(
        table, slots[:, 0], value)


def _entering(carry, chunk, *, has_adds: bool):
    """A forked walk's chunk forward (`_laid_documents`): the scaled memory entering it (its document's first
    chunk's from its loaded slot, its added slot where `has_adds`, and its entry write), the memory leaving it
    (rotated into the chunk's closing frame), stored where its document's last chunk stores."""
    memory, m_scale, table, t_scale = carry
    if has_adds:
        begins, ends, _, into, added, out, kept, wrote, entry, cos_c, sin_c = chunk
    else:
        begins, ends, _, into, out, kept, wrote, entry, cos_c, sin_c = chunk
        added = None
    loaded, load_scale = _slot_pair(table, t_scale, into)
    one = jnp.asarray(1.0, table.dtype)
    extra, add_scale = (None, load_scale) if added is None else _slot_pair(table, t_scale, added)
    taken_scale = jnp.maximum(load_scale, add_scale)
    first = loaded * (load_scale / taken_scale)
    second = None if extra is None else extra * (add_scale / taken_scale)
    written = entry * (one / taken_scale)
    peak = jnp.maximum(jnp.max(jnp.abs(first), axis=(-2, -1), keepdims=True),
                       jnp.max(jnp.abs(written), axis=(-2, -1), keepdims=True))
    if second is not None:
        peak = jnp.maximum(peak, jnp.max(jnp.abs(second), axis=(-2, -1), keepdims=True))
    grow = jax.lax.stop_gradient(peak) > np.float32(2. ** 125)
    factor = jnp.where(grow, jnp.asarray(4., table.dtype), one)
    first, written = first / factor, written / factor
    taken = first + written if second is None else first + second / factor + written
    taken_scale = taken_scale * factor
    memory = jnp.where(begins[..., None, None], taken, memory)
    m_scale = jnp.where(begins[..., None, None], taken_scale, m_scale)
    leaving, next_scale = _transfer((memory, m_scale), kept, wrote, cos_c, -sin_c)
    old, old_scale = _slot_pair(table, t_scale, out)
    stores = (ends & (out > 0))[..., None, None]
    table = _store_slot(table, out, jnp.where(stores, leaving, old))
    t_scale = _store_slot(t_scale, out, jnp.where(stores, next_scale, old_scale))
    return (leaving, next_scale, table, t_scale), (memory, m_scale)


def _gather_slot(d_table, dt_scale, at, begins, entering, next_scale):
    """Accumulate `entering` (scaled by `next_scale`) into stored slot `at` (1-based) where
    `begins & (at > 0)`, doubling that slot's power-of-two scale whenever either term exceeds 2^125."""
    active = (begins & (at > 0))[..., None, None]
    slot = jnp.maximum(at - 1, 0)
    cur, cur_scale = _slot_pair(d_table, dt_scale, slot)
    merged = jnp.where(active, jnp.maximum(cur_scale, next_scale), cur_scale)
    lhs = cur * (cur_scale / merged)
    rhs = jnp.where(active, entering * (next_scale / merged), 0.0)
    limit = np.float32(2.0 ** 125)
    one = jnp.asarray(1.0, d_table.dtype)
    peak = jax.lax.stop_gradient(jnp.maximum(
        jnp.max(jnp.abs(lhs), axis=(-2, -1), keepdims=True),
        jnp.max(jnp.abs(rhs), axis=(-2, -1), keepdims=True)))
    factor = jnp.where(active & (peak > limit), jnp.asarray(2.0, d_table.dtype), one)
    inv_factor = one / factor
    return (_store_slot(d_table, slot, lhs * inv_factor + rhs * inv_factor),
            _store_slot(dt_scale, slot, merged * factor))


def _leaving(carry, chunk, *, held: int, has_adds: bool, d_final):
    """A forked walk's chunk backward (`_laid_documents`): the scaled cotangent of the memory leaving it (its
    document's last chunk's its stored slot's and, the row's last, the final memory's), the memory entering
    it's (rotated into the chunk's opening frame) summed into the referenced stored slots only."""
    cotangent, c_scale, d_table, dt_scale = carry
    if has_adds:
        begins, ends, final, into, added, out, kept, reader, cos_c, sin_c = chunk
    else:
        begins, ends, final, into, out, kept, reader, cos_c, sin_c = chunk
        added = None
    one = jnp.asarray(1.0, d_table.dtype)
    if held:
        from_slot, from_scale = _slot_pair(d_table, dt_scale, jnp.maximum(out - 1, 0))
        stores = (out > 0)[..., None, None]
        from_scale = jnp.where(stores, from_scale, one)
        from_slot = jnp.where(stores, from_slot, 0.0)
    else:
        from_scale = jnp.ones_like(c_scale)
        from_slot = jnp.zeros_like(cotangent)
    ending = from_slot + jnp.where(final[..., None, None], d_final * (one / from_scale), 0.0)
    cotangent = jnp.where(ends[..., None, None], ending, cotangent)
    c_scale = jnp.where(ends[..., None, None], from_scale, c_scale)
    entering, next_scale = _transfer((cotangent, c_scale), kept, reader, cos_c, sin_c)
    if held:
        d_table, dt_scale = _gather_slot(d_table, dt_scale, into, begins, entering, next_scale)
        if added is not None:
            d_table, dt_scale = _gather_slot(d_table, dt_scale, added, begins, entering, next_scale)
    return (entering, next_scale, d_table, dt_scale), (cotangent, c_scale)
