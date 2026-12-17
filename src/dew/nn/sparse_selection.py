"""DeepSeek sparse attention's selection and its execution in the latent space.

A selection is `[B, S, K]` key indices per query, -1 in a slot that names
no key, which is how GLM's reference builds its top-k mask
(`build_attention_mask_from_topk`, modeling_glm5_next.py:1218-1256). The
V3.2 indexer (`dew.nn.mla`), GLM's k-pool indexer (`dew.nn.dsa_kpool`) and
DeepSeek V4's compressed-entry indexer (`dew.nn.deepseek_v4`) all score
their keys through `index_scores` and select through `top_k_selection`,
`selection_mask` turns it into the `[B, S, T]` mask the dense kernels
read, and `sparse_latent_attention` attends it without that mask.
"""

import dataclasses
import functools
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew.mesh import logical_spec
from dew.nn.attention import AttentionImpl, KeyBits, dispatched_route, scaled_dot_product_attention
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.inputs import sequence_blocks
from dew.nn.kernels import decode_attention, generation, router
from dew.nn.kernels.generation import INHERENT, Choice, Route, backend
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.precision import accumulated, at_least_fp32, exact_products, float32_einsum
from dew.nn.scatter import DROPPED
from dew.nn.sharding import (
    HEADS,
    automatic_axes,
    explicit_placement,
    manual_map,
    on_shards,
    row_shards,
    rows_like,
    rows_on_mesh,
    rows_put,
    shard_shapes,
)


def index_agreements(query, keys, precision=None):
    """Each lightning indexer head's agreement of each query with each key, `q_h . k` before its relu,
    at least in fp32 (`at_least_fp32`): queries `[B, S, H, D]` against keys `[B, T, D]` every query
    shares or `[B, S, T, D]` per query, as `[B, S, H, T]`, under `precision`. A key every head
    disagrees with scores zero (`index_scores`), however near zero its agreements sit."""
    wide = at_least_fp32(query.dtype)
    shared = 'bshd,btd->bsht' if keys.ndim == 3 else 'bshd,bstd->bsht'
    return float32_einsum(shared, query.astype(wide), keys.astype(wide), precision=precision)


@dataclasses.dataclass(frozen=True)
class LaunchCase:
    """A selection's launch as its selector reads it (`INDEXER_SCORES`, `SELECTED_BITS`): whether the
    operands it reads are of the widths it takes (`narrow`: 16-bit queries and keys, the indexer's) and
    whether there is anything to launch over (`entries`: a selection of no entries packs nothing)."""

    narrow: bool = True
    entries: bool = True


_TRITON_LAUNCH: tuple[Requirement[LaunchCase], ...] = (
    Requirement('capability', lambda case: generation.triton_runs(),
                "the launch needs a Pallas Triton lowering: a GPU of sm80 or later", row=INHERENT),
    Requirement('entries', lambda case: case.entries, "a selection of no entries: nothing to launch over",
                row=INHERENT, kind='handoff'),
)
"""What a selection's Pallas Triton launch needs: a GPU whose Triton lowering runs, and some entries."""

INDEXER_SCORES: Op[LaunchCase] = Op(Choice.INDEXER_SCORES, (
    Kernel('triton', (*_TRITON_LAUNCH, Requirement(
        'dtypes', lambda case: case.narrow, "the launch reads 16-bit queries and keys; others' agreements "
        "are summed in XLA's program (`index_agreements`, `index_scores`)", row=INHERENT, kind='handoff'))),
    Kernel('xla', (), generic=True)))
"""The summed agreements' selector (`summed_agreements`): Pallas Triton's launch (`indexer_scores`) of 16-bit
operands on a GPU, its heads' agreements never in memory; else, and in a model's draw of its variables
(`generation.drawing`, `selection.select`), XLA's program of them."""

SELECTED_BITS: Op[LaunchCase] = Op(Choice.SELECTED_BITS, (Kernel('triton', _TRITON_LAUNCH),
                                                          Kernel('xla', (), generic=True)))
"""The selected keys' packing's selector (`selected_bits`): Pallas Triton's launch (`packed_bits`) on a GPU;
else, and in a model's draw of its variables (`generation.drawing`, `selection.select`), XLA's, each row by
its own."""


def summed_agreements(query, keys, scale: float) -> jax.Array | None:
    """`sum_h relu(q_h . k) * scale` `[B, S, T]` of `query` `[B, S, H, D]` against the keys every query
    shares, `keys` `[B, T, D]`, in a launch of its own (`indexer_scores`) where its selector takes it
    (`INDEXER_SCORES`: a GPU's Pallas Triton, both 16-bit), its heads' agreements never in memory: on each
    shard of the queries' rows where a mesh's automatic axes are active (`sharding.rows_on_mesh`), the keys
    whole on each. None elsewhere, the agreements `index_agreements`' to sum. A score no derivative reads (a
    selection's, its mask integers): its operands' tangents stop before the launch, which has no rule for
    them."""
    from dew.nn.kernels.indexer_scores import indexer_scores

    narrow = all(jnp.dtype(each.dtype).itemsize == 2 for each in (query, keys))
    if select(INDEXER_SCORES, LaunchCase(narrow=narrow)).kernel != 'triton':
        return None
    operands = (jax.lax.stop_gradient(query), jax.lax.stop_gradient(keys))

    def local(query, keys):
        return indexer_scores(query, keys, scale)

    if not automatic_axes():
        return local(*operands)
    batch, queries = rows_on_mesh(query)
    return manual_map(local, (P(batch, queries, None, None), P(batch, None, None)), P(batch, queries, None))(
        *operands)


def index_scores(agreements, weights, width: int, precision=None):
    """The lightning indexer's score of each query against each key,
    `sum_h w_h relu(q_h . k) / sqrt(head_dim) / sqrt(n_heads)`, at least in
    fp32, from its heads' `agreements` `[B, S, H, T]` (`index_agreements`) of
    queries `width` wide, weighted by `weights` `[B, S, H]`, as `[B, S, T]`;
    the head sum takes `precision`. The V3.2 indexer scores its keys, GLM's
    k-pool its pooled keys and DeepSeek V4 its compressed entries through it."""
    heads, wide = agreements.shape[-2], agreements.dtype
    scores = jnp.maximum(agreements, 0) * width ** -0.5
    # The head sum as a [1, H] by [H, T] product per query: written as the
    # einsum over the scores first, it ran a third slower forward and backward
    # on an H100 at the V3.2 indexer's 64 heads over 4096 keys.
    weighted = (weights.astype(wide) * heads ** -0.5)[..., None, :]
    return accumulated(functools.partial(jnp.matmul, precision=precision),
                       weighted, scores).squeeze(-2)


def top_k_selection(scores, keep, top_k: int, *, forced=None):
    """The `top_k` highest-scoring keys of each query among those `keep`
    allows: `[..., K]` indices with `K = min(top_k, T)`, -1 in a slot no
    allowed key fills, then each of `forced` `[..., F]` (-1 for none), taken
    whatever its score and `keep`, which the top k passes over.

    Exactly `top_k` keys where at least that many are allowed, and every
    allowed key where fewer are, so a sequence the top-k covers attends as
    the dense mixer does. Equal scores choose the lower key index, because
    `jax.lax.top_k` is stable; torch's `topk` promises no tie order, so a
    selection a tie decides may differ from the reference's. `keep` is the
    attention mask over `scores` `[..., T]` (a leading axis of one
    broadcasts), and a key it forbids is never selected whatever the tie
    rule. A block selection takes blocks for keys (`block_maxima`,
    `dew.nn.block_sparse`).
    """
    total = scores.shape[-1]
    keep = jnp.broadcast_to(keep, scores.shape)
    if forced is not None:
        keep = keep & ~jnp.any(jnp.arange(total)[:, None] == forced[..., None, :], axis=-1)
    # Every allowed key ranks above every forbidden one, its score however low (fp32's least, -inf), and
    # the allowed among themselves by their scores, ties by index (row 13536): the keys laid allowed
    # first, each side in its own order (a stable partition by the mask, no sort: a forbidden key's place
    # past every allowed key, its index less the allowed before it), the forbidden at -inf, and the stable
    # top-k taken over that order.
    wide = at_least_fp32(scores.dtype)
    ranked = jnp.where(keep, scores.astype(wide), -jnp.inf)
    allowed = jnp.cumsum(keep, axis=-1, dtype=jnp.int32)
    index = jnp.broadcast_to(jnp.arange(total, dtype=allowed.dtype), allowed.shape)
    place = jnp.where(keep, allowed - 1, allowed[..., -1:] + index - allowed)
    # Each row's keys put at their places, its own (`rows_put`).
    rows = tuple(axis[..., None] for axis in jnp.indices(place.shape[:-1], sparse=True))
    order = rows_put(jnp.zeros_like(place), (*rows, place), index)
    picked = jax.lax.top_k(jnp.take_along_axis(ranked, order, axis=-1), min(top_k, total), is_stable=True)[1]
    chosen = jnp.take_along_axis(order, picked, axis=-1)
    chosen = jnp.where(jnp.take_along_axis(keep, chosen, axis=-1), chosen, -1)
    return chosen if forced is None else jnp.concatenate([chosen, forced.astype(chosen.dtype)], axis=-1)


def selection_mask(indices, total: int):
    """`[B, S, K]` token indices, -1 for none, as the `[B, S, total]` bool mask
    the attention takes: a key is visible to a query iff one of the query's
    indices names it, so out-of-range entries drop out."""
    batch, length, _ = indices.shape
    # A negative index would wrap around in jnp, and one at or past `total`
    # names no key; both go to `DROPPED`, which the scatter drops.
    slots = jnp.where((indices >= 0) & (indices < total), indices, DROPPED)
    # Each row's mask its own, placed as its indices' rows are (`rows_like`, `rows_put`).
    rows = (jnp.arange(batch)[:, None, None], jnp.arange(length)[None, :, None], slots)
    return rows_put(rows_like(jnp.zeros((batch, length, total), jnp.bool_), indices), rows,
                    jnp.ones_like(slots, jnp.bool_), mode="drop")


TOP_K_ROWS = 3
"""The rows of 32-bit entries a top-k mask kernel's thread holds at once (`_top_k_rows`): its keys, their
indices and the search's threshold. `rows.holds` fits them in a thread's registers: 8192 entries a row
compile at 255 registers unspilled on an H100 and a B200, 16384 spill 1.2-1.4 KB, so a wider row walks its
tiles of the widest (`_top_k_tiled`)."""


@dataclasses.dataclass(frozen=True)
class TopKCase:
    """A top-k mask as its selector reads it (`TOP_K`): whether its rows' order keys are 64-bit (`wide`, a
    float64 score's)."""

    wide: bool


TOP_K_SUPPORTS: tuple[Requirement[TopKCase], ...] = (
    Requirement('capability', lambda case: router.placed(),
                "no GPU a Mosaic GPU bundle claims (`router.placed`): off one the kernel interprets, as the "
                "CPU suite runs it where a call names it", row=INHERENT, kind='measured'),
    Requirement('keys', lambda case: not case.wide,
                "a float64 score's 64-bit order keys; the kernel compares 32-bit ones", row=INHERENT),
)
"""What the top-k mask kernel needs: a GPU it compiles for and 32-bit order keys; a row of any width and any
k (`_top_k_found`: one its threads hold whole in their registers, a wider one walked in tiles)."""

TOP_K: Op[TopKCase] = Op(Choice.TOP_K, (Kernel('mosaic', TOP_K_SUPPORTS), Kernel('xla', (), generic=True)),
                         lambda case: 'mosaic' if backend() == 'gpu' else 'xla')
"""The top-k mask's selector (`top_k_keys`): on a GPU one warpgroup a row searching its keys' bits
(`_top_k_rows`), no sort; elsewhere XLA's `top_k` of the keys (`_top_k_xla`)."""


def top_k_keys(scores, keep, top_k: int) -> jax.Array:
    """`top_k_selection`'s selection as the boolean `[..., T]` mask the dense kernels read: `top_k_chosen`'s
    entries."""
    return top_k_chosen(scores, keep, top_k) != 0


def top_k_chosen(scores, keep, top_k: int) -> jax.Array:
    """`top_k_selection`'s selection as int8 `[..., T]`, nonzero where chosen, as its search writes it (a bit
    packer reads it so, `selected_bits`: no boolean copy between them), found with no sort: each
    row's `top_k`
    highest-scoring entries among those `keep` allows (broadcast to the scores), ties to the lower entry,
    every allowed entry where fewer are. Its scores' order keys (`_order_keys`: IEEE totalOrder, -0 taken as 0
    and a NaN above every number, a forbidden entry below them all) hold the k-th largest a row, and the
    ties at it the row takes are those lowest in index while its count lasts. On a GPU a warpgroup a row
    finds both by a search of the keys' 32 bits and of the ties' indices (`_top_k_rows`), a row wider than
    its registers hold walking its tiles (`_top_k_tiled`), whatever k is; elsewhere XLA's
    `top_k` of the keys finds the k-th and a prefix count the ties (`_top_k_xla`); each row by its own
    (`row_shards`). No gradient."""
    entries = scores.shape[-1]
    keep = jnp.broadcast_to(keep, scores.shape)
    count = min(top_k, entries)
    if count == 0:
        return jnp.zeros_like(scores, dtype=jnp.int8)
    scores = jax.lax.stop_gradient(scores)
    wide = at_least_fp32(scores.dtype).itemsize > 4
    found = _top_k_xla if select(TOP_K, TopKCase(wide)).kernel == 'xla' else _top_k_found
    held = functools.partial(_top_k_held, found=found, top_k=count)
    if not automatic_axes():
        return row_shards(held, scores, keep)
    # A mesh's automatic axes active map the search on each shard of the rows (`sharding.rows_on_mesh`): as
    # the order keys formed of both operands lie (scores split by row beside a `keep` split by query, or
    # replicated beside a split one), read off their abstract type alone (`jax.eval_shape`), no keys formed;
    # any other active axis (a tensor axis splitting heads, which the scores have summed) holding each
    # shard's rows.
    rows: list[P] = []
    jax.eval_shape(lambda s, k: rows.append(rows_on_mesh(_order_keys(s, k))), scores, keep)
    return on_shards(held, rows[0], (scores, keep))


def _top_k_held(scores, keep, *, found: Callable, top_k: int) -> jax.Array:
    """`found`'s mask (`_top_k_found`, `_top_k_xla`) of `[..., T]` scores among the entries `keep` allows, a
    row a row of theirs."""
    rows = (-1, scores.shape[-1])
    return found(scores.reshape(rows), keep.reshape(rows), top_k=top_k).reshape(scores.shape)


def _order_keys(scores, keep) -> jax.Array:
    """Each entry's order key: its score (at least fp32, `at_least_fp32`) as a signed integer of its width
    whose order is the scores' (IEEE totalOrder: a negative score's magnitude bits flipped, -0 taken as 0 and
    every NaN as one above every number), a forbidden entry's the least integer, below every score's."""
    wide = scores.astype(at_least_fp32(scores.dtype))
    signed = jnp.dtype(f"int{8 * wide.dtype.itemsize}")
    held = jnp.where(wide == 0, jnp.zeros((), wide.dtype), jnp.where(jnp.isnan(wide), jnp.nan, wide))
    bits = jax.lax.bitcast_convert_type(held, signed)
    flipped = bits ^ (jax.lax.shift_right_arithmetic(bits, jnp.asarray(8 * signed.itemsize - 1, signed))
                      & jnp.iinfo(signed).max)
    return jnp.where(keep, flipped, jnp.iinfo(signed).min)


def _top_k_xla(scores, keep, *, top_k: int) -> jax.Array:
    """`top_k_keys` of scores `[R, T]` in XLA: the k-th largest of their order keys a row (`lax.top_k`), every
    key above it, and the ties at it while the row's count lasts, lowest in index first; those `keep`
    allows."""
    keys = _order_keys(scores, keep)
    threshold = jax.lax.top_k(keys, top_k)[0][..., -1:]
    above, tied = keys > threshold, keys == threshold
    quota = top_k - jnp.sum(above, axis=-1, keepdims=True, dtype=jnp.int32)
    return ((above | (tied & (jnp.cumsum(tied, axis=-1, dtype=jnp.int32) <= quota))) & keep).astype(jnp.int8)


def _top_k_found(scores, keep, *, top_k: int) -> jax.Array:
    """`top_k_keys` of scores `[R, T]` on the kernel: a row its threads hold whole read as the scores and the
    entries `keep` allows, its order keys formed and its mask kept to them in the kernel (`_top_k_rows`: no
    keys or mask between it and XLA); a wider one's keys walked in tiles (`_top_k_tiled`), whatever k is."""
    from dew.nn.kernels.templates import rows

    if rows.holds(scores.shape[1], TOP_K_ROWS):
        return _top_k_rows(scores.astype(at_least_fp32(scores.dtype)), keep, top_k=top_k)
    return _top_k_tiled(_order_keys(scores, keep), top_k=top_k)


def _top_k_tiled(keys, *, top_k: int) -> jax.Array:
    """`top_k_keys` of 32-bit order keys `[R, T]` wider than a warpgroup's registers hold, a warpgroup a row
    walking its tiles of the widest they hold (`rows.map_row_tiles`, staged in shared memory by its first
    pass where the row fits), padded with the least key: each rank decision's candidates counted on every
    tile (`Row.counted`) and summed, the sums deciding its bits as `_top_k_rows`' one row's do (`TOP_K_BITS`
    a decision), so the row's k-th largest key holds whatever k is; its keys above it counted alike, then its
    ties taken in index order across its tiles while the row's count lasts, each tile's ties counted from the
    ties of the tiles before it (`Row.counted_before`). Each pass a runtime loop over the tiles (a decision's
    two tiles a step, its counts' exchanges alternating, `scan.Ranked.parity`): one body a decision, however
    many tiles. No sort, and no tile's top k found apart."""
    from dew.nn.kernels.templates import rows

    least = jnp.iinfo(jnp.int32).min

    def choose(row, tiles):
        width, count = tiles.width, tiles.count
        threshold = row.full(width, least, jnp.int32)
        for index, decision in enumerate(_decisions(32)):
            # Successive counts exchange through alternate scratch rows (a call's writes wait on the barrier
            # past every warp's read of the one before): a decision's calls from the parity its first call
            # takes in the row's sequence of them, two tiles a loop step.
            first, staging = (index * count) % 2, index == 0

            def counted(at, parity, threshold=threshold, decision=decision, staging=staging):
                return row.counted(tiles.load(at, staging=staging), threshold,
                                   dataclasses.replace(decision, parity=parity))

            def pair(step, sums, counted=counted, first=first):
                return tuple(map(lambda held, one, other: held + one + other, sums,
                                 counted(2 * step, first), counted(2 * step + 1, 1 - first)))

            zeros = tuple(jnp.zeros((), jnp.int32) for _ in decision.offsets)
            sums = jax.lax.fori_loop(0, count // 2, pair, zeros)
            if count % 2:
                sums = tuple(map(operator.add, sums, counted(count - 1, first)))
            taken = sum(jnp.where(each >= top_k, 1, 0) for each in sums)
            threshold = threshold ^ row.full(width, jnp.left_shift(taken, decision.shift), jnp.int32)

        def above(at, total):
            return total + row.sum(jnp.where(tiles.load(at) > threshold, 1.0, 0.0))

        room = row.full(width, top_k - jax.lax.fori_loop(0, count, above, jnp.zeros((), jnp.float32)),
                        jnp.float32)

        def tie(at, before):
            held = tiles.load(at)
            # A forbidden entry's key (and a pad's) is the least, which no allowed one's is: a row allowing
            # fewer than k entries takes every allowed one above the least, and no tie at it.
            tied = (held == threshold) & (threshold != least)
            # A tie's count of the row's ties before it, the tiles' before carried through the scan (exact in
            # fp32, a row's at most 2^24), and the count past this tile.
            ahead, past = row.counted_through(tied, before)
            tiles.store(at, jnp.where((held > threshold) | (tied & (ahead < room)), 1, 0).astype(jnp.int8))
            return past

        jax.lax.fori_loop(0, count, tie, jnp.zeros((), jnp.float32))

    return rows.map_row_tiles(keys, choose, tile=rows.widest(TOP_K_ROWS), out_dtype=jnp.int8,
                              name="top_k_mask", pad=least, ranked=TOP_K_BITS, held=TOP_K_ROWS)


TOP_K_BITS = 3
"""The bits of its threshold a top-k mask kernel decides at once (`_top_k_rows`, `scan.Ranked`): their `2^3 -
1` candidates counted together, one barrier and exchange of the warpgroup's four warps' counts a decision
(11 for its 32 bits), against one each bit (32)."""


def _decisions(bits: int) -> tuple:
    """The decisions of a `bits`-bit search from its top bit down, `TOP_K_BITS` at a time (the last the rest),
    their parities alternating."""
    from dew.nn.kernels.templates import scan

    shifts = range(bits - TOP_K_BITS, -TOP_K_BITS, -TOP_K_BITS)
    return tuple(scan.Ranked(max(shift, 0), TOP_K_BITS + min(shift, 0), parity=index % 2)
                 for index, shift in enumerate(shifts))


def _top_k_rows(values, keep=None, *, top_k: int) -> jax.Array:
    """`top_k_keys` of 32-bit order keys `[R, T]` on the Mosaic GPU row template (`rows.map_rows`), or of fp32
    scores where `keep` gives the entries they allow (their order keys formed in the kernel, `_order_keys`,
    and its mask kept to them: XLA forms neither), a warpgroup a row in its registers, its padding the least
    key: the k-th largest key, built from the top as
    the largest whose count of keys at or above it reaches `top_k` (a bit set in the keys' offset order is
    that bit flipped in their signed one), `TOP_K_BITS` bits a decision (`Row.ranked`: their candidates
    counted together); then its ties at it in index order, as many as it has left: each tie's count of the
    ties before it (`Row.counted_before`, a warpgroup scan); no sort. Interpreted off a GPU."""
    from dew.nn.kernels.templates import outputs, rows

    least = jnp.iinfo(jnp.int32).min

    def choose(row, held, *allowed):
        # The row's keys alone held across its search, its mask's forbidden entries the least key
        # (`_order_keys`), which no allowed entry's is, and the keys above and at its threshold formed past
        # it. Holding more across its search took a masked row of 8192 entries to 226 registers a thread on
        # sm100 and sm103 (162 without).
        if allowed:
            held = _order_keys(held, allowed[0] != 0)
        width = held.size
        # Each search's bound held in every lane, laid as the row is: a warpgroup's select broadcasts no
        # scalar predicate.
        bound = row.full(width, top_k, jnp.int32)
        threshold = row.full(width, least, jnp.int32)
        for decision in _decisions(32):
            taken = row.ranked(held, threshold, bound, decision)
            threshold = threshold ^ jnp.left_shift(taken, decision.shift)
        above = row.sum(jnp.where(held > threshold, 1.0, 0.0))
        # The lowest-indexed ties, as many as it has left: a tie's count of ties before it (exact in fp32,
        # a row's at most 2^24) below it. A search of the last tie's index took a third of the row's counts.
        tied = held == threshold
        room = row.full(width, top_k - above, jnp.float32)
        taken = (held > threshold) | (tied & (row.counted_before(tied) < room))
        return (jnp.where(taken & (held != least) if allowed else taken, 1, 0).astype(jnp.int8),)

    def out_type(padded):
        return (outputs.output(jnp.int8, outputs.axis(padded, 0), outputs.axis(padded, 1)),)

    # Scores' padding a zero no entry allows (its key the least), keys' the least key. The rows held at
    # once its keys and its mask (`held`), `keep` spent forming the keys: a masked row of 8192 entries held
    # 142 registers at its peak on sm100, unmasked 141, both within an unmasked launch's residency.
    beside = () if keep is None else ((keep.astype(jnp.int8), 0),)
    (chosen,) = rows.map_rows(values, choose, out_type=out_type, name="top_k_mask",
                              pad=least if keep is None else 0, ranked=TOP_K_BITS, beside=beside, held=2)
    return chosen[:, :values.shape[1]]


def selected_bits(chosen, groups, own=None, documents=None) -> KeyBits:
    """Each query's keys packed as bits (`KeyBits`, `scaled_dot_product_attention`'s `key_runs`) from its
    selection `chosen` `[B, Q, T]` of a row's entries, `groups` `[B, K]` naming each key's entry (one entry a
    key, outside `[0, T)` none), and its own run `own` `[B, Q, 2]` where given: key k's bit its entry's
    choice, or within its own run. One pass of each word's 32 keys a query, read along the query's own row of
    the selection, then its words laid as the template's walks read them (`[W, Q]`, a query block's
    contiguous): no run list, sort or scatter between a selection and its kernel (`selected_runs`' round
    trip).
    `documents`, the queries' and keys' ids `([B, Q], [B, K])` where given, the call's own documents and
    validity (`KeyBits.documented`): a key's bit set for the queries of its id alone, a key of id 0 none's.
    Where its selector takes it (`SELECTED_BITS`: a GPU's Pallas Triton), a launch of its own (`packed_bits`);
    elsewhere XLA's (`_packed_xla`): either on each shard of the selection's rows and queries as they lie,
    the one map over them (`_packed_on_shards`). No gradient."""
    from dew.nn.kernels.packed_bits import packed_bits

    launched = select(SELECTED_BITS, LaunchCase(entries=bool(chosen.shape[-1]))).kernel == 'triton'
    pack = packed_bits if launched else _packed_xla
    return KeyBits(jax.lax.stop_gradient(_packed_on_shards(pack, chosen, groups, own, documents)),
                   documented=documents is not None)


def _laid_keys(values, rows: int, fill: int) -> jax.Array:
    """Each key's `values` `[B, K]` (or one row every row shares) as the words the template's walks read lay
    the keys (`bits_words`: `32 W` of them, the last word past every key's `fill`), int32 `[rows, 32 W]`: its
    kernels take the words as written, no pad of them between."""
    from dew.nn.kernels.templates.attention import bits_words

    keys = values.shape[-1]
    padded = jnp.pad(values.astype(jnp.int32), ((0, 0), (0, 32 * bits_words(keys) - keys)),
                     constant_values=fill)
    return jnp.broadcast_to(padded, (rows, padded.shape[-1]))


def rows_mapped[R](local: Callable[..., R], *operands) -> R:
    """`local(*operands)`, a map of a call's rows each to a row of its own (every operand's leading axis and
    its results' its rows), on each shard of the rows as they lie on Explicit and Auto axes alike
    (`sharding.rows_on_mesh` of the first operand, the one boundary the top-k mask's and the packing's
    maps read), so each device's call holds its own rows alone; on the Explicit axes alone (`row_shards`)
    where no automatic axis is active."""
    if not automatic_axes():
        return row_shards(local, *operands)
    return on_shards(local, P(rows_on_mesh(operands[0])[0]), operands)


def _packed_on_shards(pack: Callable, chosen, groups, own, documents):
    """`pack`'s words (`packed_bits`, `_packed_xla`) of a selection (`selected_bits`' operands) on each shard
    of its rows where a mesh's automatic axes are active, its batch and queries split as they lie on Explicit
    and Auto axes alike (`sharding.rows_on_mesh`), the one map over them, its words `[B, W, Q]` placed as its
    queries are, the keys' entries and ids whole on each (every query reads every key's); the call's own
    arrays where none is."""
    rows = chosen.shape[0]
    ids = () if documents is None else (documents[0], _laid_keys(documents[1], rows, 0))
    operands = (chosen, _laid_keys(groups, rows, -1), *(() if own is None else (own,)), *ids)

    def local(chosen, entry, *rest):
        mine, ids = (None, rest) if own is None else (rest[0], rest[1:])
        return pack(chosen, entry, mine, ids or None)

    if not automatic_axes():
        return local(*operands)
    batch, queries = rows_on_mesh(chosen)
    by_query, by_key = P(batch, queries), P(batch, None)
    specs = (P(batch, queries, None), by_key, *(() if own is None else (P(batch, queries, None),)),
             *(() if documents is None else (by_query, by_key)))
    return manual_map(local, specs, P(batch, None, queries))(*operands)


def _packed_xla(chosen, entry, own=None, documents=None):
    """`packed_bits`' words `[B, W, Q]` in XLA's program, of the same operands: a selection `chosen` `[B, Q,
    T]`, each laid key's entry `entry` `[B, 32 W]` (`_laid_keys`), the queries' own runs `own` `[B, Q, 2]`
    and their and the laid keys' ids `documents` `([B, Q], [B, 32 W])` where given."""
    rows, queries, entries = chosen.shape
    words = entry.shape[-1] // 32
    places = jnp.arange(32 * words, dtype=jnp.int32)
    named = (entry >= 0) & (entry < entries)
    # Each query's choices read along its own row of the selection (`[Q, T]`, an entry's neighbours
    # adjacent) and its words packed there; the packed words alone, 32 keys an element, laid as the walks
    # read them (`[W, Q]`). A read of each key's choices down the selection's columns took every query's
    # `T` entries apart (row 16974: 34 GB of traffic a call for its 268 MiB on a B300).
    if entries:
        seen = jax.vmap(lambda each, at: jnp.take(each, at, axis=1))(chosen, jnp.clip(entry, 0, entries - 1))
        seen = (seen != 0) & named[:, None, :]  # [B, Q, 32 W]
    else:
        # A selection of no entries chooses no key, and reads no choice.
        seen = jnp.zeros((rows, queries, 32 * words), jnp.bool_)
    if own is not None:
        at = places[None, None, :]
        seen = seen | ((at >= own[..., 0, None]) & (at < own[..., 1, None]))
    if documents is not None:
        query_ids, key_ids = documents
        ids = key_ids.astype(jnp.int32)[:, None, :]
        seen = seen & (ids == query_ids.astype(jnp.int32)[..., None]) & (ids != 0)
    bit = jax.lax.shift_left(jnp.uint32(1), (places % 32).astype(jnp.uint32))
    # The bits of a word's keys are distinct powers of two: their sum is their or.
    packed = jnp.sum(jnp.where(seen, bit, jnp.uint32(0)).reshape(rows, queries, words, 32), axis=3,
                     dtype=jnp.uint32)
    return jax.lax.stop_gradient(jax.lax.bitcast_convert_type(jnp.swapaxes(packed, 1, 2), jnp.int32))


SPARSE_QUERY_BLOCK = 128
"""Queries `sparse_latent_attention` attends at once. A block holds its
queries' selected latents, `[B, block, K, kv_lora_rank + rope]`, so this
bounds the gather at 151M values per batch row for V3.2's K of 2048."""


def sparse_latent_attention(query_nope, query_rot, latent, rot, key_weight, value_weight,
                            indices, *, scale: float, precision=None,
                            block: int = SPARSE_QUERY_BLOCK):
    """Attend each query over the `K` keys it selected, in the latent space.

    DeepSeek sparse attention's execution (arXiv 2512.02556, section 2.1;
    FlashMLA's sparse decoding kernel): the keys are never expanded per
    head. The nope query absorbs the key half of `kv_b_proj`, so a logit is
    the absorbed query against the key's latent plus the rope query against
    its shared rope head, and the probabilities weight the selected latents
    before the value half expands the result. It is the same softmax over
    the same keys as the dense attention under the selection mask, in
    `O(S * K)` rather than `O(S * T)`.

    `query_nope` `[B, S, H, n]` and `query_rot` `[B, S, H, p]` are the
    rotated, pre-scaled query halves; `latent` `[B, T, r]` and `rot`
    `[B, T, p]` the normed latent and the rotated rope head; `key_weight`
    `[r, H, n]` and `value_weight` `[r, H, v]` the two halves of
    `kv_b_proj`, which carries no bias in any reference. `indices` is the
    selection, -1 where a slot names no key. `scale` is the kernel's
    `1 / sqrt(n + p)`. Returns `[B, S, H, v]`.

    Queries run in blocks of `block` under `jax.checkpoint`, so neither the
    forward nor the backward pass holds more than one block's gathered
    latents. A query whose selection names no key (padding) averages its
    slots where the dense kernel averages every key; both are outputs
    nothing reads.
    """
    absorbed = float32_einsum('bshn,rhn->bshr', query_nope, key_weight.astype(query_nope.dtype),
                              precision=precision)
    specs, _ = _template_specs(absorbed.shape)
    local_absorbed, local_latent = shard_shapes((absorbed, latent), (specs[0], specs[2]))
    batch, length, heads, rank = local_absorbed.shape
    dtypes = tuple(jnp.dtype(x.dtype) for x in (absorbed, query_rot, latent, rot))
    case = SparseCase(heads, rank, query_rot.shape[-1], indices.shape[-1], dtypes, batch * length,
                      batch * local_latent.shape[1], scale, precision)
    if select(SPARSE, case).kernel == 'template':
        context = templated_context(scale, precision, block)(absorbed, query_rot, latent, rot, indices)
    else:
        context = blocked_context(absorbed, query_rot, latent, rot, indices, scale=scale, precision=precision,
                                  block=block)
    return float32_einsum('bshr,rhv->bshv', context, value_weight.astype(context.dtype),
                          precision=precision)


def blocked_context(absorbed, query_rot, latent, rot, indices, *, scale: float, precision=None,
                    block: int = SPARSE_QUERY_BLOCK):
    """`sparse_latent_attention`'s heads' context in the latent space `[B, S, H, r]`, in XLA: each block of
    `block` queries gathers its selection's latents and rope heads and attends them, under
    `jax.checkpoint`, so neither pass holds more than one block's gathered latents."""
    batch, length, heads, _ = absorbed.shape
    blocks = -(-length // block)

    def blocked(x):
        return sequence_blocks(x, block, blocks, leading=True)

    def gathered(table, where):
        return jax.vmap(lambda rows, at: rows[at])(table, where)

    @jax.checkpoint
    def attend(pieces):
        q_latent, q_rot, at = pieces
        allowed, at = at >= 0, jnp.maximum(at, 0)
        keys, rots = gathered(latent, at), gathered(rot, at)
        wide = at_least_fp32(q_latent.dtype)
        logits = (float32_einsum('bqhr,bqkr->bqhk', q_latent, keys, precision=precision,
                                 preferred_element_type=wide)
                  + float32_einsum('bqhp,bqkp->bqhk', q_rot, rots, precision=precision,
                                   preferred_element_type=wide)) * scale
        logits = jnp.where(allowed[:, :, None, :], logits, jnp.finfo(wide).min)
        weights = jax.nn.softmax(logits, axis=-1)
        return float32_einsum('bqhk,bqkr->bqhr', weights, keys.astype(wide), precision=precision,
                              preferred_element_type=wide).astype(keys.dtype)
    context = jax.lax.map(attend, tuple(blocked(x) for x in (absorbed, query_rot, indices)))
    return jnp.moveaxis(context, 0, 1).reshape(batch, blocks * block, heads, -1)[:, :length]


@dataclasses.dataclass(frozen=True)
class SparseCase:
    """A sparse latent attention call as its selector reads it (`SPARSE`): its `heads`, each over a latent
    `rank` wide and a rope head `rope` wide, the `top_k` slots each query selects, its four operands'
    `dtypes`, its `rows` (a row a query), its `pool_keys` (`B * T`), its `scale`, and its dot `precision`
    (`TEMPLATE_SPARSE_SUPPORTS`)."""

    heads: int
    rank: int
    rope: int
    top_k: int
    dtypes: tuple[jnp.dtype, ...]
    rows: int
    pool_keys: int
    scale: float
    precision: jax.lax.PrecisionLike = None


def _template_tiles(case: SparseCase) -> bool:
    """Whether the attention template's decode reads `case`'s selection on the GPU: its work list derives a
    launch (`attention_decode.planned`, as `templated_context` takes the call)."""
    from dew.nn.kernels.templates import attention as template, attention_decode

    dtype = case.dtypes[0]
    width = case.rank + case.rope
    query = jax.ShapeDtypeStruct((case.rows, 1, case.heads, width), dtype)
    pool = jax.ShapeDtypeStruct((1, case.pool_keys, 1, width), dtype)
    table = jax.ShapeDtypeStruct((case.rows, case.top_k), jnp.int32)
    derived = []

    def planned(query, pool, table):
        lengths = jnp.full((case.rows,), case.top_k, jnp.int32)
        spans = template.spans(1, case.top_k, case.rows, lengths=lengths)
        derived.append(attention_decode.planned(query, pool, pool[..., :case.rank], spans, template.Hooks(),
                                                scale=case.scale, table=table)[0])
        return query

    jax.eval_shape(planned, query, pool, table)
    return derived[0] is not None


TEMPLATE_SPARSE_SUPPORTS: tuple[Requirement[SparseCase], ...] = (
    decode_attention.FAST_FORM,
    Requirement('dtype',
                lambda case: len(set(case.dtypes)) == 1 and case.dtypes[0] in (jnp.bfloat16, jnp.float16),
                lambda case: f"the template's decode reads matching 16-bit operands, not {case.dtypes}",
                row=INHERENT),
    decode_attention.CUDA,
    Requirement('precision', lambda case: exact_products(case.precision, case.dtypes[0]),
                lambda case: f"the template's decode runs exact 16-bit products, not {case.precision}",
                row=INHERENT),
)
"""What the attention template's decode needs to read a selection (`templated_context`)."""


def _sparse_preferred(case: SparseCase) -> str:
    """The attention template's decode over the selected latents on a GPU, the blocked XLA path elsewhere."""
    return 'template' if backend() == 'gpu' else 'xla'


SPARSE: Op[SparseCase] = Op(Choice.SPARSE_ATTENTION, (
    decode_attention.IndexedKernel[SparseCase]('template', TEMPLATE_SPARSE_SUPPORTS, tiles=Requirement(
        'tiles', _template_tiles, lambda case: f"the attention template's decode derives no launch over "
                                               f"{case.top_k} selected latents {case.rank + case.rope} wide "
                                               "on this GPU", row=INHERENT)),
    Kernel('xla', (), generic=True),
), _sparse_preferred)
"""The sparse latent attention's selector: on a GPU the attention template's decode loads each query's
selected latents into its key tiles (`templated_context`), where its requirements hold
(`TEMPLATE_SPARSE_SUPPORTS`); else the blocked XLA path (`blocked_context`), which gathers them."""


def _template_specs(shape: tuple[int, ...]) -> tuple[tuple[P, ...], P]:
    """The per-shard specs (`manual_map`) for `_template_forward`'s operands
    `(absorbed, query_rot, latent, rot, indices)` and output: queries and output by `HEADS` (batch, length,
    heads), `latent` and `rot` by batch (each shard attends its local queries against the full sequence of
    its local batch rows), and `indices` by batch and length."""
    queries = logical_spec(HEADS, shape)
    rows, length_axis, _ = (*queries, None, None, None)[:3]
    return (queries, queries, P(rows), P(rows), P(rows, length_axis)), queries


def _template_forward(absorbed, query_rot, latent, rot, indices, *, scale: float):
    """`templated_context`'s value: a row a query, its heads its rows (`attention_decode.packed`), over its
    selection's latents as one-key pages of the pool of every local row's latents and rope heads side by side
    (`[1, b * T, 1, r + p]`, its values the latents' `r` columns), loaded into the walk's key tiles by the
    page table of its selection's slots (`attention_mosaic_forward.paged_reads`), the slots that name a key
    first, in order, and its keys spanning them; a query naming none reads its first slot, an output
    nothing reads. Sharded per device over batch, length and head axes (`_template_specs`), never gathering
    the global batch. Interpreted where the arrays lie off a GPU, whatever GPU the call is chosen for."""
    from dew.nn.kernels.templates import attention as template, attention_decode, attention_products

    def local(local_absorbed, local_query_rot, local_latent, local_rot, local_indices):
        batch, length, heads, rank = local_absorbed.shape
        keys = local_latent.shape[1]
        # Its content and rope products summed (`attention_products.summed`, §A row 25), in the latents'
        # dtype: the query and key of their one product side by side.
        dtype = local_latent.dtype
        query, laid = attention_products.summed(
            (local_absorbed.astype(dtype), local_query_rot.astype(dtype)),
            (local_latent[:, :, None], local_rot.astype(dtype)[:, :, None]))
        pool = laid.reshape(1, batch * keys, 1, -1)
        named = local_indices >= 0
        taken = jnp.take_along_axis(local_indices, jnp.argsort(~named, axis=-1, stable=True), axis=-1)
        table = (jnp.maximum(taken, 0) + keys * jnp.arange(batch)[:, None, None]).astype(jnp.int32)
        lengths = jnp.maximum(jnp.sum(named, axis=-1), 1).reshape(-1)
        spans = template.spans(1, local_indices.shape[-1], batch * length, lengths=lengths)
        out = attention_decode.attend(
            query.reshape(batch * length, 1, heads, -1), pool, pool[..., :rank], spans, template.Hooks(),
            scale=scale, table=table.reshape(batch * length, -1),
            interpret=generation.placed_platform() != "gpu")
        return out.reshape(batch, length, heads, rank)

    in_specs, out_spec = _template_specs(absorbed.shape)
    explicit = explicit_placement(jax.typeof(absorbed))
    # Its operands placed as the map's specs by the map (`manual_map`), its output restored to the call's.
    out = manual_map(local, in_specs, out_spec)(absorbed, query_rot, latent, rot, indices)
    if explicit is not None and explicit.spec != out_spec:
        out = jax.sharding.reshard(out, explicit)
    return out, ()


@functools.cache
def templated_context(scale: float, precision, block: int) -> Callable:
    """`blocked_context`'s heads' context under `scale`, its value the attention template's decode over the
    selected latents (`_template_forward`), its derivatives at every order the blocked XLA path's at
    `precision` and `block` (`bind`'s stated reverse): reverse mode its pullback, forward mode and the
    orders above the first its tangent; a selection takes none."""
    portable = functools.partial(blocked_context, scale=scale, precision=precision, block=block)
    forward = functools.partial(_template_forward, scale=scale)

    def backward(saved, operands, cotangent, live):
        # The cotangents of the operands' leaves at `live`, those a reverse pass differentiates.
        pulled = jax.tree.leaves(jax.vjp(portable, *operands)[1](cotangent))
        return tuple(pulled[index] for index in live)

    return bind(Statement("test_the_sparse_latent_kernel_holds_every_order", meaning=portable),
                Realization(lambda *operands: forward(*operands)[0], kind=KernelGlue(), pulled=backward,
                            forward=forward))


def block_maxima(scores, visible, block_size: int):
    """Each block of `block_size` entries' best score among those `visible`
    allows (every one where None), `[..., ceil(T / block_size)]`, -inf for a
    block with none: the
    Hierarchical Sparse Indexer's first level's pooling (`candidate_pool`),
    and MiniMax's indexer's onto its key blocks
    (`dew.nn.block_sparse.pooled_selection`)."""
    total = scores.shape[-1]
    count = -(-total // block_size)
    ranked = scores if visible is None else jnp.where(visible, scores, -jnp.inf)
    ranked = jnp.pad(ranked, [(0, 0)] * (ranked.ndim - 1) + [(0, count * block_size - total)],
                     constant_values=-jnp.inf)
    return jnp.max(ranked.reshape(*ranked.shape[:-1], count, block_size), axis=-1)


def candidate_pool(scores, visible, blocks: int, block_size: int):
    """The Hierarchical Sparse Indexer's first level (v41:583-610): the
    `blocks` blocks of `block_size` entries with the highest best score
    (`block_maxima`), the block holding the query's newest entry always
    among them (`top_k_selection`'s `forced`), as the entries they hold,
    `[B, S, min(blocks, ceil(T / block_size)) * block_size]` in ascending
    order, -1 for a pick past the reachable blocks or an entry past the
    last. No entries (a sequence shorter than its compressor's rate) or no
    blocks is an empty pool, which reserves no block for the newest."""
    total = scores.shape[-1]
    best = block_maxima(scores, visible, block_size)
    count = min(blocks, best.shape[-1])
    if count == 0:
        return jnp.full((*scores.shape[:-1], 0), -1, jnp.int32)
    newest = (jnp.sum(visible, axis=-1) - 1) // block_size
    chosen = top_k_selection(best, best > -jnp.inf, count - 1, forced=newest[..., None])
    chosen = jnp.repeat(jnp.sort(chosen, axis=-1), block_size, axis=-1)
    entries = chosen * block_size + jnp.tile(jnp.arange(block_size), chosen.shape[-1] // block_size)
    return jnp.where((chosen >= 0) & (entries < total), entries, -1)


SELECTING = "selecting"
"""The scope a selection's scoring runs under (`jax.named_scope`): products that rank keys rather than
weigh them, as MoBA's gate does in fp32 whatever the logits' arithmetic (`dew.nn.block_sparse.moba_gate`),
which a program's logits are told apart from. A selection's scoring alone, never a product the attention
weighs: a witness of the logits' arithmetic passes over all within it (tests/reference_error.py's
`logits_operands`)."""


def block_runs(keys: int, block: int) -> jax.Array:
    """`[ceil(K / block), 2]`: each block of `block` keys of a sequence of `keys`, its first key and the key
    past its last, the entries a selection of blocks names (`selected_runs`)."""
    starts = jnp.arange(0, keys, block, dtype=jnp.int32)
    return jnp.stack([starts, jnp.minimum(starts + block, keys)], axis=-1)


def selected_runs(selected, bounds, *, own=None, slots=None, causal: bool = True):
    """Key runs `[B, Q, S + 1, 2]` (`[B, Q, S, 2]` without `own`) of a selection `selected` `[B, Q, S]`, each
    query's entries of `bounds` `[B, T, 2]` or `[T, 2]` (each entry's first key and the key past its last, an
    empty run for none: a row's blocks, `block_runs`, or a document's windows), -1 for none, beside each
    query's `own` run `[B, Q, 2]` where given; under causality each up to the query's own key (`slots`
    `[B, Q]`, each query's key, its index where None; -1 for a query with none); sorted, repeats and empty
    runs an empty run after the rest, as `scaled_dot_product_attention`'s `key_runs` takes them, which reads
    a selection of no entries and no own run as no key (the span builder's `_read_runs`). A selection takes
    no gradient. Each row's runs its own, on each shard of the rows an Explicit axis splits (`row_shards`),
    where its sorts' iotas would otherwise ask to be placed as the selection is (row 16548)."""
    rows, queries, _ = selected.shape
    bounds = jnp.broadcast_to(bounds, (rows, *bounds.shape[-2:]))
    slots = jnp.broadcast_to(jnp.arange(queries) if slots is None else slots, (rows, queries))
    held = (selected, bounds, slots) if own is None else (selected, bounds, slots, own)
    return row_shards(functools.partial(_row_runs, causal=causal), *held)


def _row_runs(selected, bounds, slots, own=None, *, causal: bool):
    """`selected_runs` over operands laid out a row each (`bounds` `[B, T, 2]`, `slots` `[B, Q]`)."""
    taken = selected.astype(jnp.int32)
    at = jnp.maximum(taken, 0).reshape(taken.shape[0], -1)
    start, end = (jnp.where(taken >= 0, jnp.take_along_axis(bounds[..., side], at, axis=-1).reshape(
        taken.shape), 0) for side in (0, 1))
    if own is not None:
        start, end = (jnp.concatenate([mine, theirs[..., None]], axis=-1)
                      for mine, theirs in ((start, own[..., 0]), (end, own[..., 1])))
    if causal:
        end = jnp.minimum(end, slots[..., None] + 1)
    held = end > start
    # The held runs first, in order, a repeat of the run before it dropped, the empty after them.
    order = jnp.lexsort((end, jnp.where(held, start, jnp.iinfo(jnp.int32).max)), axis=-1)
    start, end, held = (jnp.take_along_axis(each, order, axis=-1) for each in (start, end, held))
    repeated = jnp.concatenate([jnp.zeros_like(held[..., :1]), (start[..., 1:] == start[..., :-1])
                                & (end[..., 1:] == end[..., :-1])], axis=-1)
    held = held & ~repeated
    order = jnp.argsort(~held, axis=-1, stable=True)
    start, end, held = (jnp.take_along_axis(each, order, axis=-1) for each in (start, end, held))
    runs = jnp.stack([jnp.where(held, start, 0), jnp.where(held, end, 0)], axis=-1)
    return jax.lax.stop_gradient(runs)


class IndexedCall(NamedTuple):
    """`selected_attention`'s one call of the template's indexed form (`indexed_call`): its query, keys and
    values a selection a row (`[B * R, S, h, D]`), its keyword arguments (`key_runs` among them) and its
    output's layout back, `[B, Q, R * h, Dv]`."""

    query: jax.Array
    key: jax.Array
    value: jax.Array
    call: dict
    laid: Callable[[jax.Array], jax.Array]


def indexed_call(query, key, value, selected, bounds, *, own=None, slots=None, key_valid=None,
                 causal: bool = True, **options) -> IndexedCall:
    """`selected_attention`'s call prepared once (`IndexedCall`), for a caller reading its route ahead of
    its dispatch (`indexed_route`, `indexed_attention`; MSA's teacher)."""
    rows, queries, heads, _ = query.shape
    groups = selected.shape[1]
    per = heads // groups
    shared = groups // key.shape[2]

    def batched(array: jax.Array, held: int) -> jax.Array:
        # `[B, S, R * held, D]` as `[B * R, S, held, D]`, a selection a row.
        length, depth = array.shape[1], array.shape[-1]
        return array.reshape(rows, length, groups, held, depth).transpose(0, 2, 1, 3, 4).reshape(
            rows * groups, length, held, depth)

    def rowed(array):
        # A row's `[B, ...]` (or one every row shares) at each of its selections' rows.
        return None if array is None else jnp.repeat(jnp.broadcast_to(array, (rows, *array.shape[-1:])),
                                                     groups, axis=0)

    rowed_bounds = jnp.repeat(jnp.broadcast_to(bounds, (rows, *bounds.shape[-2:])), groups, axis=0)
    rowed_own = None if own is None else jnp.repeat(own, groups, axis=0)
    runs = selected_runs(selected.reshape(rows * groups, queries, -1), rowed_bounds, own=rowed_own,
                         slots=rowed(slots), causal=causal)
    key, value = (jnp.repeat(each, shared, axis=2) for each in (key, value))
    if (sinks := options.get("sinks")) is not None:
        # A head's sinks, or a query's own `[B, Q, R * h]`, at each selection's row and its heads, laid as its
        # queries are (`batched`): `[B * R, Q, h]`.
        spread = jnp.broadcast_to(sinks, (rows, queries, heads)) if sinks.ndim == 1 else sinks
        options = {**options, "sinks": batched(spread[..., None], per)[..., 0]}
    call = dict(causal=causal and slots is None, key_runs=runs, key_valid=rowed(key_valid), **options)

    def laid(out):
        out = out.reshape(rows, groups, queries, per, -1).transpose(0, 2, 1, 3, 4)
        return out.reshape(rows, queries, heads, -1)

    return IndexedCall(batched(query, per), batched(key, 1), batched(value, 1), call, laid)


def selected_attention(query, key, value, selected, bounds, *, own=None, slots=None, key_valid=None,
                       causal: bool = True, implementation: AttentionImpl = 'auto', **options):
    """Attention whose each query reads the entries its selection names (`selected` `[B, R, Q, S]`, a
    selection a GQA group's or a query head's, `selected_runs` over `bounds`) and its `own` run `[B, Q, 2]`
    where given, each of the `R` selections a row of the call's batch (the key runs are a row's), the call's
    real keys alone where `key_valid` `[B, K]` marks them (a run spans a hole the validity hides): `query`
    `[B, Q, R * h, D]`, `key` and `value` `[B, K, G, D]` with `R` a multiple of `G` (a head's selection
    reads its group's keys), out `[B, Q, R * h, Dv]`, through the template's indexed form
    (`scaled_dot_product_attention`'s `key_runs`). `options` are the call's other arguments, its `sinks` (a
    head's `[R * h]`, or a query's own `[B, Q, R * h]`) laid at each selection's row. A call whose
    queries are its keys (`slots` None) states its causality to the kernel too; a cache call's runs alone
    end each query's keys."""
    return indexed_attention(indexed_call(query, key, value, selected, bounds, own=own, slots=slots,
                                          key_valid=key_valid, causal=causal, **options), implementation)


def indexed_attention(prepared: IndexedCall, implementation: AttentionImpl = 'auto', *,
                      route: Route | None = None) -> jax.Array:
    """A prepared indexed call (`indexed_call`) dispatched on `implementation`, or on its decided `route`
    as it is (`indexed_route`), its route reported there: `[B, Q, R * h, Dv]`."""
    return prepared.laid(scaled_dot_product_attention(prepared.query, prepared.key, prepared.value,
                                                      implementation=implementation, route=route,
                                                      **prepared.call))


def indexed_route(prepared: IndexedCall) -> Route:
    """The route a prepared indexed call takes under 'auto', decided where its dispatch decides it, at a
    sequence exchange's instance's geometry (`attention.dispatched_route`), reported nowhere: what a caller
    runs it on (`indexed_attention`'s `route`, which reports it) and hands to a computation beside it
    (MSA's teacher, `block_sparse.msa_scores`), one decision whole (train 1430's review)."""
    return dispatched_route(prepared.query, prepared.key, prepared.value, **prepared.call)
