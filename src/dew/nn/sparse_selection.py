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
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew._rime import composites, rows_dispatch
from dew._rime.composites.common import _take_optional
from dew.mesh import logical_spec, named_partitions, spec_axes, whole_along
from dew.nn.attention import AttentionImpl, KeyBits, dispatched_route, scaled_dot_product_attention
from dew.nn.attention_masks import spans as key_spans
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.inputs import sequence_blocks
from dew.nn.kernels.generation import INHERENT, Choice, Route, backend
from dew.nn.kernels.selection import Kernel, Op, Requirement, select, selected
from dew.nn.paged_entries import PagedEntries, shards_are_groups, whole_pool_table, window_slice
from dew.nn.precision import accumulated, at_least_fp32, exact_products, float32_einsum, widened
from dew.nn.scatter import DROPPED
from dew.nn.sharding import (
    HEADS,
    RESIDUAL,
    automatic_axes,
    explicit_placement,
    manual_map,
    on_shards,
    placed_on_mesh,
    row_shards,
    rows_like,
    rows_on_mesh,
    rows_put,
    shard_shapes,
    typed_mesh,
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
    launch: composites.Launch | None = None
    """The launches Rime's planner is asked of (`composites.launch`, `rows_dispatch.launch_declined`); None
    for a selection's that states none (the indexer's)."""


_RIME_SCORES: tuple[Requirement[LaunchCase], ...] = (
    Requirement('dtypes', lambda case: case.narrow, "the launch reads 16-bit queries and keys; others'"
                " agreements are summed in XLA's program (`index_agreements`, `index_scores`)", row=INHERENT,
                kind='handoff'),
    Requirement('entries', lambda case: case.entries, "a slice of no keys: nothing to launch over",
                row=INHERENT, kind='handoff'),
)
"""What the scores' Rime launch needs beside the target, the runtime and the plan every Rime kernel needs
(`rows_dispatch.rime_kernel`): 16-bit queries and keys, and some keys."""

INDEXER_SCORES: Op[LaunchCase] = Op(Choice.INDEXER_SCORES, (
    rows_dispatch.rime_kernel(_RIME_SCORES, rows_dispatch.launch_declined, "indexer scores"),
    Kernel('xla', (), generic=True, portable=True)))
"""The summed agreements' selector (`summed_agreements`): Rime's launch (`rime.indexer_scores`) of 16-bit
operands on a GPU, its heads' agreements never in memory; else, and in a model's draw of its variables
(`generation.drawing`, `selection.select`), XLA's program of them."""

_RIME_PACKING: tuple[Requirement[LaunchCase], ...] = (
    Requirement('entries', lambda case: case.entries, "a selection of no entries: nothing to launch over",
                row=INHERENT, kind='handoff'),
)
"""What the packing's Rime launch needs beside the target, the runtime and the plan every Rime kernel needs
(`rows_dispatch.rime_kernel`): some entries."""

SELECTED_BITS: Op[LaunchCase] = Op(Choice.SELECTED_BITS, (
    rows_dispatch.rime_kernel(_RIME_PACKING, rows_dispatch.launch_declined, "packing"),
    Kernel('xla', (), generic=True, portable=True)))
"""The selected keys' packing's selector (`selected_bits`, `selected_slot_bits`): Rime's launch
(`rime.packed_bits`, `rime.packed_slot_bits`) on a GPU; else, and in a model's draw of its variables
(`generation.drawing`, `selection.select`), XLA's, each row by its own."""


def _scored(query, keys: jax.Array | PagedEntries, live, *offset, scale: float,
            window_count: int | None) -> jax.Array:
    """One launch of the summed agreements (`composites.indexer_scores`) over one shard's operands
    (`_launched`), its slice's offset last where the slice starts past zero: under a map over lanes, one
    launch over the lanes' rows (`_folded`)."""
    paged = isinstance(keys, PagedEntries)
    held = (keys.pool, keys.table) if paged else (keys,)
    form = _Form(scale, window_count, (keys.per, keys.size) if paged else None, live is not None,
                 bool(offset))
    return _lanes(form)(query, *held, *(() if live is None else (live,)), *offset)


class _Form(NamedTuple):
    """A launch's statics beside its operands (`_lanes`): its scale, its slice's width, a paged cache's
    `(per, size)` (None for shared keys), whether its rows' live counts and its slice's offset are given."""

    scale: float
    window_count: int | None
    pages: tuple[int, int] | None
    live: bool
    offset: bool


def _parts(form: _Form, held: tuple | list) -> tuple:
    """`_lanes`' operands, or each one's flag, by role: the queries, the shared keys or a cache's pool, its
    tables, the rows' live counts and the slice's offset (each None where `form` gives none,
    `common._take_optional`)."""
    (table, live, offset), _ = _take_optional(held, 2, form.pages is not None, form.live, form.offset)
    return held[0], held[1], table, live, offset


def _unpacked(form: _Form, arrays: tuple) -> tuple:
    """`_lanes`' operands as the launch takes them: the queries, the keys (a paged cache's as
    `PagedEntries`), the rows' live counts (None where none) and the slice's offset (0 where none)."""
    query, keys, table, live, offset = _parts(form, arrays)
    held = keys if form.pages is None else PagedEntries(keys, table, *form.pages)
    return query, held, live, 0 if offset is None else offset


@functools.cache
def _lanes(form: _Form) -> Callable[..., jax.Array]:
    """The launch of `form` over its operands, mapped over lanes as one launch over every lane's rows
    (`_folded`), never the decomposition a composite's map evaluates past one lane."""

    @jax.custom_batching.custom_vmap
    def launch(*arrays):
        query, keys, live, offset = _unpacked(form, arrays)
        return composites.indexer_scores(query, keys, form.scale, live=live, offset=offset,
                                         window_count=form.window_count)

    @launch.def_vmap
    def mapped(lanes: int, batched: list[bool], *arrays):
        return _folded(launch, form, lanes, batched, arrays), True

    return launch


def _folded(launch: Callable[..., jax.Array], form: _Form, lanes: int, batched: list[bool],
            arrays: tuple) -> jax.Array:
    """`launch` mapped over `lanes` (each operand's leading axis where `batched`) as one launch whose rows are
    every lane's rows in turn: the queries, the shared keys or a cache's tables and the live counts folded
    lane by lane into rows (one given every lane broadcast first), or lanes of queries alone over shared keys
    along each row's queries, the keys one copy; a pool each lane holds its own laid after
    the one before, each lane's tables indexing it whole (`whole_pool_table`), so each entry reads its own
    lane's page and one naming none reads none; a slice's offset each lane states its own laid on each of its
    rows (`[R]`, which the launch reads row by row), every lane still one launch (`_offset_rows`)."""
    query, keys, table, live, offset = _parts(form, arrays)
    query_lanes, key_lanes, table_lanes, live_lanes, offset_lanes = _parts(form, batched)

    def whole(each: jax.Array, mapped: bool) -> jax.Array:
        return each if mapped else jnp.broadcast_to(each, (lanes, *each.shape))

    def rows(each: jax.Array, mapped: bool) -> jax.Array:
        laid = whole(each, mapped)
        return laid.reshape(lanes * laid.shape[1], *laid.shape[2:])

    if not any(batched[1:]):
        # Lanes of queries alone over keys every lane shares: the lanes laid along each row's queries, the
        # keys read where they lie, one copy, never one a lane.
        laid = jnp.moveaxis(query, 0, 1).reshape(query.shape[1], lanes * query.shape[2], *query.shape[3:])
        scored = launch(laid, *arrays[1:])
        return jnp.moveaxis(scored.reshape(scored.shape[0], lanes, query.shape[2], *scored.shape[2:]), 1, 0)
    if offset is not None:
        offset = _offset_rows(offset, offset_lanes, lanes, whole(query, query_lanes).shape[1])
    if table is None:
        held = (rows(keys, key_lanes),)
    elif key_lanes:
        # Each lane's pool a group of the lanes' (`whole_pool_table`, in int32 whatever the table's width):
        # an entry naming none of its own lane's pages (negative, or its pool's size and past) past every
        # page, never the next lane's.
        pages = keys.shape[1]
        held = (keys.reshape(lanes * pages, *keys.shape[2:]),
                whole_pool_table(rows(table, table_lanes), lanes * pages, lanes))
    else:
        held = (keys, rows(table, table_lanes))
    folded = launch(rows(query, query_lanes), *held, *(() if live is None else (rows(live, live_lanes),)),
                    *(() if offset is None else (offset,)))
    return folded.reshape(lanes, -1, *folded.shape[1:])


def _offset_rows(offset: jax.Array, mapped: bool, lanes: int, rows: int) -> jax.Array:
    """The slice offset `_folded`'s one launch reads over `lanes` of `rows` rows each, folded lane by lane:
    one every lane and row shares as it is (`[1]`); else each folded row's own `[lanes * rows]`, a lane's one
    (`mapped`, `[lanes]`) repeated over its rows, and each row's own (`[rows]`, `[lanes, rows]` where mapped)
    repeated over the lanes that share it."""
    if not mapped and jnp.size(offset) == 1:
        return offset
    laid = (offset if mapped else jnp.broadcast_to(offset, (lanes, *jnp.shape(offset)))).reshape(lanes, -1)
    return jnp.broadcast_to(laid, (lanes, rows)).reshape(-1)


def _row_offsets(offset, rows: int) -> bool:
    """Whether `offset` is each of the call's `rows` own (`[rows]`, rows past one), which its launch reads
    row by row, else the one every row shares."""
    return jnp.ndim(offset) == 1 and offset.shape[0] == rows != 1


def _launched(query, keys: jax.Array | PagedEntries, live, offset) -> tuple[tuple, tuple | None]:
    """`summed_agreements`' operands as its launches read them, and their specs on the active mesh's automatic
    axes (None off one): the queries' rows, and each row's table and live keys, a shard's (`rows_on_mesh`),
    the keys whole on each, a paged cache's pool its shards' own group's part where they are its groups
    (`shards_are_groups`), else whole; the slice's offset, as given, where it starts anywhere but zero, a
    shard's own rows' where each row states its own (`_row_offsets`), else whole. A paged cache's keys keep
    their tables as written (`_addressed` names the pages each launch's tables read)."""
    shifted = () if isinstance(offset, int) and offset == 0 else (offset,)
    operands = (query, keys, live, *shifted)
    if not automatic_axes():
        return operands, None
    batch, queries = rows_on_mesh(query)
    placed = _pool_specs(keys, batch) if isinstance(keys, PagedEntries) else P(batch, None, None)
    offsets = tuple(P(batch) if _row_offsets(each, query.shape[0]) else P() for each in shifted)
    return operands, (P(batch, queries, None, None), placed, None if live is None else P(batch), *offsets)


def _addressed(keys: jax.Array | PagedEntries, specs: tuple | None) -> jax.Array | PagedEntries:
    """`keys` as each launch of `specs` (`_launched`) addresses them: a paged cache's as `_held_pool`
    holds them."""
    if not isinstance(keys, PagedEntries):
        return keys
    return _held_pool(keys, None if specs is None else specs[1])


def _scores_case(query, keys: jax.Array | PagedEntries, operands: tuple, specs: tuple | None, *,
                 scale: float = 1.0, window_count: int | None = None) -> LaunchCase:
    """The launch of `query`'s scores against `keys` as its selector reads it: over `operands` (`_launched`)
    abstract at a shard's shapes (`shard_shapes` of `specs`), a paged cache's ungrouped, its tables' values no
    plan reads."""
    paged = isinstance(keys, PagedEntries)
    flat, tree = jax.tree.flatten(operands)
    # A slice's offset given as a number is an int32 scalar to a plan, which reads no operand's value.
    flat = [jax.ShapeDtypeStruct((), jnp.int32) if isinstance(each, int) else each for each in flat]
    shaped = (shard_shapes(flat, jax.tree.leaves(specs, is_leaf=lambda spec: isinstance(spec, P)))
              if specs is not None else [jax.ShapeDtypeStruct(each.shape, each.dtype) for each in flat])
    stated = jax.tree.unflatten(tree, shaped)
    if paged:
        stated = (stated[0], stated[1].replace(groups=1), *stated[2:])
    width = window_count or (keys.count if paged else keys.shape[1])
    return LaunchCase(narrow=all(jnp.dtype(each.dtype).itemsize == 2
                                 for each in (query, keys.pool if paged else keys)),
                      entries=bool(width), launch=composites.launch(_scored, *stated, scale=scale,
                                                                    window_count=window_count))


def sums_in_launch(query, keys: jax.Array | PagedEntries) -> bool:
    """Whether `summed_agreements` sums `query`'s agreements with `keys` in a launch, none in memory, asked
    ahead of it."""
    case = _scores_case(query, keys, *_launched(query, keys, None, 0))
    return selected(INDEXER_SCORES, case).name == 'rime'


def taken_keys(keys: jax.Array | PagedEntries, *, live: jax.Array | None = None, offset: jax.Array | int = 0,
               window_count: int | None = None) -> tuple[jax.Array, jax.Array | None]:
    """The keys `[B, chunk, D]` a query's scores read: `keys`' (a paged cache's, from where they lie) over
    slice `[offset, offset + chunk)` (`chunk` every key where `window_count` is None), zero outside `[0, T)`
    and past a row's `live` first; and which of them each row holds, `[B, chunk]` (None where it holds every
    one), whose scores alone are summed (`held_scores`)."""
    if isinstance(keys, PagedEntries):
        return keys.slice_at(offset, keys.count if window_count is None else window_count, live=live)
    if window_count is None and live is None and isinstance(offset, int) and offset == 0:
        return keys, None
    count = keys.shape[1] if window_count is None else window_count
    _, in_bounds, safe = window_slice(offset, count, keys.shape[1], keys.shape[0], live)
    return jnp.where(in_bounds[..., None], jnp.take_along_axis(keys, safe[..., None], axis=1), 0), in_bounds


def held_scores(agreements: jax.Array, held: jax.Array | None, scale: float) -> jax.Array:
    """`sum_h relu(agreements) * scale` `[B, S, chunk]` of a query's heads' `agreements` `[B, S, H, chunk]`
    (`index_agreements`), zero at each key its row does not hold (`held` `[B, chunk]`, `taken_keys`'; None
    where it holds every one): a NaN query's score there too, as `summed_agreements`' launch writes it."""
    scores = jnp.sum(jnp.maximum(agreements, 0), axis=-2) * scale
    return scores if held is None else jnp.where(held[:, None, :], scores, 0)


def summed_agreements(query, keys: jax.Array | PagedEntries, scale: float, *, live: jax.Array | None = None,
                      offset: jax.Array | int = 0, window_count: int | None = None) -> jax.Array | None:
    """`sum_h relu(q_h . k) * scale` `[B, S, chunk]` of `query` `[B, S, H, D]` against the keys every query
    shares, `keys` `[B, T, D]` or a paged cache's where they lie (`PagedEntries`, none gathered), over slice
    `[offset, offset + chunk)` (`chunk = T` when `window_count is None`), in a launch of its own
    (`composites.indexer_scores`) where its selector takes it (`INDEXER_SCORES`: a GPU's Rime launch, both
    16-bit), its heads' agreements never in memory: on each shard of the queries' rows where a mesh's
    automatic axes are active (`sharding.rows_on_mesh`), the keys whole on each, a pool split into the shards'
    groups each its own part (`_pool_specs`). None elsewhere, the agreements `index_agreements`' to sum
    (`taken_keys`). A row's keys past its `live` `[B]` first, where given, are no query's: neither read nor
    scored, zero. A score no derivative reads (a selection's, its mask integers): its operands' tangents stop
    before the launch."""
    query, keys = jax.lax.stop_gradient((query, keys))
    operands, specs = _launched(query, keys, live, offset)
    case = _scores_case(query, keys, operands, specs, scale=scale, window_count=window_count)
    if select(INDEXER_SCORES, case).kernel != 'rime':
        return None
    scored = functools.partial(_scored, scale=scale, window_count=window_count)
    shifted = (jnp.asarray(each, jnp.int32) for each in operands[3:])
    held = (operands[0], _addressed(keys, specs), live, *shifted)
    if specs is None:
        return scored(*held)
    return manual_map(scored, specs, P(*specs[0][:2], None))(*held)


def _pool_specs(keys: PagedEntries, batch) -> PagedEntries:
    """A paged cache's specs as each shard of the rows a mesh lays on `batch` reads it: where the shards are
    the pool's groups (`shards_are_groups`), each its own part of the pool, else the pool whole on each; each
    row's table its shard's (rank-3 vector and rank-2 scalar pools alike, `INDEX_FIRSTS`'s)."""
    split = shards_are_groups(keys.groups, batch)
    return keys.replace(pool=P(batch if split else None, *((None,) * (keys.pool.ndim - 1))),
                        table=P(batch, None), groups=1)


def _held_pool(keys: PagedEntries, specs: PagedEntries | None) -> PagedEntries:
    """A paged cache's `keys` as a shard of `specs` (`_pool_specs`; None off a mesh) reads them: its own part
    of the pool where they split it, which its rows' tables name pages of; else the pool whole, the tables
    naming pages of the whole (`ungrouped`)."""
    return keys.replace(groups=1) if specs is not None and specs.pool[0] is not None else keys.ungrouped()


def _pool_on_shards(keys: PagedEntries, batch) -> tuple[PagedEntries, PagedEntries]:
    """A paged cache's `keys` as each shard of the rows a mesh lays on `batch` reads them (`_held_pool`), and
    their specs (`_pool_specs`)."""
    specs = _pool_specs(keys, batch)
    return _held_pool(keys, specs), specs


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


@dataclasses.dataclass(frozen=True)
class TopKCase:
    """A top-k mask as its selector reads it (`TOP_K`): whether its rows' order keys are 64-bit (`wide`, a
    float64 score's), how many entries a row keeps (`top_k`), and its launch as Rime's planner is asked of it
    (`launch`, `_top_k_rime`'s over the rows)."""

    wide: bool
    top_k: int
    launch: composites.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


TOP_K_SUPPORTS: tuple[Requirement[TopKCase], ...] = (
    Requirement('keys', lambda case: not case.wide,
                "a float64 score's 64-bit order keys; Rime's top-k compares 32-bit ones", row=INHERENT),
)
"""What Rime's top-k mask needs beside its plan (`TopKCase.launch`): 32-bit order keys."""

TOP_K: Op[TopKCase] = Op(
    Choice.TOP_K,
    (rows_dispatch.rime_kernel(TOP_K_SUPPORTS, rows_dispatch.launch_declined, "top-k mask"),
     Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if rows_dispatch.target_sm() is not None else 'xla')
"""The top-k mask's selector (`top_k_keys`): on a GPU Rime's launch (`rime.top_k_mask`, `_top_k_rime`), no
sort; elsewhere, or for a call it refuses (its refusal on the route), XLA's `top_k` of the keys
(`_top_k_xla`)."""


def top_k_keys(scores, keep, top_k: int) -> jax.Array:
    """`top_k_selection`'s selection as the boolean `[..., T]` mask the dense kernels read: `top_k_chosen`'s
    entries."""
    return top_k_chosen(scores, keep, top_k) != 0


def top_k_chosen(scores, keep, top_k: int) -> jax.Array:
    """`top_k_selection`'s selection as uint8 `[..., T]`, nonzero where chosen, as its search writes it (a bit
    packer reads it so, `selected_bits`: no boolean copy between them), found with no sort: each row's `top_k`
    highest-scoring entries among those `keep` allows (broadcast to the scores), ties to the lower entry,
    every allowed entry where fewer are. Its scores' order keys (`_order_keys`: IEEE totalOrder, -0 taken as 0
    and a NaN above every number, a forbidden entry below them all) hold the k-th largest a row, and the
    ties at it the row takes are those lowest in index while its count lasts. On a GPU Rime's launch finds
    both (`_top_k_rime`), whatever k is; elsewhere XLA's `top_k` of the keys finds the k-th and a prefix count
    the ties (`_top_k_xla`); each row by its own (`_rows_held`). No gradient."""
    entries = scores.shape[-1]
    keep = jnp.broadcast_to(keep, scores.shape)
    count = min(top_k, entries)
    if count == 0:
        return jnp.zeros_like(scores, dtype=jnp.uint8)
    scores = jax.lax.stop_gradient(scores)
    wide = at_least_fp32(scores.dtype).itemsize > 4
    flat = (math.prod(scores.shape[:-1]), entries)
    launch = composites.launch(_top_k_rime, jax.ShapeDtypeStruct(flat, scores.dtype),
                               jax.ShapeDtypeStruct(flat, keep.dtype), top_k=count)
    found = _top_k_xla if select(TOP_K, TopKCase(wide, count, launch)).kernel == 'xla' else _top_k_rime
    held = functools.partial(_top_k_held, found=found, top_k=count)
    # Each leading entry a row of its own (every leading dimension, a query head's too); the entries each
    # chooses among whole wherever an axis splits them (`mesh.whole_along`), never taken as rows.
    scores, keep = (whole_along(x, scores.ndim - 1) for x in (scores, keep))
    return _rows_held(held, (scores, keep), scores.ndim - 1)


def _top_k_held(scores, keep, *, found: Callable, top_k: int) -> jax.Array:
    """`found`'s mask (`_top_k_rime`, `_top_k_xla`) of `[..., T]` scores among the entries `keep` allows, a
    row a row of theirs."""
    rows = (-1, scores.shape[-1])
    return found(scores.reshape(rows), keep.reshape(rows), top_k=top_k).reshape(scores.shape)


def _order_keys(scores, keep) -> jax.Array:
    """Each entry's order key: its score (at least fp32, `at_least_fp32`) as a signed integer of its width
    whose order is the scores' (IEEE totalOrder: a negative score's magnitude bits flipped, -0 taken as 0 and
    every NaN as one above every number), a forbidden entry's the least integer, below every score's."""
    wide = widened(scores)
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
    return ((above | (tied & (jnp.cumsum(tied, axis=-1, dtype=jnp.int32) <= quota))) & keep).astype(jnp.uint8)


def _top_k_rime(scores, keep, *, top_k: int) -> jax.Array:
    """`top_k_keys` of scores `[R, T]` on Rime's launch (`composites.top_k_mask`): the order keys
    `_order_keys` states of the scores at least fp32 formed in its walk, those `keep` forbids below every
    score, and its mask of the k-th largest a row, the ties at it lowest in index while the row's count
    lasts."""
    return composites.top_k_mask(widened(scores), keep, top_k=top_k,
                                 mask_output=True)


def compact_selected_entries(picked, scores, firsts, kept: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compact the at-most-`kept` entries where `picked` `[B, Q, M]` is True into `[B, Q, kept]`
    `(out_scores, out_valid, out_firsts)`, preserving ascending position order."""
    def local(picked_r, scores_r, firsts_r):
        batch, queries, _ = picked_r.shape
        order = jnp.where(picked_r, jnp.cumsum(picked_r, axis=-1, dtype=jnp.int32) - 1, kept)
        rows = jnp.arange(batch, dtype=jnp.int32)[:, None, None]
        lanes = jnp.arange(queries, dtype=jnp.int32)[None, :, None]
        out_scores = jnp.zeros((batch, queries, kept), scores_r.dtype).at[rows, lanes, order].set(
            scores_r, mode="drop")
        out_valid = jnp.zeros((batch, queries, kept), jnp.bool_).at[rows, lanes, order].set(
            picked_r, mode="drop")
        out_firsts = jnp.full((batch, queries, kept), -1, jnp.int32).at[rows, lanes, order].set(
            firsts_r, mode="drop")
        return out_scores, out_valid, out_firsts

    return rows_mapped(local, picked, scores, firsts)


def merge_top_k_windows(best_scores, best_valid, best_firsts, chunk_scores, chunk_valid, chunk_firsts,
                        kept: int, *, return_rejected: bool = False) -> tuple[jax.Array, ...]:
    """Merge running top-`kept` winners (in ascending window-index order) with a subsequent window chunk
    `[B, Q, C]` under exact IEEE totalOrder with lower-index tie-breaking (`top_k_chosen`); with
    `return_rejected=True`, also return the largest rejected valid score `[B, Q]` (`-inf` if none)."""
    all_scores = jnp.concatenate([best_scores, chunk_scores], axis=-1)
    all_valid = jnp.concatenate([best_valid, chunk_valid], axis=-1)
    all_firsts = jnp.concatenate([best_firsts, chunk_firsts], axis=-1)
    picked = top_k_chosen(all_scores, all_valid, kept) != 0
    out_scores, out_valid, out_firsts = compact_selected_entries(picked, all_scores, all_firsts, kept)
    if not return_rejected:
        return out_scores, out_valid, out_firsts
    rejected_max = jnp.max(
        jnp.where(all_valid & ~picked, all_scores, jnp.asarray(-jnp.inf, all_scores.dtype)), axis=-1)
    return out_scores, out_valid, out_firsts, rejected_max


def selected_bits(chosen, groups, own=None, documents=None) -> KeyBits:
    """Each query's keys packed as bits (`KeyBits`, `scaled_dot_product_attention`'s `key_runs`) from its
    selection `chosen` `[B, Q, T]` of a row's entries, `groups` `[B, K]` naming each key's entry (one entry a
    key, outside `[0, T)` none), and its own run `own` `[B, Q, 2]` where given: key k's bit its entry's
    choice, or within its own run. One pass of each word's 32 keys a query, read along the query's own row of
    the selection, then its words laid as Rime's attention launch reads them (`[W, Q]`, a query block's
    contiguous): no run list, sort or scatter between a selection and its kernel (`selected_runs`' round
    trip).
    `documents`, the queries' and keys' ids `([B, Q], [B, K])` where given, the call's own documents and
    validity (`KeyBits.documented`): a key's bit set for the queries of its id alone, a key of id 0 none's.
    Where its selector takes it (`SELECTED_BITS`: a GPU's), Rime's launch (`rime.packed_bits`); elsewhere
    XLA's (`_packed_xla`): either on each shard of the selection's rows and queries as they lie, the one map
    over them (`_packed_on_shards`). No gradient."""
    return KeyBits(jax.lax.stop_gradient(_packed_on_shards(_packed, chosen, groups, own, documents)),
                   documented=documents is not None)


def _packed(chosen, entry, own=None, documents=None):
    """A shard's words of its selection (`selected_bits`' operands as `_packed_xla` takes them): Rime's launch
    where its selector takes it at these operands (`SELECTED_BITS`), else XLA's."""
    case = LaunchCase(entries=bool(chosen.shape[-1]),
                      launch=composites.launch(composites.packed_bits, chosen, entry, own, documents))
    pack = composites.packed_bits if select(SELECTED_BITS, case).kernel == 'rime' else _packed_xla
    return pack(chosen, entry, own, documents)


def _packed_slots_xla(slots, count, documents: tuple[jax.Array, jax.Array]) -> jax.Array:
    """`rime.packed_slot_bits`' words in XLA's program, of the same operands: each query's distinct kept cache
    `slots` `[B, Q, K]` (first `count` `[B, Q]` live) filtered by `documents` `([B, Q], [B, keys])` packed
    directly into the keys' words `[B, ceil(keys / 32), Q]` `int32` (laid key ids', `_laid_keys`, the cache's
    with the word past them none set), preserving both batch and query sharding on Explicit meshes."""
    from dew.mesh import explicit_placement, spec_partitions
    from dew.nn.attention_masks import key_words

    _, _, kept = slots.shape
    keys = documents[1].shape[-1]
    words = key_words(keys)
    q_ids, k_ids = documents
    at = jnp.arange(kept, dtype=jnp.int32)[None, None, :]
    safe = jnp.clip(slots, 0, max(keys - 1, 0))
    placed = explicit_placement(jax.typeof(safe))
    parts = None if placed is None else spec_partitions(placed.spec, 3)
    row_spec = None if parts is None else P(*parts[1:])
    key_doc = jax.vmap(lambda ids, row_safe: ids.at[row_safe].get(out_sharding=row_spec))(k_ids, safe)
    live = ((at < count[..., None]) & (slots >= 0) & (slots < keys)
            & (key_doc == q_ids[..., None]) & (key_doc != 0))
    word_idx = jnp.where(live, safe // 32, words)
    bit = jnp.where(live, jax.lax.shift_left(jnp.uint32(1), (safe % 32).astype(jnp.uint32)), jnp.uint32(0))
    acc_sh = None if placed is None or parts is None else jax.sharding.NamedSharding(
        placed.mesh, P(parts[0], parts[1], None))
    zeros = (jnp.zeros((*word_idx.shape[:2], words), jnp.uint32) if acc_sh is None
             else jax.lax.broadcast_in_dim(jnp.zeros((), jnp.uint32), (*word_idx.shape[:2], words), (),
                                           out_sharding=acc_sh))
    packed = jax.vmap(
        jax.vmap(lambda acc, w_idx, b_val: acc.at[w_idx].add(b_val, mode="drop"), out_axes=1)
    )(zeros, word_idx, bit)
    return jax.lax.bitcast_convert_type(packed, jnp.int32)


def _shard_pack(pack_local: Callable, lead, operands: tuple,
                specs_of: Callable[[str | None, str | None], tuple]) -> jax.Array:
    """Shared row/query placement boundary for `[B, Q, ...] -> [B, W, Q]` selection packers (`selected_bits`
    and `selected_slot_bits`, row 19557): Auto axes via `manual_map`, Explicit axes directly, on the mesh
    the operands' types carry where no ambient mesh holds them (`typed_mesh`: a cached call's, row 19617)."""
    with typed_mesh(lead):
        if not automatic_axes():
            return pack_local(lead, *operands)
        batch, queries = rows_on_mesh(lead)
        specs = (P(batch, queries, None), *specs_of(batch, queries))
        return manual_map(pack_local, specs, P(batch, None, queries))(lead, *operands)


def selected_slot_bits(slots, count, documents: tuple[jax.Array, jax.Array]) -> KeyBits:
    """Pack compact kept cache `slots` `[B, Q, K]` (`count` `[B, Q]`) into `KeyBits` `[B, W, Q]` filtered by
    `documents` `([B, Q], [B, keys])` through `SELECTED_BITS` (Rime's `rime.packed_slot_bits`, else XLA's
    `_packed_slots_xla`) on each row/query shard without forming a `[B, Q, G]` selection mask: the keys'
    ids laid as the attention reads their words (`_laid_keys`, `key_words`), no pad of the words after;
    each query reads at most its `K` slots (`KeyBits.reads`)."""
    q_ids, k_ids = documents

    def local(s_l, c_l, q_l, k_l):
        case = LaunchCase(entries=bool(s_l.shape[-1]),
                          launch=composites.launch(composites.packed_slot_bits, s_l, c_l, (q_l, k_l)))
        rime = select(SELECTED_BITS, case).kernel == 'rime'
        return (composites.packed_slot_bits if rime else _packed_slots_xla)(s_l, c_l, (q_l, k_l))

    words = _shard_pack(
        local, slots, (count, q_ids, _laid_keys(k_ids, slots.shape[0], 0)),
        lambda batch, queries: (P(batch, queries), P(batch, queries), P(batch, None)),
    )
    return KeyBits(jax.lax.stop_gradient(words), documented=True, reads=slots.shape[-1])


def _laid_keys(values, rows: int, fill: int) -> jax.Array:
    """Each key's `values` `[B, K]` (or one row every row shares) as the words Rime's attention reads lay
    the keys (`key_words`: `32 W` of them, those past every key's `fill`), int32 `[rows, 32 W]`: its kernels
    take the words as written, no pad of them between."""
    from dew.nn.attention_masks import key_words

    keys = values.shape[-1]
    padded = jnp.pad(values.astype(jnp.int32), ((0, 0), (0, 32 * key_words(keys) - keys)),
                     constant_values=fill)
    return jnp.broadcast_to(padded, (rows, padded.shape[-1]))


def rows_mapped[R](local: Callable[..., R], *operands) -> R:
    """`local(*operands)`, a map of a call's rows each to a row of its own (every operand's leading axis and
    its results' its rows), on each shard of the rows (`_rows_held`), so each device's call holds its own
    rows alone."""
    return _rows_held(local, operands, 1)


def _rows_held[R](local: Callable[..., R], operands: Sequence[jax.Array], lead: int) -> R:
    """`local(*operands)` on each shard of the `lead` leading dimensions every operand holds alike (a top-k's
    every leading one, a selection's rows), one placement inside an active mesh and outside one (rows
    21505, 21519): the operands laid alike on the Explicit axes their types split those dimensions on, each
    split as the first operand splitting it splits it (`mesh.named_partitions`' `first`), every other
    dimension whole; then mapped over those and the Auto axes the residual stream's layout lays a call's
    rows and queries on (`sharding.placed_on_mesh`), every other active axis holding each shard's rows
    whole; no map where neither splits them."""
    # One row every row shares broadcast to the rows the others hold, so every operand splits alike.
    shape = tuple(max(x.shape[axis] for x in operands) for axis in range(lead))
    operands = [jnp.broadcast_to(x, (*shape, *x.shape[lead:])) for x in operands]
    names = tuple(f"dimension {axis}" for axis in range(lead))
    found = named_partitions([(x, (*names, *(None,) * (x.ndim - lead))) for x in operands], names, first=True)
    if found is not None and any(found[1]):
        laid = jax.sharding.NamedSharding(found[0], P(*found[1]))
        operands = [jax.sharding.reshard(x, laid) for x in operands]
    spec = placed_on_mesh(operands[0], (*RESIDUAL[:2], *(None,) * lead)[:lead])
    if not spec_axes(spec):
        return local(*operands)
    with typed_mesh(operands[0]):
        return on_shards(local, spec, operands)


def _packed_on_shards(pack: Callable, chosen, groups, own, documents):
    """`pack`'s words (`_packed`: Rime's launch or XLA's) of a selection (`selected_bits`' operands) on each
    shard of its rows and queries via `_shard_pack`."""
    rows = chosen.shape[0]
    ids = () if documents is None else (documents[0], _laid_keys(documents[1], rows, 0))
    operands = (_laid_keys(groups, rows, -1), *(() if own is None else (own,)), *ids)

    def local(chosen, entry, *rest):
        mine, ids = (None, rest) if own is None else (rest[0], rest[1:])
        return pack(chosen, entry, mine, ids or None)

    return _shard_pack(
        local, chosen, operands,
        lambda batch, queries: (
            P(batch, None),
            *(() if own is None else (P(batch, queries, None),)),
            *(() if documents is None else (P(batch, queries), P(batch, None))),
        ),
    )


def _packed_xla(chosen, entry, own=None, documents=None):
    """`rime.packed_bits`' words `[B, W, Q]` in XLA's program, of the same operands: a selection `chosen`
    `[B, Q, T]`, each laid key's entry `entry` `[B, 32 W]` (`_laid_keys`), the queries' own runs `own`
    `[B, Q, 2]` and their and the laid keys' ids `documents` `([B, Q], [B, 32 W])` where given."""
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
    specs, _ = _rime_specs(absorbed.shape)
    local_absorbed, local_latent = shard_shapes((absorbed, latent), (specs[0], specs[2]))
    batch, length, heads, rank = local_absorbed.shape
    dtypes = tuple(jnp.dtype(x.dtype) for x in (absorbed, query_rot, latent, rot))
    case = SparseCase(heads, rank, query_rot.shape[-1], indices.shape[-1], dtypes, batch * length,
                      batch * local_latent.shape[1], scale, precision)
    if select(SPARSE, case).kernel == 'rime':
        context = rime_context(scale, precision, block)(absorbed, query_rot, latent, rot, indices)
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
    (`RIME_SPARSE_SUPPORTS`)."""

    heads: int
    rank: int
    rope: int
    top_k: int
    dtypes: tuple[jnp.dtype, ...]
    rows: int
    pool_keys: int
    scale: float
    precision: jax.lax.PrecisionLike = None


def _rime_declined(case: SparseCase, sm: str) -> str | None:
    """Why Rime's plan declines `case`'s selection on `sm` (`attention_rime.decode_declined`): a row a query
    over its `top_k` selected latents and rope heads as one-key pages of one key head (`_rime_forward`); None
    where it admits it."""
    from dew.nn import attention_rime
    from dew.nn.attention import products_precision

    return attention_rime.decode_declined(
        sm, case.rows, 1, case.top_k, case.heads, 1, case.rank + case.rope, case.rank,
        jnp.dtype(case.dtypes[0]).name, 1, value_dtype=jnp.dtype(case.dtypes[0]).name, softcap=False,
        sinks=False, spans=False, in_key=True,
        precision=products_precision(case.dtypes[0], case.precision))



RIME_SPARSE_SUPPORTS: tuple[Requirement[SparseCase], ...] = (
    Requirement('dtype',
                lambda case: len(set(case.dtypes)) == 1 and case.dtypes[0] in (jnp.bfloat16, jnp.float16),
                lambda case: f"Rime's decode reads matching 16-bit operands, not {case.dtypes}",
                row=INHERENT),
    Requirement('precision', lambda case: exact_products(case.precision, case.dtypes[0]),
                lambda case: f"Rime's decode runs exact 16-bit products, not {case.precision}",
                row=INHERENT),
)
"""What Rime's decode needs to read a selection (`rime_context`), its plan's admission beside them."""


def _sparse_preferred(case: SparseCase) -> str:
    """Rime's decode over the selected latents on a GPU, the blocked XLA path elsewhere."""
    return 'rime' if backend() == 'gpu' else 'xla'


SPARSE: Op[SparseCase] = Op(Choice.SPARSE_ATTENTION, (
    rows_dispatch.rime_kernel(RIME_SPARSE_SUPPORTS, _rime_declined, "sparse decode"),
    Kernel('xla', (), generic=True, portable=True),
), _sparse_preferred)
"""The sparse latent attention's selector: on a GPU Rime's decode reads each query's selected latents
through its table (`rime_context`), where its requirements and plan hold (`RIME_SPARSE_SUPPORTS`); else the
blocked XLA path (`blocked_context`), which gathers them."""


def _rime_specs(shape: tuple[int, ...]) -> tuple[tuple[P, ...], P]:
    """The per-shard specs (`manual_map`) for `_rime_forward`'s operands
    `(absorbed, query_rot, latent, rot, indices)` and output: queries and output by `HEADS` (batch, length,
    heads), `latent` and `rot` by batch (each shard attends its local queries against the full sequence of
    its local batch rows), and `indices` by batch and length."""
    queries = logical_spec(HEADS, shape)
    rows, length_axis, _ = (*queries, None, None, None)[:3]
    return (queries, queries, P(rows), P(rows), P(rows, length_axis)), queries


def _rime_forward(absorbed, query_rot, latent, rot, indices, *, scale: float, precision):
    """`rime_context`'s value: a row a query, over its selection's latents as one-key pages of the pool of
    every local row's latents and rope heads side by side (`[1, b * T, 1, r + p]`, its values the latents'
    `r` columns), which Rime's decode reads through the table of its selection's slots
    (`attention_rime.decode`), the slots that name a key first, in order, and its lengths spanning them; a
    query naming none reads its first slot, an output nothing reads. Its content and rope products are one
    product of the query and key each laid side by side, in the latents' dtype. Sharded per device over
    batch, length and head axes (`_rime_specs`), never gathering the global batch."""
    from dew.nn import attention_rime

    def local(local_absorbed, local_query_rot, local_latent, local_rot, local_indices):
        batch, length, heads, rank = local_absorbed.shape
        keys = local_latent.shape[1]
        dtype = local_latent.dtype
        query = jnp.concatenate([local_absorbed.astype(dtype), local_query_rot.astype(dtype)], axis=-1)
        laid = jnp.concatenate([local_latent, local_rot.astype(dtype)], axis=-1)
        named = local_indices >= 0
        taken = jnp.take_along_axis(local_indices, jnp.argsort(~named, axis=-1, stable=True), axis=-1)
        table = (jnp.maximum(taken, 0) + keys * jnp.arange(batch)[:, None, None]).astype(jnp.int32)
        lengths = jnp.maximum(jnp.sum(named, axis=-1), 1).reshape(-1)
        cache = composites.DecodeCache(laid.reshape(1, batch * keys, 1, -1),
                                       table=table.reshape(batch * length, -1), value_dim=rank)
        spans = key_spans(1, local_indices.shape[-1], batch * length, lengths=lengths)
        out = attention_rime.decode(query.reshape(batch * length, 1, heads, -1), cache, spans, scale=scale,
                                    precision=precision)
        return out.reshape(batch, length, heads, rank)

    in_specs, out_spec = _rime_specs(absorbed.shape)
    explicit = explicit_placement(jax.typeof(absorbed))
    # Its operands placed as the map's specs by the map (`manual_map`), its output restored to the call's.
    out = manual_map(local, in_specs, out_spec)(absorbed, query_rot, latent, rot, indices)
    if explicit is not None and explicit.spec != out_spec:
        out = jax.sharding.reshard(out, explicit)
    return out, ()


@functools.cache
def rime_context(scale: float, precision, block: int) -> Callable:
    """`blocked_context`'s heads' context under `scale`, its value Rime's decode over the selected latents
    (`_rime_forward`), its derivatives at every order the blocked XLA path's at `precision` and `block`
    (`bind`'s stated reverse): reverse mode its pullback, forward mode and the orders above the first its
    tangent; a selection takes none."""
    portable = functools.partial(blocked_context, scale=scale, precision=precision, block=block)
    forward = functools.partial(_rime_forward, scale=scale, precision=precision)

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
    (`dew.nn.block_sparse.msa_candidates`)."""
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
    # Each query's runs its own: its queries named beside its rows, so a split of both stays as it lies.
    by_query = ("rows", "queries")
    return row_shards(functools.partial(_row_runs, causal=causal), *held,
                      sides=(by_query, ("rows", None), by_query, by_query)[:len(held)], out=by_query)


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
    """`selected_attention`'s one call of the attention's indexed form (`indexed_call`): its query, keys and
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
    reads its group's keys), out `[B, Q, R * h, Dv]`, through the attention launch's indexed form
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
