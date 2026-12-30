"""Attention over a sequence the mesh splits: a kernel run on each shard's rows and heads
(`on_attention_shards`), the heads exchanged all-to-all (`exchanged_heads_attention`) or the keys gathered
(`gathered_keys_attention`), as `sequence_parallel_attention` chooses, causal rows striped so each
shard does equal work (`stripe`).
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Protocol, Self, runtime_checkable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew.mesh import (
    SEQUENCE_AXIS,
    LayoutRefused,
    explicit_placement,
    kept_axes,
    logical_spec,
    mesh_axes,
    sequence_whole,
    spec_partitions,
    with_partitions,
)

from .attention_masks import KeyBits, repeat_kv_heads, structural_mask
from .sharding import HEADS, KV_HEADS, SCORES, manual_map


def pad_rows(x, rows: int):
    """`x` with `rows` zero rows appended on its sequence axis, [B, S, H, D]."""
    return x if rows == 0 else jnp.pad(x, ((0, 0), (0, rows), (0, 0), (0, 0)))


def stripe(x, shards: int, axis: int = 1, *, inverse: bool = False):
    """Pair early and late queries to balance causal work across sequence shards.

    For two shards [0..7] becomes [0, 1, 6, 7, 2, 3, 4, 5]. With odd
    rows per shard each pair has one more early row. An indivisible
    dimension stays whole (`logical_spec`), so there is no work to move.
    The same split puts results back in token order with `inverse`.
    """
    axis %= x.ndim
    width, unsplit = divmod(x.shape[axis], shards)
    late = width // 2
    if unsplit or not late:
        return x
    early = width - late
    prefix, suffix = x.shape[:axis], x.shape[axis + 1:]
    if inverse:
        pairs = x.reshape(*prefix, shards, width, *suffix)
        first, last = jnp.split(pairs, [early], axis=axis + 1)
        return jnp.concatenate((first.reshape(*prefix, shards * early, *suffix),
                                jnp.flip(last, axis).reshape(*prefix, shards * late, *suffix)), axis=axis)
    first, last = jnp.split(x, [shards * early], axis=axis)
    first = first.reshape(*prefix, shards, early, *suffix)
    last = last.reshape(*prefix, shards, late, *suffix)
    return jnp.concatenate((first, jnp.flip(last, axis)), axis=axis + 1).reshape(x.shape)


def sequence_parallel_attention(kernel, query, key, value, shards: int, *, causal,
                                sliding_window, mask, bias, sinks, key_value_seq_lengths=None,
                                dropout_rate=0.0, dropout_seed=None, visibility=None):
    """Run `kernel` over a sequence the mesh's sequence axis splits.

    `exchanged_heads_attention` (Ulysses) takes a call whose query heads divide
    by tensor times sequence and whose lengths divide by the shard count;
    `gathered_keys_attention` takes any head count and length. Where both run,
    a causal, windowed or masked call takes the all-to-all: its kernel sees
    whole sequences and skips masked blocks, while the gather's striped
    explicit mask is a dense bias no kernel skips (2.0 to 4.0 times the
    all-to-all's time for causal GQA at 4k to 64k tokens on two RTX 3090s,
    docs/guides/multi-node.md), and it never sends more bytes. A call with no
    mask takes the exchange that sends fewer (`all_to_all_moves_less`).
    A dropping call drops what one device would in either (`attention_rime.DropPlaces`).
    `visibility`, the per-token ids a single device's kernel reads (documents, block and image groups, key
    validity, runs, places, slots, key starts), either exchange takes where `visibility_refused` names no
    reason: the all-to-all whole beside whole sequences, the gather its key-side ids whole beside the
    gathered keys and each striped query reading them at its slot; no dense mask is built.
    """
    check_rows(query.shape, {**(visibility or {}), "key_value_seq_lengths": key_value_seq_lengths})
    masked = causal or sliding_window is not None or mask is not None or bool(visibility)
    slotted = causal or sliding_window is not None
    if visibility and (reason := visibility_refused(query, key, shards, visibility, slotted=slotted)):
        raise LayoutRefused(f"{reason}, so its caller takes the visibility as a mask "
                            "(`dew.nn.attention._sequence_sharded`)")
    run = exchanged_heads_attention if exchanges_heads(query, key, shards, masked=masked) else (
        gathered_keys_attention)
    return run(kernel, query, key, value, shards, causal=causal, sliding_window=sliding_window, mask=mask,
               bias=bias, sinks=sinks, key_value_seq_lengths=key_value_seq_lengths, dropout_rate=dropout_rate,
               dropout_seed=dropout_seed, visibility=visibility)


CROSS_GATHERED = ("a cross call's queries hold no slots among its keys, which the gather's striped queries "
                  "read their ids at")
"""Why the gather takes no visibility ids for a call whose queries are not its keys (`visibility_refused`)."""

ALIGNED_GATHERED = ("a cross call's documents align each query to its document's last keys, a place the "
                    "gather's slots, the striped indices, do not hold unless the call gives its own")
"""Why the gather takes no `CrossDocuments` without the call's own `query_slots` (`visibility_refused`): equal
lengths need not belong to one sequence."""


def visibility_refused(query, key, shards: int, visibility: dict | None = None, *,
                       slotted: bool = True) -> str | None:
    """Why the sequence exchange takes this call's per-token `visibility` ids as a mask, or None where it
    passes them through: the one predicate both the exchange (`sequence_parallel_attention`) and its caller
    (`dew.nn.attention._sequence_sharded`) read. The all-to-all takes every call it exchanges
    (`exchanges_heads`). The gather takes a call whose striped queries read nothing at a slot of theirs
    among the keys, `slotted` (its causality or window) and every id read there (`SLOTTED`) none: each
    query's runs and documents its own, the keys' whole (a later pass's two sources,
    `dew.nn.mixers.pass_keys`). A call slotted so takes them where its queries are its keys, each reading
    the key-side ids at its slot (`CROSS_GATHERED` otherwise), its documents one sequence's or slotted by
    the call (`ALIGNED_GATHERED` otherwise)."""
    from dew.nn.documents import CrossDocuments

    visibility = visibility or {}
    if exchanges_heads(query, key, shards, masked=True):
        return None
    if not slotted and SLOTTED.isdisjoint(visibility):
        return None
    if query.shape[-3] != key.shape[-3]:
        return CROSS_GATHERED
    if isinstance(visibility.get("segment_ids"), CrossDocuments) and visibility.get("query_slots") is None:
        return ALIGNED_GATHERED
    return None


SLOTTED = frozenset({"block_groups", "image_groups", "places", "query_slots"})
"""The visibility ids a query reads at its own slot among the keys (its block, its image, its place, the
slot itself), which the gather's striped queries hold only where they are the keys (`visibility_refused`)."""


BATCHED_RANKS = {"key_value_seq_lengths": 1, "key_value_seq_starts": 1, "key_runs": 4}
"""Each visibility id's rank where it holds a row apiece, its rows leading: `[B]` lengths and starts,
`[B, Q, R, 2]` runs,
every other id `[B, S]`, `[B, Q]` or `[B, K]` (2); one of another rank is shared by every row (a `[K]`
validity, `[Q, R, 2]` runs), as `dew.nn.attention_masks.key_spans` reads them. A key validity may hold
each query head's own too, `[B, H, K]` (`_batched_rank`)."""


def _batched_rank(name: str, held) -> int:
    """The rank at which visibility id `name`'s value `held` holds a row apiece (`BATCHED_RANKS`): packed
    keys' bits (`KeyBits`) their words' `[B, W, Q]`, which a shared run list's rank shares; a key validity
    of each query head's own its `[B, H, K]`."""
    return 3 if isinstance(held, KeyBits) or _per_head(name, held) else BATCHED_RANKS.get(name, 2)


PER_HEAD = frozenset({"key_valid", "key_ids"})
"""The key-side ids a call may give each query head's own of, `[B, H, K]`: its keys' validity, and the key
documents a kernel reads them as (`dew.nn.attention_tpu`'s)."""


def _per_head(name: str, held) -> bool:
    """Whether visibility id `name`'s `held` is a key-side id of each query head's own, `[B, H, K]`."""
    return name in PER_HEAD and jnp.ndim(held) == 3


def visibility_axes(name: str, held):
    """The logical axes a map over attention's rows splits visibility id `name`'s `held` on
    (`on_attention_shards`, `query_split`), a tree of `held`'s own, each leaf's as `_id_entries` reads it:
    its rows where the leaf holds a row apiece at the id's batched rank (`_batched_rank`), a key-side id's
    query heads where it holds each one's own, every other axis whole; and every axis of a leaf every row
    shares whole (a `[K]` validity, `[K]` key places beside `[B, Q]` query places, `[Q, R, 2]` runs)."""
    rank = _batched_rank(name, held)

    def axes(leaf) -> tuple[str | None, ...]:
        ndim = jnp.ndim(leaf)
        if ndim != rank:
            return (None,) * ndim
        heads = ("activation_heads",) if _per_head(name, leaf) else ()
        return ("activation_batch", *heads, *(None,) * (ndim - 1 - len(heads)))

    return jax.tree.map(axes, held)


def whole_sequence_operands(query, key, value, mask, bias, prologues: tuple, **ids) -> tuple:
    """A call of whole sequences' operands (`dew.nn.sharding.sequence_shards` 1), `query`, `key`, `value`,
    `mask`, `bias`, its queries' and keys' `prologues` (two `hooks.Hook`s or None, whose sides a route
    taking none applies beside them) and its visibility `ids` in their order, as an Explicit mesh may have
    typed them: the sequence axis off each (`mesh.sequence_whole`); where queries' and keys' positions share
    an axis besides, which their logits would hold twice, that axis off the keys' alone, each device still
    taking its own queries' rows over every axis they split; then every operand read beside their positions
    placed exactly as they lie (`_placed_dimensions`): the values' positions as the keys', a dense mask or
    bias as the logits, each prologue's sides' positions as its operand's (`_sides_aligned`), a compact
    bias's terms by its own statement of their positions (`PlacedBias`), and every id as the queries lie
    (`_id_placed`): its rows and query heads as theirs, a query side's positions as theirs (`query_axes`: runs
    of keys, query slots and places, a cross call's query documents, packed bits' words), every other
    dimension whole; so the spans its ids build lie as its logits do (`attention_masks.spans`)."""
    # The ids as a tuple in their order (a dict's tree is rebuilt in its keys' sorted order).
    names = tuple(ids)
    query, key, value, mask, bias, prologues, held = sequence_whole(
        (query, key, value, mask, bias, prologues, tuple(ids.values())))
    queries = _token_entry(query)
    keys = _without(_token_entry(key), lambda axis: axis not in mesh_axes(queries))
    key, value = (_placed_dimensions(each, {1: keys}) for each in (key, value))
    mask, bias = (_logits_aligned(each, queries, keys) for each in (mask, bias))
    prologues = (_sides_aligned(prologues[0], queries), _sides_aligned(prologues[1], keys))
    held = tuple(
        each if each is None else jax.tree.map(
            functools.partial(_id_placed, query, name, _batched_rank(name, each)), each,
            query_axes(name, each))
        for name, each in zip(names, held, strict=True))
    return query, key, value, mask, bias, prologues, *held


def query_axes(name: str, ids):
    """A tree of `ids`' leaves (visibility id `name`'s), each its dimension holding the queries' positions,
    None for a key side's or one every query shares: a cross call's query documents and query places
    (`CrossDocuments`, a pair), packed keys' bits' words (`KeyBits`, `[B, W, Q]`), runs of keys (`[B, Q, R,
    2]` or every row's `[Q, R, 2]`; `[R, 2]` every query's) and query slots, each its queries last but runs'
    third from last. A self call's documents and places, read at queries and keys alike, are its keys'. The
    one reading of which side an id lies on, which the gather's striped queries (`_striped_visibility`) and a
    call of whole sequences' placement (`whole_sequence_operands`) both take."""
    from dew.nn.documents import CrossDocuments

    if ((name == "segment_ids" and isinstance(ids, CrossDocuments))
            or (name == "places" and isinstance(ids, tuple))):
        return jax.tree.unflatten(jax.tree.structure(ids), [-1, None])
    if isinstance(ids, KeyBits):
        return jax.tree.unflatten(jax.tree.structure(ids), [-1])
    if name == "key_runs":
        return -3 if jnp.ndim(ids) >= 3 else None
    return -1 if name == "query_slots" else jax.tree.map(lambda _: None, ids)


def _sides_aligned(hook, positions):
    """A prologue `hook` (`hooks.Hook`, or None) with its sides' positions (their `queries` or `keys`
    dimension, `Side.axes`: a rotation's angles name its operand's tokens `queries`, whichever it rotates)
    placed as its operand's lie (`positions`, their partition entry; `_placed_dimensions`)."""
    if hook is None:
        return None

    def aligned(side):
        named = {index: positions for index, axis in enumerate(side.axes) if axis in ("queries", "keys")}
        return dataclasses.replace(side, value=_placed_dimensions(side.value, named))

    return dataclasses.replace(hook, sides=tuple(aligned(side) for side in hook.sides))


def _repartitioned(x, edit):
    """`x` resharded to `edit` of its Explicit placement's partitions, one per dimension; itself where it is
    placed on no Explicit mesh (a value a jit closes over, a mask of another form) or `edit` keeps them."""
    placed = explicit_placement(jax.typeof(x)) if isinstance(x, jax.Array) else None
    if placed is None:
        return x
    entries = tuple(spec_partitions(placed.spec, x.ndim))
    edited = tuple(edit(entries))
    if edited == entries:
        return x
    placement = jax.sharding.NamedSharding(placed.mesh, with_partitions(placed.spec, edited))
    return jax.sharding.reshard(x, placement)


def _without(entry, keep):
    """Partition `entry` with only the mesh axes `keep` holds (`mesh.kept_axes`)."""
    return kept_axes(P(entry), keep).partitions[0]


def _token_entry(x):
    """The partition entry an Explicit placement places `x`'s positions `[B, S, ...]` on, None off one."""
    placed = explicit_placement(jax.typeof(x)) if isinstance(x, jax.Array) else None
    return None if placed is None else spec_partitions(placed.spec, x.ndim)[1]


type Placing = Callable[[jax.Array, int], jax.Array]
"""`(x, dimension) -> x` with `x`'s `dimension` placed as the queries' or the keys' positions lie
(`_logits_aligned`'s, `_placed_dimensions`)."""


@runtime_checkable
class PlacedBias(Protocol):
    """A compact bias that states its own terms' positions (`dew.nn.attention.SeparableBias`, `BandBias`,
    `dew.nn.attention_terms.RelativeTerms`): itself with its queries' positions placed by `queries` and its
    keys' by `keys`, every other placement as it was (`whole_sequence_operands`), before any route writes it
    out or launches it. A capability apart from the form a route takes it in (`RouteBias`)."""

    def placed(self, queries: Placing, keys: Placing) -> Self: ...


def _placed_dimensions(x, placements: dict):
    """`x` with each dimension `placements` names placed on its partition entry, as the positions it holds
    lie (a dimension of one, a broadcast, whole: JAX's broadcasting reads no placement of it), every other
    dimension as it was less the mesh axes those take, in one reshard (`_repartitioned`)."""
    return _repartitioned(x, lambda entries: _entries_placed(entries, x.shape, placements))


def _entries_placed(entries: tuple, shape: tuple[int, ...], placements: dict) -> tuple:
    """`entries`, an array of `shape`'s partitions, with each dimension `placements` names on its entry (a
    dimension of one whole) and every other less the mesh axes those take: one mesh axis on one dimension,
    the one rule each placement of positions takes (`_placed_dimensions`)."""
    named = {dimension % len(entries): entry for dimension, entry in placements.items()}
    placed = {index: entry if shape[index] != 1 else None for index, entry in named.items()}
    taken = {axis for entry in placed.values() for axis in mesh_axes(entry)}
    return tuple(placed[index] if index in placed else _without(entry, lambda axis: axis not in taken)
                 for index, entry in enumerate(entries))


def _logits_aligned(x, queries, keys):
    """A mask or bias read beside the logits `[..., Q, K]` placed as they lie: a compact bias by its own terms
    (`PlacedBias`, each term placed on its own dimension); a dense one, broadcast to the logits (a scalar,
    `[K]`, `[Q, K]` and on), with its queries' positions, where it holds them, placed as the queries' lie
    (`queries`, their partition entry) and its keys' as the keys' (`keys`), in one reshard; any other form as
    it is."""
    if isinstance(x, PlacedBias):
        return x.placed(lambda term, dimension: _placed_dimensions(term, {dimension: queries}),
                        lambda term, dimension: _placed_dimensions(term, {dimension: keys}))
    if not isinstance(x, jax.Array) or x.ndim == 0:
        return x
    return _placed_dimensions(x, {-1: keys} if x.ndim == 1 else {-2: queries, -1: keys})


def _id_placed(query, name: str, rank: int, leaf, along: int | None):
    """Visibility id `name`'s array `leaf`, of batched `rank` (`_batched_rank`), placed as the queries
    `query` `[B, Q, H, D]` lie, in one reshard: its rows and query heads as theirs (`_id_entries`), its
    queries' positions (`along`, `query_axes`'; none of a key side's) as theirs (a dimension of one whole),
    every other dimension whole (a `[K]` validity's one, a `[B, H, K]` validity's keys, a run list's runs,
    packed bits' words). One placement for every id, the queries' own: an id whose rows lay on another axis
    (a group table split along data and tensor beside queries split along data, their positions along
    tensor) placed so would build spans whose rows and queries took one axis twice. Itself where the
    queries lie on no Explicit mesh."""
    placed = explicit_placement(jax.typeof(query))
    if placed is None or not isinstance(leaf, jax.Array):
        return leaf
    rows, positions, heads, _ = spec_partitions(placed.spec, query.ndim)
    entries = _id_entries(name, rank, leaf, query.shape, rows=rows, heads=heads)
    if along is not None and leaf.shape[along] != 1:
        entries[along % leaf.ndim] = positions
    return _repartitioned(leaf, lambda _: tuple(entries))


def _row_leading(rank: int, leaf, rows: int) -> bool:
    """Whether a visibility id's array `leaf` leads with the batch's `rows`: the id's batched `rank`
    (`_batched_rank`) and their count, never a shared id's length that equals it."""
    return jnp.ndim(leaf) == rank and leaf.shape[0] == rows


def _id_entries(name: str, rank: int, leaf, shape: tuple[int, ...], *, rows, heads) -> list:
    """The spec entries of a leaf of visibility id `name`, of batched `rank` (`_batched_rank`), beside a
    call's queries of `shape` `[B, Q, H, D]`: its rows split `rows` where it leads with the call's
    (`_row_leading`), a key validity of each query head's own (`[B, H, K]`) its heads split `heads` where it
    holds every query head, any other axis whole."""
    entries = [None] * jnp.ndim(leaf)
    if _row_leading(rank, leaf, shape[0]):
        entries[0] = rows
    if _per_head(name, leaf) and leaf.shape[1] == shape[2]:
        entries[1] = heads
    return entries


def check_rows(shape: tuple[int, ...], ids: dict) -> None:
    """Refuse each of a call's row-scoped `ids` (visibility ids and key lengths, by name) at its batched rank
    (`BATCHED_RANKS`) whose leading length is neither one nor the batch's rows, and a key-side id of each
    query head's own whose heads are neither one nor the call's, its queries of `shape` `[B, Q, H, D]`:
    whole beside a map's split rows or heads, or folded into a mask, each shard would read another's (e.g.
    `[2, Q, R, 2]` runs or two rows' documents or lengths beside four, two heads' validity beside four).
    Once, before any route, fold or split (`dew.nn.attention`'s call), and where an exchange is called
    itself (`sequence_parallel_attention`)."""
    rows, heads = shape[0], shape[2]
    for name, held in ids.items():
        rank = _batched_rank(name, held)
        for leaf in jax.tree.leaves(held):
            if jnp.ndim(leaf) == rank and leaf.shape[0] not in (1, rows):
                raise ValueError(f"{name} of shape {leaf.shape} leads with {leaf.shape[0]} rows beside the "
                                 f"call's {rows}")
            if _per_head(name, leaf) and leaf.shape[1] not in (1, heads):
                raise ValueError(f"{name} of shape {leaf.shape} holds {leaf.shape[1]} heads beside the "
                                 f"call's {heads} query heads")


def _striped_visibility(visibility: dict, shards: int, queries, shape: tuple[int, ...]) -> dict:
    """A self call's per-token ids as the gather's striped queries of `shape` read them, each with its split:
    a query side (`query_axes`) striped (`stripe`) and split as the queries' sequence (`queries`' spec), a
    key side whole, a row's split as the queries' rows and a head's as their heads (`_id_entries`); a self
    call's documents and places their query's and key's apart (`CrossDocuments`, a pair); and each query's
    slot, its global place, `query_slots` (a cached call's own slots striped, else the striped indices), so
    Rime's walk reads the key-side ids at it and ends causality there."""
    from dew.nn.documents import CrossDocuments

    rows, length = shape[0], shape[1]
    apart = dict(visibility)
    if (documents := apart.get("segment_ids")) is not None and not isinstance(documents, CrossDocuments):
        apart["segment_ids"] = CrossDocuments(documents, documents)
    if (places := apart.get("places")) is not None and not isinstance(places, tuple):
        apart["places"] = (places, places)
    slots = apart.get("query_slots")
    apart["query_slots"] = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32) if slots is None else slots,
                                            (rows, length))

    def striped(name: str, rank: int, leaf, along: int | None):
        """`leaf` striped along its queries' axis `along` (none of a key side's), and its spec: its rows and
        heads as the queries' (`_id_entries`), its queries' axis as theirs."""
        entries = _id_entries(name, rank, leaf, shape, rows=_entry(queries, 0), heads=_entry(queries, 2))
        if along is None:
            return leaf, P(*entries)
        if leaf.shape[along % jnp.ndim(leaf)] == length:
            entries[along % jnp.ndim(leaf)] = _entry(queries, 1)
        return stripe(leaf, shards, axis=along), P(*entries)

    out = {}
    for name, ids in apart.items():
        rank = _batched_rank(name, ids)
        pairs = jax.tree.map(lambda leaf, along, name=name, rank=rank: striped(name, rank, leaf, along),
                             ids, query_axes(name, ids))
        structure = jax.tree.structure(ids)
        flat = structure.flatten_up_to(pairs)
        out[name] = (structure.unflatten([leaf for leaf, _ in flat]),
                     structure.unflatten([spec for _, spec in flat]))
    return out


def exchanges_heads(query, key, shards: int, *, masked: bool) -> bool:
    """Whether `sequence_parallel_attention` takes the all-to-all (`exchanged_heads_attention`) for a call
    of these query and key shapes over `shards` sequence shards: its query heads divide by tensor times
    sequence and its lengths by the shards, and it is `masked` (causal, windowed, or reading a mask or
    visibility ids) or the exchange sends fewer bytes (`all_to_all_moves_less`)."""
    tensor = tensor_shards(query)
    heads, kv_heads = query.shape[-2], key.shape[-2]
    exchangeable = (heads % (tensor * shards) == 0
                    and query.shape[-3] % shards == 0 and key.shape[-3] % shards == 0)
    return exchangeable and (masked or all_to_all_moves_less(heads, kv_heads, tensor, shards))


def all_to_all_moves_less(heads: int, kv_heads: int, tensor: int, shards: int) -> bool:
    """Whether Ulysses sends fewer bytes per device than gathering the keys,
    for a call with no mask.

    Counted per device, per batch row, in units of S * D * (n - 1) / n for
    a sequence of S rows, head width D and n = `shards`, over one tensor
    shard's heads: H = heads / tensor, K = the key heads it holds.

    The all-to-all sends (n - 1) / n of four local blocks of S / n rows:
    the query and the output at H heads, the key and the value at K', the
    key heads repeated out to lcm(kv_heads, tensor * n) over tensor. That
    is 2 (H + K') / n.

    The gather receives the (n - 1) / n of the whole keys and values it
    does not hold, 2 K, the key heads repeated out to lcm(kv_heads, tensor)
    over tensor. A causal, windowed or masked call also stripes its S / n
    query rows and unstripes its output rows, which adds 2 H / n, so for
    such a call the all-to-all never sends more: K' / n is at most K.

    At H = 32, K = 8, n = 2 with one tensor shard, in those units the
    all-to-all sends 40, the gather 16: grouped-query attention with no mask
    gathers. The gather wins ties, as the path that takes every shape.
    Mask and bias blocks are left out; both paths carry them.
    """
    local_heads = heads // tensor
    repeated = math.lcm(kv_heads, tensor * shards) // tensor
    gathered = math.lcm(kv_heads, tensor) // tensor
    return 2 * (local_heads + repeated) / shards < 2 * gathered


def _entry(spec: P, dimension: int):
    """What `spec` names for `dimension`: a spec leaves off trailing whole ones."""
    return spec[dimension] if dimension < len(spec) else None


def tensor_shards(query) -> int:
    """How many ways the mesh's tensor axes split the query heads."""
    return _splits(query, 2)


def _splits(query, dimension: int) -> int:
    """How many ways the mesh's axes split the query's `dimension` (its rows' 0, its heads' 2)."""
    mesh = jax.sharding.get_abstract_mesh()
    return math.prod(mesh.shape[axis]
                     for axis in mesh_axes(_entry(logical_spec(HEADS, query.shape), dimension)))


def shard_heads(query) -> int:
    """The query heads one shard holds (`tensor_shards`)."""
    return query.shape[-2] // tensor_shards(query)


def row_shards(query) -> int:
    """How many ways the mesh's batch axes split the query rows, as `on_attention_shards` splits them."""
    return _splits(query, 0)


def launched(query, key) -> tuple[int, int, int]:
    """The rows, query heads and key heads one shard's launch takes (`on_attention_shards`): its rows and
    query heads the mesh's split of the call's, its key heads those its query heads read
    (`split_with_queries`)."""
    split = tensor_shards(query)
    return (math.prod(query.shape[:-3]) // row_shards(query), query.shape[-2] // split,
            math.lcm(key.shape[-2], split) // split)


def split_with_queries(key, value, split: int):
    """`key` and `value` with their heads repeated to the least common multiple
    of their count and `split`, the ways the mesh splits the query heads, so
    each shard holds the key heads its query heads read."""
    heads = math.lcm(key.shape[-2], split)
    return repeat_kv_heads(key, heads), repeat_kv_heads(value, heads)


def on_attention_shards(local, query, key, value, *, coordinates: bool = False, **extras):
    """`local(query, key, value, **extras)` on each shard's rows and heads
    (`manual_map`). The key heads a shard reads are the ones its key shard holds,
    at their offset in that shard, where the key heads' split begins with the query
    heads' split; a key-head split that does not is set aside, and the key heads are
    held whole on every shard. Where the tensor axes split the query heads more ways
    than the key heads, each shard takes its share of the repeats `split_with_queries`
    makes, so the key heads' gradient is one sum across the shards in the map's
    transpose. Whole off a mesh, or inside a map that already holds every axis manual
    (the sequence exchanges), where the tensor axes split nothing. A Pallas kernel has
    no partitioning rule, and jax's cuDNN attention partitions through
    `custom_partitioning`, whose lowering on several devices names the partitioner by
    a process address (`str(id(...))` in its backend config), which the persistent
    cache key keeps, so every fresh process would compile again; under a fully manual
    map jax lowers neither. `extras` maps each further argument to its array, or None,
    and the logical axes it splits on: a dimension named for the rows or the query heads splits as the
    query's own rows or heads do (`query_split`), whatever the rules give that name alone, so a shard's
    coordinates are its own rows' and heads' where axes contend for them.
    With `coordinates`, `local` also takes `global_rows` and `global_heads`, the shard's global batch rows
    and query heads from the query's own split, so a draw keyed on them is the same whatever the rules give
    the rows and heads alone.
    """
    given = {name: pair for name, pair in extras.items() if pair[0] is not None}
    queries, keys = logical_spec(HEADS, query.shape), logical_spec(KV_HEADS, key.shape)
    query_axes, key_axes = mesh_axes(_entry(queries, 2)), mesh_axes(_entry(keys, 2))
    row_axes = mesh_axes(_entry(queries, 0))
    if key_axes and query_axes[: len(key_axes)] != key_axes:
        keys, key_axes = P(*keys[:2]), ()
    split, kv_heads = tensor_shards(query), key.shape[-2]
    heads = math.lcm(kv_heads, split)
    share, copies = heads // split, heads // kv_heads
    names = tuple(given)

    def shard_start(axes, extent):
        # Where a shard's extent begins along the mesh axes that split it (0 where no axis does).
        return jax.lax.axis_index(axes) * extent if axes else 0

    def shard(query, key, value, *arrays):
        if copies > 1 or key.shape[-2] != share:
            # This shard's share of the repeated key heads (head n is key head n // copies), read from the key
            # heads it holds, which begin at its own key shard's offset.
            read = (jax.lax.axis_index(query_axes) * share + jnp.arange(share)) // copies
            if key_axes:
                read = read - jax.lax.axis_index(key_axes) * key.shape[-2]
            key, value = (jnp.take(array, read, axis=-2) for array in (key, value))
        arguments = dict(zip(names, arrays, strict=True))
        if coordinates:
            rows_at = shard_start(row_axes, query.shape[0])
            arguments["global_rows"] = rows_at + jnp.arange(query.shape[0], dtype=jnp.int32)
            heads_at = shard_start(query_axes, query.shape[2])
            arguments["global_heads"] = heads_at + jnp.arange(query.shape[2], dtype=jnp.int32)
        return local(query, key, value, **arguments)

    # An extra may be a tree of arrays (`CrossDocuments`, query and key places), each leaf split on its own
    # axes (`visibility_axes`).
    specs = (queries, keys, keys,
             *(jax.tree.map(lambda leaf, axes: query_split(axes, leaf, queries, query.shape), x, axes)
               for x, axes in given.values()))
    return manual_map(shard, specs, queries)(query, key, value, *(x for x, _ in given.values()))


def query_split(axes, leaf, queries: P, shape: tuple[int, ...]) -> P:
    """The spec of a per-shard argument `leaf` whose dimensions `axes` names, from the query's own split
    `queries` of its `shape`: a dimension of the rows, the queries or the query heads takes the query's,
    where it is as long (a broadcast dimension of 1 stays whole), any other none. Every manual map over
    attention's rows splits its row-scoped arguments so (`on_attention_shards`, the sequence exchanges, local
    attention over a sequence), so a shard's masks, lengths and ids are its own rows' where axes contend for
    them, whatever the rules give those names alone."""
    of = {"activation_batch": 0, "activation_length": 1, "activation_heads": 2}
    return P(*(_entry(queries, of[axis]) if axis in of and length == shape[of[axis]] else None
               for axis, length in zip(axes, jnp.shape(leaf), strict=False)))


def four_dimensional(x):
    """A mask or a bias `[.., Q, K]` broadcastable to `[B, H, Q, K]`, as four
    dimensions; a broadcast dimension of 1 divides by no mesh axis, so the
    rule table leaves it whole."""
    return x.reshape((1,) * (4 - x.ndim) + x.shape)


def exchanged_heads_attention(kernel, query, key, value, shards: int, *, causal,
                              sliding_window, mask, bias, sinks, key_value_seq_lengths=None,
                              dropout_rate=0.0, dropout_seed=None, visibility=None):
    """DeepSpeed Ulysses: trade a slice of the sequence for a slice of the heads.

    One all-to-all per operand over the sequence axis turns each shard's S/n
    rows of every head into all S rows of H/n heads; the kernel attends whole
    sequences and one more all-to-all puts the output back in rows (Jacobs et
    al. 2023, arXiv:2309.14509). Causality, windows, document masks and splash's
    block skipping work as on one device, causal work is equal without a
    reorder, autodiff transposes each all-to-all, and a shard holds S*K*D/n of
    each key and value against the gather's S*K*D.

    Heads split over tensor first and sequence within it, so H divides by
    tensor times sequence; key and value heads repeat only to the least common
    multiple of their count and that split. A mask or bias head dimension,
    learned sinks and key lengths split with what they belong to; `visibility`'s per-token ids (keyword
    arguments of `kernel`, each an array or a tuple of them) split their rows as the queries do and
    arrive whole along the sequence, as the kernel reads them on one device. Batch rows
    split over every batch axis that still divides them, in mesh order, and are
    attended alike where it does not. A dropping call draws each shard's
    weights at their global rows and heads, its sequences whole
    (`attention_rime.DropPlaces`), so it drops what one device would.
    """
    from .attention_rime import DropPlaces

    mesh = jax.sharding.get_abstract_mesh()
    heads = query.shape[2]
    queries = logical_spec(HEADS, query.shape)
    tensor = mesh_axes(_entry(queries, 2))
    split = shards * math.prod(mesh.shape[axis] for axis in tensor)
    if heads % split or query.shape[1] % shards or key.shape[1] % shards:
        raise LayoutRefused(
            f"the all-to-all sequence exchange splits the {heads} query heads "
            f"{split} ways (tensor times sequence) and the query and key lengths "
            f"({query.shape[1]}, {key.shape[1]}) {shards} ways, and one of them does "
            "not divide. `gathered_keys_attention` takes any head count and key "
            "length; `sequence_parallel_attention` picks it for such a call.")
    key, value = split_with_queries(key, value, split)
    keys = logical_spec(KV_HEADS, key.shape)

    # After the all-to-all a shard holds its tensor shard's heads split again
    # over the sequence axis; a mask, a bias or sinks with a head dimension
    # arrive split the same way, their query and key dimensions whole.
    exchanged_heads = (*tensor, SEQUENCE_AXIS)
    extras = {}
    for name, x in (('mask', mask), ('bias', bias)):
        if x is not None:
            x = four_dimensional(x)
            # Its rows split as the query's own (`query_split`), its heads as the exchange leaves them.
            rows = _entry(queries, 0) if x.shape[0] == query.shape[0] else None
            extras[name] = (x, P(rows, exchanged_heads if x.shape[1] == heads else None))
    if sinks is not None:
        # A head's sinks with the heads; each query's own `[B, Q, H]` (projected sinks) with its row and heads
        # too, its queries whole as the exchange leaves them.
        extras['sinks'] = (sinks, P(exchanged_heads) if sinks.ndim == 1
                           else P(_entry(queries, 0), None, exchanged_heads))
    if key_value_seq_lengths is not None:
        extras['key_value_seq_lengths'] = (key_value_seq_lengths, query_split(
            ("activation_batch",), key_value_seq_lengths, queries, query.shape))
    for name, ids in (visibility or {}).items():
        # Whole along the sequence beside the whole sequences the exchange gives, a leaf's batch rows split
        # as the query's own where its contract leads with them and a key validity's heads as the exchange
        # leaves the queries' (`_id_entries`), any other whole: a shared `[K]` validity of the batch's
        # length is the keys', not the rows'.
        rank = _batched_rank(name, ids)
        extras[name] = (ids, jax.tree.map(lambda leaf, name=name, rank=rank: P(*_id_entries(
            name, rank, leaf, query.shape, rows=_entry(queries, 0), heads=exchanged_heads)), ids))
    if dropout_seed is not None:
        # Each shard's global rows and heads, split as its query rows and the exchanged heads.
        extras['dropout_seed'] = (dropout_seed, P(None))
        extras['dropout_rows'] = (jnp.arange(query.shape[0]), P(_entry(queries, 0)))
        extras['dropout_heads'] = (jnp.arange(heads), P(exchanged_heads))

    def local(query, key, value, *arrays):
        query, key, value = (jax.lax.all_to_all(x, SEQUENCE_AXIS, 2, 1, tiled=True)
                             for x in (query, key, value))
        arguments = dict(zip(extras, arrays, strict=True))
        if dropout_seed is not None:
            rows, heads = arguments.pop('dropout_rows'), arguments.pop('dropout_heads')
            # Every device holds every query and key: their places are global.
            arguments.update(dropout_rate=dropout_rate, dropout_places=DropPlaces(rows, heads))
        out = kernel(query, key, value, causal=causal, sliding_window=sliding_window, **arguments)
        return jax.lax.all_to_all(out, SEQUENCE_AXIS, 1, 2, tiled=True)

    exchanged = manual_map(
        local, (queries, keys, keys, *(spec for _, spec in extras.values())), queries)
    return exchanged(query, key, value, *(x for x, _ in extras.values()))


def gathered_keys_attention(kernel, query, key, value, shards: int, *, causal,
                            sliding_window, mask, bias, sinks, key_value_seq_lengths=None,
                            dropout_rate=0.0, dropout_seed=None, visibility=None):
    """Run `kernel` on each shard's slice of the queries against the whole
    keys and values, which every shard gathers over the sequence axis.

    Any head count and length, at the cost of every shard holding every key and
    value. Batch rows and heads split as `exchanged_heads_attention` splits
    them where the query heads divide by the tensor axis, and heads stay whole
    otherwise. A query length the shards do not divide is padded and the
    padding dropped; such a key length arrives whole. A causal, windowed or
    masked call stripes its queries for equal work and carries their positions
    in the mask, which the kernel reads in place of its causal flag, so the mask
    and the caller's rotary angles stay exact. A dropping call draws each
    shard's weights at their global rows, heads and queries, its keys whole
    (`attention_rime.DropPlaces`), so it drops what one device would. A call of
    per-token `visibility` ids (`_striped_visibility`) keeps its causality and
    window: each striped query reads them and ends its keys at its slot, its
    global place, so no structural mask is built either.
    """
    from .attention_rime import DropPlaces

    q_len, kv_len = query.shape[1], key.shape[1]
    positions = jnp.arange(q_len)
    key, value = split_with_queries(key, value, tensor_shards(query))

    reordered = causal or sliding_window is not None or mask is not None or bool(visibility)
    if reordered:
        def rows_in_order(x: jax.Array | None) -> jax.Array | None:
            # A broadcast query row has the same value in either order.
            if x is not None and x.ndim >= 2 and x.shape[-2] == q_len:
                return stripe(x, shards, axis=-2)
            return x

        query = stripe(query, shards)
        positions = stripe(positions, shards, axis=0)
        mask, bias = rows_in_order(mask), rows_in_order(bias)
        if sinks is not None and sinks.ndim == 3:
            # Each query's own sinks `[B, Q, H]` in the striped queries' order.
            sinks = stripe(sinks, shards)
        structural = None if visibility else structural_mask(positions, kv_len, causal, sliding_window)
        if structural is not None:
            mask = structural if mask is None else jnp.logical_and(mask, structural)
    else:
        padding = -q_len % shards
        query = pad_rows(query, padding)
        positions = jnp.pad(positions, (0, padding))
        if bias is not None and bias.ndim >= 2 and bias.shape[-2] == q_len:
            bias = jnp.pad(bias, ((0, 0),) * (bias.ndim - 2) + ((0, padding), (0, 0)))
        if sinks is not None and sinks.ndim == 3:
            sinks = jnp.pad(sinks, ((0, 0), (0, padding), (0, 0)))

    # A key length the shards do not divide takes no sequence axis, and
    # arrives whole instead of gathered; so do no keys, whose all-gather
    # does not lower.
    queries, keys = logical_spec(HEADS, query.shape), logical_spec(KV_HEADS, key.shape)
    if not kv_len or SEQUENCE_AXIS not in mesh_axes(_entry(queries, 1)):
        keys = P(_entry(keys, 0), None, *keys[2:])
    gathered = SEQUENCE_AXIS in mesh_axes(_entry(keys, 1))
    extras = {}
    for name, x in (('mask', mask), ('bias', bias)):
        if x is not None:
            x = four_dimensional(x)
            extras[name] = (x, query_split(SCORES, x, queries, query.shape))
    if sinks is not None:
        axes = ("activation_heads",) if sinks.ndim == 1 else ("activation_batch", "activation_length",
                                                               "activation_heads")
        extras['sinks'] = (sinks, query_split(axes, sinks, queries, query.shape))
    if key_value_seq_lengths is not None:
        extras['key_value_seq_lengths'] = (key_value_seq_lengths, query_split(
            ("activation_batch",), key_value_seq_lengths, queries, query.shape))
    if dropout_seed is not None:
        # Each shard's global rows, heads and (striped) queries, split as its query's own.
        extras['dropout_seed'] = (dropout_seed, P(None))
        extras['dropout_rows'] = (jnp.arange(query.shape[0]), P(_entry(queries, 0)))
        extras['dropout_heads'] = (jnp.arange(query.shape[2]), P(_entry(queries, 2)))
        extras['dropout_queries'] = (positions, P(_entry(queries, 1)))
    if visibility:
        extras.update(_striped_visibility(visibility, shards, queries, query.shape))

    def local(query, key, value, *arrays):
        if gathered:
            key, value = (jax.lax.all_gather(x, SEQUENCE_AXIS, axis=1, tiled=True)
                          for x in (key, value))
        arguments = dict(zip(extras, arrays, strict=True))
        if dropout_seed is not None:
            rows, heads, queries = (arguments.pop(name) for name in
                                    ('dropout_rows', 'dropout_heads', 'dropout_queries'))
            # Every device holds every key: their places are global.
            arguments.update(dropout_rate=dropout_rate, dropout_places=DropPlaces(
                rows, heads, queries))
        if visibility:
            return kernel(query, key, value, causal=causal, sliding_window=sliding_window, **arguments)
        return kernel(query, key, value, causal=False, sliding_window=None, **arguments)

    attended = manual_map(
        local, (queries, keys, keys, *(spec for _, spec in extras.values())), queries)
    out = attended(query, key, value, *(x for x, _ in extras.values()))
    return stripe(out, shards, inverse=True) if reordered else out[:, :q_len]
