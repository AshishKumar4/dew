"""The masks and biases an attention call reads, from which keys each query sees (`dew.nn.visibility`):
causality, a window, chunks, key lengths and starts (`visibility_mask`, `key_spans`), ALiBi's bias,
and grouped key heads repeated to the query's (`repeat_kv_heads`).
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Self

import jax
import jax.numpy as jnp
import numpy as np

from dew.mesh import explicit_placement, mesh_axes, placed_once, spec_partitions

from .documents import CrossDocuments, document_ids, query_ranks
from .precision import at_least_fp32, float32_einsum, operand_precision
from .visibility import block_ends, block_starts, chunk_of, same_chunk, window_sides


def repeat_kv_heads(x, num_heads: int):
    """Repeat grouped key/value heads out to the query heads: [B, S, K, D] -> [B, S, N, D].

    Query head n reads key/value head n // (N // K), the grouping
    jax.nn.dot_product_attention uses internally, so the same param tree runs
    on the kernels that group heads themselves and on the ones that need the
    keys materialized.
    """
    kv_heads = x.shape[-2]
    if kv_heads == num_heads:
        return x
    if num_heads % kv_heads:
        raise ValueError(
            f"grouped-query attention needs the query heads ({num_heads}) to be "
            f"a multiple of the key/value heads ({kv_heads}).")
    return jnp.repeat(x, num_heads // kv_heads, axis=-2)


def causal_attention_mask(query_positions, kv_len: int, sliding_window=None, *, key_valid=None):
    """Boolean [B, 1, T, S] mask from shared [T] or per-row [B, T] slots.

    A negative query slot denotes an invalid token. Cache validity excludes
    unfilled slots; a window retains the query and its preceding W-1 keys.
    """
    positions = jnp.atleast_2d(jnp.asarray(query_positions, jnp.int32))
    seen = visibility_mask(positions.shape[1], kv_len, causal=True, sliding_window=sliding_window,
                           query_slots=positions)
    # The filled slots ANDed after the spans, which then search no keys' ids: a batch-sharded cache's
    # validity takes no gather under explicit sharding (test_parallelism_matrix's data4_explicit).
    return seen if key_valid is None else seen & jnp.asarray(key_valid, bool)[:, None, None, :]


def slope_schedule(num_heads: int) -> tuple[tuple[float, tuple[int, ...]], ...]:
    """ALiBi's schedule of `num_heads` heads' slopes (`get_slopes`), each group's base, a Python double, and
    the powers its heads take of it: the largest power of two `n` at most the count, `2 ** -(8 / n)` to the
    powers 1 to n, and where that leaves heads, the next power of two's base to its odd powers 1, 3, ... for
    the rest. The one schedule of BLOOM's bias (`alibi_slopes`) and lightning attention's decay rates
    (`dew.nn.mixers.lightning.lightning_slopes`), each evaluated in its own arithmetic."""
    power = 2 ** math.floor(math.log2(num_heads))
    groups = [(power, tuple(range(1, power + 1)))]
    if power != num_heads:
        groups.append((2 * power, tuple(range(1, 2 * (num_heads - power), 2))))
    return tuple((2 ** (-(2 ** -(math.log2(group) - 3))), powers) for group, powers in groups)


def alibi_slopes(num_heads: int) -> np.ndarray:
    """BLOOM/Falcon's ALiBi slope of each of `num_heads` heads, float32, as transformers'
    `build_alibi_tensor` computes them (`slope_schedule`): each group's base and powers taken in
    float32."""
    return np.concatenate([np.power(np.float32(base), np.asarray(powers, np.float32))
                           for base, powers in slope_schedule(num_heads)])


def alibi_bias(key_positions, num_heads: int, *, dtype) -> jax.Array:
    """BLOOM/Falcon's per-head linear key-position bias, `[B, H, 1, K]`: each head's slope
    (`alibi_slopes`) times each key's position, formed in at least float32 of `dtype` (a float64
    model's own). Dropping the query's position subtracts one constant from every visible logit of that
    query, which leaves softmax unchanged.
    """
    positions = jnp.atleast_2d(key_positions)
    return (jnp.asarray(alibi_slopes(num_heads), at_least_fp32(dtype))[None, :, None, None]
            * positions[:, None, None, :]).astype(dtype)


def structural_mask(query_positions, kv_len: int, causal: bool,
                    sliding_window: int | None) -> jax.Array | None:
    """The `[B, 1, T, S]` keys that causality and a window leave each query,
    from shared `[T]` or per-row `[B, T]` positions, or None when neither
    applies. A negative query position sees nothing."""
    if not causal and sliding_window is None:
        return None
    positions = jnp.atleast_2d(jnp.asarray(query_positions, jnp.int32))
    return visibility_mask(positions.shape[1], kv_len, causal, sliding_window, query_slots=positions)


def chunk_mask(query_positions, key_positions, chunk_size: int):
    """Boolean `[.., 1, T, S]` keeping keys in the query's chunk, both absolute.

    transformers' `chunked_overlay`: `kv // chunk == q // chunk`, positions
    counted from the sequence start, so a packed document's positions place
    its chunks from its own first token.
    """
    same = same_chunk(jnp.asarray(query_positions)[..., :, None], jnp.asarray(key_positions)[..., None, :],
                      chunk_size)
    return same[..., None, :, :] if same.ndim == 3 else same[None, None]


def combined_attention_mask(query_length: int, key_length: int, causal: bool,
                            sliding_window: int | None,
                            mask: jax.Array | None) -> jax.Array | None:
    """Fold causality and a sliding window into `mask`.

    A causal flag keeps the keys at or before each query's row; a window
    narrows that to the most recent keys, or to the nearest on either side
    without the flag (`window_sides`). Both read the row index, the way the
    fused kernels take them as flags. Unset stays unset, so a caller that
    distinguishes no mask from an all-true one keeps doing so.
    """
    if not causal and sliding_window is None:
        return mask
    return visibility_mask(query_length, key_length, causal, sliding_window, mask=mask)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KeyBits:
    """Each query's visible keys packed 32 to a word, `words` `[B, W, Q]` int32 (`[1, W, Q]` every row's):
    bit b of word w whether query q may see key `32 w + b`, `W` at least `ceil(K / 32)` (`key_words`,
    the words a call reads), a bit past the keys none. `scaled_dot_product_attention`'s `key_runs` given so
    are the union its runs would state, packed as Rime's walks read it (queries last, a query block's word
    one contiguous read): a selection
    builds it at once (`dew.nn.sparse_selection.selected_bits`), no run list or scatter between them. The
    call's other bounds (causality, documents, lengths, starts, validity) still narrow it; it takes no chunk,
    window over places or block and image groups, whose narrowings read runs. Every route but Rime's
    writes out its mask (`dense`). `documented` bits already hold the call's documents, each set
    for a key of the query's own document alone (`selected_bits` given them), so Rime's walks read
    no ids beside them (`spans`, which narrows any bits by the call's key validity itself).
    `bounded` bits already lie within the call's causality, documents and key validity besides (a selection
    formed within them, `dew.nn.qsa.qsa_bits`): `spans` narrows them by the lengths and starts a
    call gives alone, so its walks read the words as they were written, no pass over them between. `reads`,
    where given, the most keys any query's bits set (a selection's budget, `qsa_bits`'), which bounds the
    work its launches state (`KeySpans.reads`)."""

    words: jax.Array
    documented: bool = dataclasses.field(default=False, metadata={"static": True})
    bounded: bool = dataclasses.field(default=False, metadata={"static": True})
    reads: int | None = dataclasses.field(default=None, metadata={"static": True})

    def over(self, keys: int) -> Self:
        """These bits of a call over `keys` keys, none set past their own: a selection formed over the slots a
        cached call's rows reach (`dew.nn.kv_cache.reaching`), read against a cache whose keys lie whole."""
        words = key_words(keys)
        return self if self.words.shape[1] >= words else dataclasses.replace(
            self, words=worded(self.words, words))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KeySpans:
    """Per-query key visibility intervals `[start, end)` (`[B, Q]` or `[B, Q, R]`), optional document IDs,
    static `keys` and mask or span `form`, `per_span` grouping, and `excluded` flag;
    `bits`, a call whose keys come packed (`dew.nn.attention_masks.KeyBits`), its words `[B, W, Q]` within
    each query's interval already, which every walk reads in place of runs; `lengths`, a call whose key
    lengths alone bound its keys (a decode step's over its cache), those lengths `[B]` as given, each at
    most `keys` (its caller's bound, a cache's cursor within its capacity, made once where the lengths come
    in: `dew.nn.kv_cache.KVStore.decode`), every query's interval `[0, length)`, which `start` and `end`
    state formed: a walk reading its bounds by position takes them whole, so no XLA op forms them; `reads`,
    the most keys any query sees where its bits or its window state one (`KeyBits.reads`), which the
    launches' stated work takes as its bound (`dew._rime.composites.attention.attention_surface`'s `reads`).
    Each array's `sides` names its leading dimensions (`sharding.row_shards`' sides, read by `_on_shards`):
    the bounds' and query ids' rows and queries, the key ids' rows (their keys and a head's whole), the packed
    words' rows and queries, the lengths' rows."""

    start: jax.Array = dataclasses.field(metadata={"sides": ("rows", "queries")})
    end: jax.Array = dataclasses.field(metadata={"sides": ("rows", "queries")})
    query_ids: jax.Array | None = dataclasses.field(metadata={"sides": ("rows", "queries")})
    key_ids: jax.Array | None = dataclasses.field(metadata={"sides": ("rows",)})
    keys: int = dataclasses.field(metadata={"static": True})
    form: str = dataclasses.field(default="spans", metadata={"static": True})
    per_span: int = dataclasses.field(default=1, metadata={"static": True})
    excluded: bool = dataclasses.field(default=True, metadata={"static": True})
    bits: jax.Array | None = dataclasses.field(default=None, metadata={"sides": ("rows", None, "queries")})
    lengths: jax.Array | None = dataclasses.field(default=None, metadata={"sides": ("rows",)})
    reads: int | None = dataclasses.field(default=None, metadata={"static": True})
    reached: tuple[int, int] = dataclasses.field(default=(-1, -1), metadata={"static": True})
    """The keys left and right of its own index a query reaches (-1 unbounded), by the call's static causality
    and index window where its own key is its index (`attention_masks.spans`), which the launches' stated
    work takes as its bound beside `reads`."""

    def per_query(self) -> Self:
        if self.per_span == 1:
            return self
        start, end = (jnp.repeat(bound, self.per_span, axis=1) for bound in (self.start, self.end))
        return dataclasses.replace(self, start=start, end=end, per_span=1)


def within(keys: jax.Array, start: jax.Array, end: jax.Array,
           ids: tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    """Visibility predicate for `keys` against `[start, end)` (or multi-run union) and document `ids`."""
    if start.ndim > keys.ndim:
        def sees(i):
            return (keys >= start[..., i]) & (keys < end[..., i])

        seen = jax.lax.fori_loop(1, start.shape[-1], lambda i, mask: mask | sees(i), sees(0))
    else:
        seen = (keys >= start) & (keys < end)
    return seen if ids is None else seen & (ids[0] == ids[1])


def dense(spans: KeySpans, columns: jax.Array | None = None) -> jax.Array:
    """Dense `[B, Q, K]` visibility mask for `spans` (or selected `columns`), each device's rows and queries
    by its own (`_on_shards`), the keys whole."""
    return _on_shards(_dense, spans) if columns is None else _on_shards(_dense, spans, columns)


def _dense(spans: KeySpans, columns: jax.Array | None = None) -> jax.Array:
    spans = spans.per_query()
    every = columns is None
    if not every and not spans.keys:
        return jnp.zeros((*spans.start.shape[:2], columns.shape[0]), bool)
    columns = jnp.arange(spans.keys) if every else columns
    keys = columns[None, None, :]
    key_ids = (spans.key_ids if every or spans.key_ids is None
               else spans.key_ids[:, jnp.minimum(columns, spans.keys - 1)])
    ids = (None if spans.query_ids is None or key_ids is None
           else (spans.query_ids[:, :, None], key_ids[:, None, :]))
    # A run axis stays last (`within`), the keys' axis beside the queries'.
    start, end = ((spans.start[:, :, None, :], spans.end[:, :, None, :]) if spans.start.ndim == 3
                  else (spans.start[:, :, None], spans.end[:, :, None]))
    visible = within(keys, start, end, ids)
    if spans.bits is not None:
        visible = visible & unpacked(spans.bits, columns)
    return visible if every else visible & (keys < spans.keys)


def unpacked(bits: jax.Array, columns: jax.Array) -> jax.Array:
    """Packed keys' bits `[B, W, Q]` (`KeyBits`' words) at the keys `columns` `[C]`, `[B, Q, C]` bool: each
    key's word's bit, a key past the words none."""
    words = bits.shape[1]
    held = jnp.take(bits, jnp.clip(columns // 32, 0, words - 1), axis=1)  # [B, C, Q]
    seen = (jax.lax.shift_right_logical(held, (columns % 32).astype(bits.dtype)[None, :, None]) & 1) != 0
    return jnp.swapaxes(seen & (columns < 32 * words)[None, :, None], 1, 2)


def clipped_bits(words: jax.Array, start: jax.Array, end: jax.Array, valid: jax.Array | None = None
                 ) -> jax.Array:
    """Packed keys' bits `words` `[B, W, Q]` (`KeyBits`) each query's within its interval `[start, end)`
    `[B, Q]` alone, one pass over the words: word w keeps its bits from `start - 32 w` to `end - 32 w`,
    clamped to the word, a shift by 32 clearing all; and the keys `valid` `[B, K]` marks alone where
    given, each word's keys' validity packed as its bits are."""
    first = 32 * jnp.arange(words.shape[1], dtype=jnp.int32)[None, :, None]
    low, high = (jnp.clip(bound[:, None, :] - first, 0, 32).astype(jnp.uint32) for bound in (start, end))
    every = np.uint32(0xFFFFFFFF)
    kept = jax.lax.shift_left(every, low) & ~jax.lax.shift_left(every, high)
    if valid is not None:
        batch, keys = valid.shape
        marked = jnp.pad(valid, ((0, 0), (0, 32 * words.shape[1] - keys))).reshape(batch, -1, 32)
        bit = jax.lax.shift_left(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))
        # The bits of a word's keys are distinct powers of two: their sum is their or.
        kept = kept & jnp.sum(jnp.where(marked, bit, jnp.uint32(0)), axis=-1, dtype=jnp.uint32)[..., None]
    return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(words, jnp.uint32) & kept, jnp.int32)


def reads(spans: KeySpans) -> jax.Array:
    """Whether each query sees a key, `[B, Q]`: one of its intervals holds one, of its document where the
    call has ids, counted among that document's keys in index order however the documents lie (`_runs`),
    each device's rows and queries by its own (`_on_shards`)."""
    return _on_shards(_reads, spans)


def _on_shards(local: Callable[..., jax.Array], spans: KeySpans, *whole: jax.Array) -> jax.Array:
    """`local(spans, *whole)`, a read of each row's queries `[B, Q, ...]` (`dense`, `reads`), on each device's
    own rows and queries where an Explicit axis splits them (`sharding.row_shards`, each array of `spans` by
    its `sides`), the keys whole, `whole` on every device: its sorts, searches and gathers then read their own
    entries alone, where JAX's Explicit types would ask each to place its operands alike. The read's rows and
    queries lie as its bounds do: a bound of one interval a row (`KeySpans.per_span`) is read whole over the
    queries its intervals repeat over."""
    from .sharding import row_shards

    sides = {field.name: field.metadata["sides"] for field in dataclasses.fields(KeySpans)
             if "sides" in field.metadata}
    named = [sides[path[0].name] for path, _ in jax.tree_util.tree_flatten_with_path(spans)[0]]
    out = tuple(None if size == 1 else name
                for name, size in zip(("rows", "queries"), jnp.shape(spans.start)[:2], strict=True))
    return row_shards(local, spans, whole=whole, sides=named, out=out)


def _reads(spans: KeySpans) -> jax.Array:
    spans = spans.per_query()
    if spans.bits is not None:
        # Its bits within each query's interval already (`clipped_bits`): any word holds one where no ids
        # narrow them further.
        if spans.query_ids is None or spans.key_ids is None:
            return jnp.any(spans.bits != 0, axis=1)
        return _reads_words(spans.query_ids, spans.key_ids, spans.bits)
    start, end = spans.start, spans.end
    runs = start.ndim == 3
    if spans.query_ids is None or spans.key_ids is None:
        held = end > start
        return jnp.any(held, axis=-1) if runs else held
    batch, queries = start.shape[:2]
    order, lo, hi = _runs(spans.query_ids, spans.key_ids, batch, queries, spans.keys)
    if runs:
        count = start.shape[2]
        lo, hi = (jnp.repeat(bound, count, axis=1) for bound in (lo, hi))
        start, end = start.reshape(batch, -1), end.reshape(batch, -1)
    held = _searched(order, lo, hi, end, "left") > _searched(order, lo, hi, start, "left")
    return jnp.any(held.reshape(batch, queries, -1), axis=-1) if runs else held


def _reads_words(queries, keys, words):
    """Intersect each packed word with the document predicate, retaining one bit per query."""
    from .sharding import placed_alike, varying_like

    # Each query's ids laid where its words' queries lie (words on the queries a call keeps beside a self
    # call's documents whole), so the scan's carry, read off them, keeps one placement.
    queries, _ = placed_alike((queries, jnp.any(words != 0, axis=1)))
    batch, count, _ = words.shape
    ids = jnp.pad(keys, ((0, 0), (0, 32 * count - keys.shape[1]))).reshape(batch, count, 32)
    bits = jax.lax.shift_left(jnp.int32(1), jnp.arange(32, dtype=jnp.int32))

    def visit(live, block):
        word, documents = block
        same = queries[:, :, None] == documents[:, None, :]
        return live | jnp.any(same & ((word[:, :, None] & bits) != 0), axis=-1), None

    blocks = jnp.swapaxes(words, 0, 1), jnp.swapaxes(ids, 0, 1)
    live = varying_like(jnp.zeros_like(queries, dtype=bool), queries, keys, words)
    return jax.lax.scan(visit, live, blocks)[0]


def _runs(query_ids: jax.Array | None, key_ids: jax.Array | None, batch: int, queries: int, keys: int,
          plan: jax.sharding.NamedSharding | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's key indices in document order `[B, K]`, and where each query's document runs in it,
    `[lo, hi)` `[B, Q]` int32: a stable sort of the keys' ids (in any order), so a document's keys keep
    their index order; without ids, every key in index order, one run, laid as a call's key and query sides
    are at its `plan` (`_sides_laid`), as its ids' would lie."""
    from .kernels import generation

    if key_ids is None:
        order = jnp.broadcast_to(jnp.arange(keys, dtype=jnp.int32)[None, :], (batch, keys))
        return (_laid(plan, order, ("rows", None)), _laid(plan, jnp.zeros((batch, queries), jnp.int32)),
                _laid(plan, jnp.full((batch, queries), keys, jnp.int32)))

    order = jnp.argsort(key_ids, axis=1, stable=True)
    ordered = jnp.take_along_axis(key_ids, order, axis=1)

    def searches(*, launched: bool):
        # Unrolled binary search into one fused elementwise kernel where loop trips are GPU launches
        # (`generation.by_trips`, avoiding CUB sort + scatter command-buffer breaks on every layer,
        # row 15740); `method="sort"` elsewhere so XLA:CPU avoids chaining unrolled gathers into
        # `_searched` (tests/test_kv_cache.py's greedy decodes).
        method = "scan_unrolled" if launched else "sort"

        def row(keys_sorted, wanted):
            return (jnp.searchsorted(keys_sorted, wanted, side="left", method=method).astype(jnp.int32),
                    jnp.searchsorted(keys_sorted, wanted, side="right", method=method).astype(jnp.int32))

        return lambda: jax.vmap(row)(ordered, query_ids)

    lo, hi = generation.by_trips(searches)
    return order.astype(jnp.int32), lo, hi


def _per_query(here: Callable[..., jax.Array], keyed: jax.Array | np.ndarray,
               *wanted: jax.Array) -> jax.Array:
    """`here(keyed, *wanted)`: a key-side `keyed` `[B, K]` read at each query's `wanted` `[B, Q]` entries (one
    every row shares broadcast to the rows), on each device's own rows and queries where an Explicit axis
    splits them (`sharding.row_shards`), each device reading its rows of `keyed` whole over the keys: a gather
    of each query's entry at its index, whose placement JAX's Explicit types state for no indices split past
    their rows: `keyed` read whole over its keys wherever it lies (`mesh.whole_along`). Operands split
    unlike (a data-split group table beside slots split along another axis) are laid at the first's split,
    `keyed`'s rows before the entries', none copied whole to every device."""
    from dew.mesh import whole_along

    from .sharding import row_shards

    return row_shards(here, whole_along(jnp.asarray(keyed), 1), *wanted,
                      sides=(("rows", None), *(("rows", "queries"),) * len(wanted)), out=("rows", "queries"))


def _indexed(order: jax.Array | np.ndarray, at: jax.Array, fill: int) -> jax.Array:
    """`order[b, at[b, q]]` `[B, Q]`, `fill` where `order` has no entries, laid as `at` (`_per_query`)."""
    return _per_query(lambda order, at: _indexed_here(order, at, fill), order, at)


def _indexed_here(order: jax.Array | np.ndarray, at: jax.Array, fill: int) -> jax.Array:
    """`_indexed` of operands placed alike: each device's own where a map runs it."""
    if order.shape[1] == 0:
        return jnp.full_like(at, fill, jnp.int32)
    return jnp.take_along_axis(order, jnp.clip(at, 0, order.shape[1] - 1), axis=1)


def _searched(values: jax.Array, lo: jax.Array, hi: jax.Array, wanted: jax.Array, side: str) -> jax.Array:
    """`jnp.searchsorted` of each query's `wanted` `[B, Q]` within its own run `[lo, hi)` of `values`
    `[B, K]`, ascending there: the first position whose value is not below it (`side='left'`) or above
    it (`'right'`), `hi` where none, laid as the queries' entries (`_per_query`)."""
    def here(values: jax.Array, lo: jax.Array, hi: jax.Array, wanted: jax.Array) -> jax.Array:
        return _searched_here(values, lo, hi, wanted, side)

    return _per_query(here, values, lo, hi, wanted)


def _searched_here(values: jax.Array, lo: jax.Array, hi: jax.Array, wanted: jax.Array,
                   side: str) -> jax.Array:
    """`_searched` of operands placed alike: each device's own where a map runs it."""
    from .kernels import generation
    from .sharding import varied_alike

    # Replicated document boundaries can be narrowed by a different key limit on each shard.
    lo, hi, values, wanted = varied_alike((lo, hi, values, wanted))

    def step(_, bounds):
        low, high = bounds
        middle = low + (high - low) // 2
        value = _indexed_here(values, middle, 0)
        right = (value < wanted) if side == "left" else (value <= wanted)
        live = low < high
        return jnp.where(live & right, middle + 1, low), jnp.where(live & ~right, middle, high)

    steps = max(values.shape[1], 1).bit_length()

    def search(*, launched: bool) -> Callable[[], jax.Array]:
        return lambda: jax.lax.fori_loop(0, steps, step, (lo, hi), unroll=launched)[0]

    # Unrolled into one program where a loop's trips are launches of their own (`generation.by_trips`, a
    # GPU's: `documents.searched_rows`), a loop elsewhere: unrolled on a CPU, its steps' shared selects and
    # shifts sent XLA:CPU's LLVM loop vectorizer into a recursion exponential in them (VPlan's
    # `onlyFirstLaneUsed`, a walk of each value's users with no visited set; LLVM 7a1922aff makes it a
    # worklist, past stock jaxlib's LLVM), its compile of a prefix run's step unfinished past 900 s (rolled
    # there, 80 s).
    return generation.by_trips(search)


def spans(queries: int, keys: int, batch: int, *, causal: bool = False, sliding_window: int | None = None,
          chunk: int | None = None, positions: tuple[jax.Array, jax.Array] | None = None, segment_ids=None,
          lengths: jax.Array | None = None, starts: jax.Array | None = None,
          block_groups: jax.Array | None = None, image_groups: jax.Array | None = None,
          valid: jax.Array | None = None, runs=None,
          slots: jax.Array | None = None) -> KeySpans:
    """Build `KeySpans` from attention visibility parameters (causality, window, chunks, documents, lengths,
    starts, block/image groups, key validity, explicit runs or their bits (`KeyBits`), and cache slots)."""
    packed = isinstance(runs, KeyBits)
    if packed and (chunk is not None or (sliding_window is not None and positions is not None)
                   or block_groups is not None or image_groups is not None):
        raise ValueError("a call's keys given as bits (`KeyBits`) take no chunk, window over places or block "
                         "and image groups, whose narrowings read each run of keys")

    # One placement of the call's bounds (`_query_plan`), every coordinate laid at it.
    plan = _query_plan(_named_ids(segment_ids, lengths, starts, block_groups, image_groups, valid, runs,
                                  positions, slots))
    lengths, starts, block_groups, image_groups, valid, runs = _coordinates_laid(
        plan, lengths, starts, block_groups, image_groups, valid, runs)
    index = _laid(plan, jnp.broadcast_to(jnp.arange(queries, dtype=jnp.int32)[None, :], (batch, queries)))
    place = index
    start, end = jnp.zeros_like(index), jnp.full_like(index, keys)
    # Each query's document's first key and one past its last, which bound a block's keys; 0 for padding.
    floor, bound = start, end
    laid_ids = None if segment_ids is None else _sides_laid(plan, document_ids(segment_ids))
    query_ids, key_ids = (None, None) if laid_ids is None else laid_ids
    positions = None if positions is None else _sides_laid(plan, positions)
    order, run_lo, run_hi = _runs(query_ids, key_ids, batch, queries, keys, plan)
    present = run_hi > run_lo
    aligned = None
    if laid_ids is not None:
        # A document's first and last keys in document order are its smallest and largest key index.
        first = jnp.where(present, _indexed(order, run_lo, 0), 0)
        last = jnp.where(present, _indexed(order, run_hi - 1, -1) + 1, 0)
        padding = query_ids == 0
        start = floor = jnp.where(padding, 0, jnp.maximum(start, first))
        end = bound = jnp.where(padding, 0, jnp.minimum(end, last))
        # A cache call's slots state its own key instead.
        if (isinstance(segment_ids, CrossDocuments) and (causal or sliding_window is not None) and keys > 0
                and slots is None):
            aligned, place = _aligned(order, run_lo, run_hi, first, laid_ids[0])
    if slots is not None:
        place = _laid(plan, jnp.broadcast_to(jnp.asarray(slots, jnp.int32), (batch, queries)))
        start, end = (jnp.where(place < 0, 0, side) for side in (start, end))
    # Whether each query's own key is its index, which a bound by its index then states (`KeySpans.reached`).
    indexed = place is index
    if causal:
        end = jnp.minimum(end, place + 1)
    # The query's own key, which its block holds: a query placed before its document's keys has none.
    own = (place >= start) & (place < keys)
    if sliding_window is not None and positions is not None and runs is None:
        # The query's document's keys within the window's places run together in document order, since
        # their places never decrease along it, and their first and last key indices bound the span.
        before, after = window_sides(causal, sliding_window)
        query_places, key_places = widened_places(positions)
        ordered = _least_after(jnp.take_along_axis(key_places, order, axis=1),
                               None if key_ids is None else jnp.take_along_axis(key_ids, order, axis=1))
        start, end = _narrowed(start, end, order, run_lo, run_hi, ordered,
                               moved_places(query_places, -before), moved_places(query_places, after))
    elif sliding_window is not None and positions is None:
        # No two places of the call lie further apart than its queries and keys, so a wider window
        # keeps what that one does, and its bounds stay within int32.
        sides = window_sides(causal, min(sliding_window, queries + keys + 1))
        start, end = _index_window(start, end, place, aligned, (order, run_lo, run_hi), sides)
    if causal and keys > 0:
        start, end = _grouped(start, end, place, own, (floor, bound), block_groups, image_groups)
    reached, reads = _reached(causal, sliding_window if positions is None else None, queries, keys,
                              indexed=indexed, widened=block_groups is not None or image_groups is not None,
                              reads=runs.reads if packed else None)
    # Each narrowing by places a run takes alone: its keys' values in index order, never decreasing within a
    # run, and each query's least and greatest it keeps (`_within_runs`).
    by_places = []
    if chunk is not None:
        # Without places a chunk counts a query by its own key's index (`slots`, a cross call's aligned
        # place, else its own index).
        query_places, key_places = positions or (place, _laid(plan, jnp.broadcast_to(
            jnp.arange(keys, dtype=jnp.int32)[None, :], (batch, keys)), ("rows", None)))
        wanted = chunk_of(query_places, chunk)
        by_places.append((chunk_of(key_places, chunk), wanted, wanted))
        if runs is None:
            # The query's document's keys of its chunk run together in document order, since their places
            # never decrease along it, and their first and last key indices bound the span.
            numbers = jnp.take_along_axis(by_places[-1][0], order, axis=1)
            start, end = _narrowed(start, end, order, run_lo, run_hi, numbers, wanted, wanted)
    if runs is not None and not packed:
        sides = None if sliding_window is None or positions is None else window_sides(causal, sliding_window)
        start, end = _read_runs(jnp.asarray(runs, jnp.int32), start, end, keys,
                                (by_places, sides, positions), (place, own, block_groups))
    # The call's hard bounds last, once, on every path: a block widens a query's keys past its causal and
    # window bounds alone (`_grouped`), never past its row's lengths or starts.
    if lengths is not None:
        end = jnp.minimum(end, lengths.astype(jnp.int32).reshape(-1, *(1,) * (end.ndim - 1)))
    if starts is not None:
        start = jnp.maximum(start, starts.astype(jnp.int32).reshape(-1, *(1,) * (start.ndim - 1)))
    blocks = True if causal and (block_groups is not None or image_groups is not None) else None
    other = any(x is not None for x in (chunk, segment_ids, starts, blocks, valid, runs, slots))
    windowed = sliding_window is not None
    form = ("spans" if other or lengths is not None or (windowed and (not causal or positions is not None))
            else "sliding_window" if windowed else "causal" if causal else "full")
    if valid is not None:
        valid = jnp.broadcast_to(jnp.asarray(valid, bool), (batch, *jnp.shape(valid)[1:-1], keys))
        query_ids, key_ids = valid_ids(query_ids, key_ids, valid, batch, queries)
    bits = None
    if packed:
        # One vector clips the words directly. Head-specific columns stay in the key
        # ids beside a single shared set of words, even where the words hold the documents.
        per_head = valid is not None and valid.ndim == 3
        words = worded(runs.words, key_words(keys))
        held = runs.bounded and lengths is None and starts is None
        bits = words if held else clipped_bits(words, start, end, None if per_head else valid)
        if not per_head and (runs.documented or segment_ids is None):
            query_ids = key_ids = None
    # The call's lengths as given where they alone bound its keys, each at most `keys` (`KeySpans.lengths`).
    alone = (lengths is not None and not causal and not other and sliding_window is None
             and positions is None and block_groups is None and image_groups is None)
    given = jnp.asarray(lengths, jnp.int32).reshape(-1) if alone else None
    return _by_row(KeySpans(start, end, query_ids, key_ids, keys, form, bits=bits, lengths=given,
                            reads=reads, reached=reached), causal,
                   sliding_window, chunk, segment_ids, valid, runs, slots)


def _coordinates_laid(plan: jax.sharding.NamedSharding | None, lengths, starts, block_groups, image_groups,
                      valid, runs) -> tuple:
    """`spans`' coordinates at its one placement `plan` (`_coordinate_laid` each), whichever split each was
    given, so a read of two (a group table at each query's place, validity beside the documents) meets them
    alike (row 21503)."""
    lengths, starts = (_coordinate_laid(plan, x, "row") for x in (lengths, starts))
    groups = tuple(_coordinate_laid(plan, x, "keys") for x in (block_groups, image_groups))
    valid = _coordinate_laid(plan, valid, "validity")
    if isinstance(runs, KeyBits):
        runs = dataclasses.replace(runs, words=_coordinate_laid(plan, runs.words, "words"))
    else:
        runs = _coordinate_laid(plan, runs, "runs")
    return lengths, starts, *groups, valid, runs


def _aligned(order: jax.Array, run_lo: jax.Array, run_hi: jax.Array, first: jax.Array,
             query_ids: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A cross call's query's rank among its document's keys in document order (`CrossDocuments`: a
    document's queries are its last keys; `order`, its document's run `[run_lo, run_hi)`, `_runs`), and its
    own key, the document's key at that rank read back through `order` whatever keys of others or padding
    lie between the document's (row 21504), before the document's `first` where it has more queries than
    keys."""
    aligned = run_hi + query_ranks(query_ids).astype(jnp.int32)
    return aligned, jnp.where(aligned >= run_lo, _indexed(order, aligned, 0), first + aligned - run_lo)


def _index_window(start: jax.Array, end: jax.Array, place: jax.Array, aligned: jax.Array | None,
                  runs: tuple[jax.Array, jax.Array, jax.Array],
                  sides: tuple[int, int]) -> tuple[jax.Array, jax.Array]:
    """`[start, end)` within a window of `sides` (`window_sides`) about each query's own key `place` by
    index, or a cross call's about its `aligned` rank among its document's keys (`_aligned`; `runs` its
    `order`, `run_lo` and `run_hi`), the first and last key indices of the window's keys of its document
    bounding the span, empty where it holds none."""
    before, after = sides
    if aligned is None:
        return jnp.maximum(start, place - before), jnp.minimum(end, place + after + 1)
    order, run_lo, run_hi = runs
    low, high = jnp.maximum(aligned - before, run_lo), jnp.minimum(aligned + after, run_hi - 1)
    held = low <= high
    return (jnp.where(held, jnp.maximum(start, _indexed(order, low, 0)), 0),
            jnp.where(held, jnp.minimum(end, _indexed(order, high, -1) + 1), 0))


def _reached(causal: bool, window: int | None, queries: int, keys: int, *, indexed: bool, widened: bool,
             reads: int | None) -> tuple[tuple[int, int], int | None]:
    """A call's static bounds beside its spans (`KeySpans.reached` and `reads`): the keys left and right of
    its own a query reaches, its causality's and its index `window`'s (`window_sides`), where its own key is
    its index (`indexed`); and the most keys any query sees, its bits' `reads` and its window's keys wherever
    it lies. Its bits' alone where a block or an image group widens a query's keys past the rest (`widened`,
    `_grouped`)."""
    if widened:
        return (-1, -1), reads
    if window is None:
        return ((-1, 0 if causal else -1) if indexed else (-1, -1)), reads
    before, after = window_sides(causal, min(window, queries + keys + 1))
    count = before + after + 1
    return ((before, after) if indexed else (-1, -1)), count if reads is None else min(reads, count)


def _by_row(spans: KeySpans, causal: bool, *narrowings) -> KeySpans:
    """`spans` one interval a row (`KeySpans.per_span` its queries) where lengths and starts alone bound a
    call's keys, every query's alike, which a program reads by position, so no block map is formed over its
    queries (a grouped decode step's packed heads, `dew.nn.decode_geometry.grouped_query`); else as they
    are. `narrowings` are the call's others: a window, a chunk, documents, validity, runs and slots."""
    queries = spans.start.shape[1]
    if spans.form != "spans" or queries <= 1 or causal or any(x is not None for x in narrowings):
        return spans
    return dataclasses.replace(spans, start=spans.start[:, :1], end=spans.end[:, :1], query_ids=None,
                               key_ids=None, per_span=queries)


def _grouped(start: jax.Array, end: jax.Array, place: jax.Array, own: jax.Array,
             document: tuple[jax.Array, jax.Array] | None, block_groups, image_groups=None, *,
             runs: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Widen `[start, end)` by `block_groups` (both ends) and `image_groups` (end only) for each query whose
    own key (`own`, at `place`) lies in a group, clamped to `document` (`(floor, bound)`) or, when `runs`
    `[B, Q, R, 2]` is given, to the run holding `place`."""

    if runs is not None:
        floor, bound = runs[..., 0], runs[..., 1]
        single = start.ndim == 2
        if single:
            start, end = start[..., None], end[..., None]
    else:
        assert document is not None
        floor, bound = document
        single = False
    for groups, from_start in ((block_groups, True), (image_groups, False)):
        if groups is None:
            continue
        groups = jnp.asarray(groups)
        inside = own & (_indexed(groups, place, -1) >= 0)
        ends = _indexed(block_ends(groups), place, 0)
        if runs is not None:
            inside = (floor <= place[..., None]) & (place[..., None] < bound) & inside[..., None]
            ends = ends[..., None]
        end = jnp.where(inside, jnp.maximum(end, jnp.minimum(ends, bound)), end)
        if from_start:
            begins = _indexed(block_starts(groups), place, 0)
            if runs is not None:
                begins = begins[..., None]
            start = jnp.where(inside, jnp.minimum(start, jnp.maximum(begins, floor)), start)
    return (start[..., 0], end[..., 0]) if single else (start, end)


def _read_runs(runs: jax.Array, start: jax.Array, end: jax.Array, keys: int, narrowings: tuple,
               blocks: tuple) -> tuple[jax.Array, jax.Array]:
    """`spans`' intervals over its key `runs` (`_within_runs`), each narrowed by places (`narrowings`, the
    spans' `by_places` and a window's sides over the call's `positions`, None for none), then the block
    holding each query's own key whole within its run (`blocks`, `(place, own, block_groups)`,
    `_grouped`) where the call has block groups. No run a query (R = 0, a selection of nothing) is one
    empty run `[0, 0)`, no key, so every path reads one representation of it and no reduction over runs
    (the reference's block map's) is over an empty axis."""
    if runs.shape[-2] == 0:
        runs = jnp.zeros((*runs.shape[:-2], 1, 2), runs.dtype)
    by_places, windowed, positions = narrowings
    if windowed is not None:
        before, after = windowed
        query_places, key_places = widened_places(positions)
        by_places = [*by_places, (key_places, moved_places(query_places, -before),
                                  moved_places(query_places, after))]
    start, end = _within_runs(runs, start, end, keys, by_places)
    place, own, block_groups = blocks
    if block_groups is None:
        return start, end
    return _grouped(start, end, place, own, None, block_groups, runs=jnp.clip(runs, 0, keys))


def _narrowed(start: jax.Array, end: jax.Array, order: jax.Array, run_lo: jax.Array, run_hi: jax.Array,
              values: jax.Array, low: jax.Array, high: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Each query's `[start, end)` narrowed to its document's keys whose `values` (`[B, K]` in document
    order, `order`, never decreasing along a document's run `[run_lo, run_hi)`) lie in `[low, high]`: they
    run together, and their first and last key indices bound the span, which is empty where none do. The
    first key at or above `low` bounds the start whether or not any lies within, so a key a block or image
    later adds past the end stays within the lower bound (past every key where none lies at or above it)."""
    inside_lo = _searched(values, run_lo, run_hi, low, "left")
    inside_hi = _searched(values, run_lo, run_hi, high, "right")
    held = inside_hi > inside_lo
    return (jnp.maximum(start, jnp.where(inside_lo < run_hi, _indexed(order, inside_lo, 0), values.shape[1])),
            jnp.where(held, jnp.minimum(end, _indexed(order, inside_hi - 1, -1) + 1), 0))


def _within_runs(runs: jax.Array, start: jax.Array, end: jax.Array, keys: int,
                 by_places: list[tuple[jax.Array, jax.Array, jax.Array]]) -> tuple[jax.Array, jax.Array]:
    """Each query's `runs` `[B, Q, R, 2]` within its interval `[start, end)` `[B, Q]`, `[B, Q, R]` each (one
    run a query `[B, Q]`, the one interval every mainloop walks), and each run's keys within each narrowing
    by places (`by_places`: its keys' values `[B, K]`, a window's places or a chunk's numbers, and each
    query's least and greatest it keeps `[B, Q]`), searched in the run alone, along which a run's places
    never decrease where the call's may restart between runs."""
    lo = jnp.maximum(jnp.clip(runs[..., 0], 0, keys), start[..., None])
    hi = jnp.maximum(jnp.minimum(jnp.clip(runs[..., 1], 0, keys), end[..., None]), lo)
    batch, _, count = lo.shape
    for values, least, greatest in by_places:
        flat_lo, flat_hi = lo.reshape(batch, -1), hi.reshape(batch, -1)
        first = _searched(values, flat_lo, flat_hi, jnp.repeat(least, count, axis=1), "left")
        last = _searched(values, flat_lo, flat_hi, jnp.repeat(greatest, count, axis=1), "right")
        lo, hi = first.reshape(lo.shape), jnp.maximum(last, first).reshape(hi.shape)
    return (lo[..., 0], hi[..., 0]) if count == 1 else (lo, hi)


def valid_ids(query_ids: jax.Array | None, key_ids: jax.Array | None, valid: jax.Array, batch: int,
              queries: int) -> tuple[jax.Array, jax.Array]:
    """Keep the ids of keys marked by `valid` `[B, K]` or `[B, H, K]`: a key's own id where it
    is valid, else 0, which no query matches; without documents every query and valid key 1."""
    if query_ids is None or key_ids is None:
        return jnp.ones((batch, queries), jnp.int32), valid.astype(jnp.int32)
    if valid.ndim == 3:
        key_ids = key_ids[:, None]
    return query_ids, jnp.where(valid, key_ids, jnp.zeros((), key_ids.dtype))


def _least_after(places: jax.Array, ids: jax.Array | None) -> jax.Array:
    """Each of `places` `[B, K]`, in document order, as the least place at or after it in its document's run
    of equal `ids` (the whole row without them): the places themselves where they never decrease along a
    document, and never decreasing however a padding slot was placed."""
    if places.shape[1] == 0:
        return places
    # A run's last key, where the reversed scan starts again.
    # Placed as the row's places are (an Explicit mesh's rows split).
    changes = jnp.zeros_like(places[:, 1:], bool) if ids is None else ids[:, 1:] != ids[:, :-1]
    ends = jnp.concatenate([changes, jnp.ones_like(places[:, :1], bool)], axis=1)

    def least(left, right):
        return jnp.where(right[1], right[0], jnp.minimum(left[0], right[0])), left[1] | right[1]

    return jax.lax.associative_scan(least, (places, ends), reverse=True, axis=1)[0]


def widened_places(positions: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """The queries' and keys' places in one integer dtype that holds both, in which a window's bounds move
    (`moved_places`): a bound past the narrower one's range is still a place the other may hold. A signed
    and an unsigned dtype that no enabled integer dtype holds both of (int64 beside uint64; int32 beside
    uint32 without x64), whose promotion would leave integers or narrow one, are refused for one dtype."""
    query_places, key_places = (jnp.asarray(places) for places in positions)
    ranges = [jnp.iinfo(places.dtype) for places in (query_places, key_places)]
    least, largest = min(int(bounds.min) for bounds in ranges), max(int(bounds.max) for bounds in ranges)
    for wide in map(jnp.dtype, ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")):
        holds = jnp.iinfo(wide)
        enabled = jax.dtypes.canonicalize_dtype(wide) == wide
        if enabled and int(holds.min) <= least and largest <= int(holds.max):
            return query_places.astype(wide), key_places.astype(wide)
    raise ValueError(f"query places of {query_places.dtype} and key places of {key_places.dtype} share no "
                     "integer dtype that holds both: pass them in one")


def moved_places(places: jax.Array, by: int) -> jax.Array:
    """`places` moved by `by`, exactly, in their own integer dtype, held at its least and largest rather
    than wrapping: a window's bound past either end of the dtype keeps every place on that side. The move
    runs on the places' distances from the dtype's least, unsigned, which hold any shift a window makes."""
    limits = jnp.iinfo(places.dtype)
    span = int(limits.max) - int(limits.min)
    if by == 0:
        return places
    if abs(by) > span:
        return jnp.full(places.shape, limits.min if by < 0 else limits.max, places.dtype)
    word = jnp.dtype(f"uint{8 * places.dtype.itemsize}")

    def unsigned(value: int) -> jax.Array:
        return jnp.asarray(value, word)

    flip = unsigned(-int(limits.min))
    # A signed place's distance from the least is its two's complement word with the sign bit flipped.
    distance = jax.lax.bitcast_convert_type(places, word) ^ flip
    if by < 0:
        moved = jnp.where(distance < unsigned(-by), unsigned(0), distance - unsigned(-by))
    else:
        moved = jnp.where(distance > unsigned(span - by), unsigned(span), distance + unsigned(by))
    return jax.lax.bitcast_convert_type(moved ^ flip, places.dtype)




def key_words(keys: int) -> int:
    """The words holding `keys` keys' bits (`KeyBits`), 32 keys a word: the words Rime's attention reads of
    a call's keys, its launch's bits operand `[B, ceil(K / 32), Q]` as its kernel's ABI states it. A
    selection writing as many (`sparse_selection.selected_bits`) hands a call its bits with no pad or slice
    between them and the kernel; a word past them failed that ABI, and Rime declined every such call."""
    return -(-keys // 32)


def worded(bits: jax.Array, words: int) -> jax.Array:
    """Packed keys' bits `[B, W, Q]` at `words` words: as they are where they hold as many, else their first
    `words`, or past their own none set."""
    held = bits.shape[1]
    if held == words:
        return bits
    return bits[:, :words] if held > words else jnp.pad(bits, ((0, 0), (0, words - held), (0, 0)))


def _named_ids(segment_ids, key_value_seq_lengths, key_value_seq_starts, block_groups, image_groups,
               key_valid, key_runs, places, query_slots) -> list:
    """A call's visibility coordinates, each beside the name of each of its dimensions (`_query_plan`'s), as
    their schema names them by rank (`_form`), which their placement reads alike (`_coordinates_laid`)."""
    documents = tuple(segment_ids) if isinstance(segment_ids, CrossDocuments) else (None, segment_ids)
    pair = places if isinstance(places, tuple) else (None, places)
    packed = isinstance(key_runs, KeyBits)
    coordinates = ((key_value_seq_lengths, "row"), (key_value_seq_starts, "row"), (documents[0], "queries"),
                   (documents[1], "keys"), (block_groups, "keys"), (image_groups, "keys"),
                   (key_valid, "validity"), (query_slots, "queries"), (pair[0], "queries"), (pair[1], "keys"),
                   (key_runs.words if packed else key_runs, "words" if packed else "runs"))
    return [(x, _form(kind, jnp.ndim(x))) for x, kind in coordinates if x is not None]


def _form(kind: str, ndim: int) -> tuple[str | None, ...]:
    """The names of a visibility coordinate's `ndim` dimensions by its `kind` (row 21518), its trailing ones
    where it has fewer: a row's lengths or starts (`row`, `[B]`, a scalar every row's), a key side (`keys`,
    `[B, K]` or every row's `[K]`), a query side (`queries`, `[B, Q]`), key validity (`validity`, `[K]`,
    `[B, K]` or by query head `[B, H, K]`), runs of keys (`runs`, `[B, Q, R, 2]`, `[Q, R, 2]` or `[R, 2]`)
    and packed bits' words (`words`, `[B, W, Q]`): `rows`, `queries` and a query head's `heads` (as they
    lie, `_spec_on`), None a key's, a run's or a word's, the one schema of the spans' plan and placement."""
    if ndim == 0:
        return ()
    return {"row": ("rows",), "keys": ("rows", None), "queries": ("rows", "queries"),
            "validity": ("rows", "heads", None) if ndim == 3 else ("rows", None),
            "runs": ("rows", "queries", None, None), "words": ("rows", None, "queries")}[kind][-ndim:]


def visibility_rows(*, segment_ids=None, key_value_seq_lengths=None, key_value_seq_starts=None,
                    block_groups=None, image_groups=None, key_valid=None, key_runs=None, places=None,
                    query_slots=None) -> int:
    """The batch shared by the visibility coordinates (`_named_ids`)."""
    named = _named_ids(segment_ids, key_value_seq_lengths, key_value_seq_starts, block_groups, image_groups,
                       key_valid, key_runs, places, query_slots)
    return int(np.broadcast_shapes(*(jnp.shape(x)[:1] for x, names in named if names[:1] == ("rows",)),
                                   (1,))[0])


def _query_plan(named: list) -> jax.sharding.NamedSharding | None:
    """The one placement of a call's bounds `[B, Q]`: its rows and its queries as the arrays `named` (each
    beside the name of each of its dimensions, `rows`, `queries` or None) lie on an Explicit mesh, each split
    as the first array splitting it splits it, an axis the rows take the queries' no more
    (`mesh.named_partitions`' `first`, the placement every read of the bounds takes, `sharding.row_shards`),
    None off one. Where `spans` lays each query's index, slot and documents."""
    from dew.mesh import named_partitions

    found = named_partitions(named, ("rows", "queries"), first=True)
    if found is None:
        return None
    mesh, entries = found
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*entries))


def _spec_on(plan: jax.sharding.NamedSharding, x, names: tuple) -> jax.sharding.PartitionSpec:
    """The spec of `x` at `plan` (`_query_plan`) by its dimensions' `names`: its rows and queries as the plan
    splits them; a dimension of another name (a query head's) on the axes it lies on that the plan's are not
    (`mesh.placed_once`); every other dimension, and one of a single entry (a row every row shares), whole."""
    held = dict(zip(("rows", "queries"), spec_partitions(plan.spec, 2), strict=True))
    taken = {axis for axes in held.values() for axis in mesh_axes(axes)}
    placed = explicit_placement(jax.typeof(x))
    stood = spec_partitions(placed.spec, jnp.ndim(x)) if placed is not None else (None,) * jnp.ndim(x)

    def entry(name, size: int, own):
        if size == 1 or name is None:
            return None
        if name in held:
            return held[name]
        return placed_once([own], taken)[0]

    return jax.sharding.PartitionSpec(*(entry(name, size, own) for name, size, own
                                        in zip(names, jnp.shape(x), stood, strict=True)))


def _laid(plan: jax.sharding.NamedSharding | None, x: jax.Array,
          names: tuple[str | None, ...] = ("rows", "queries")) -> jax.Array:
    """`x`, a call's rows by its queries `[B, Q]` or by its keys (`names` `("rows", None)`, the keys whole),
    at `plan` (`_query_plan`); itself off one."""
    if plan is None:
        return x
    spec = _spec_on(plan, x, names)
    return jax.sharding.reshard(x, jax.sharding.NamedSharding(plan.mesh, spec))


def _coordinate_laid(plan: jax.sharding.NamedSharding | None, x, kind: str):
    """A call's coordinate `x` of `kind` (None for none) at `plan` (`_laid`), its dimensions named as its
    schema names them by rank (`_form`): a key side every row shares `[K]` whole over its keys, as a key
    side of each row's is."""
    if x is None:
        return None
    x = jnp.asarray(x)
    return _laid(plan, x, _form(kind, x.ndim))


def _sides_laid(plan: jax.sharding.NamedSharding | None,
                sides: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """A call's query side `[B, Q]` and key side `[B, K]` (its documents, its places) at `plan`
    (`_query_plan`): the queries' as they lie, the keys' whole over the keys at the queries' rows, which a
    sort, search or gather in document order reads along."""
    return _laid(plan, sides[0]), _laid(plan, sides[1], ("rows", None))


def key_spans(query_length: int, key_length: int, causal: bool, sliding_window: int | None,
              segment_ids=None, key_value_seq_lengths=None, key_value_seq_starts=None, *, block_groups=None,
              image_groups=None, key_valid=None, key_runs=None, places=None, chunk: int | None = None,
              query_slots=None, rows: int | None = None) -> KeySpans:
    """The keys each query of a call sees as Rime's spans (`spans`), from the
    coordinates `scaled_dot_product_attention` takes: causality, a window, a chunk of `chunk` places
    (`chunk_mask`), documents (`CrossDocuments` aligned to their last keys), key lengths and starts, block
    and image groups, the keys' validity `key_valid` (`[B, K]`, or `[B, H, K]` by query head, one head's
    being every head's), and each query's key runs `key_runs`
    `[B, Q, R, 2]`, every row's `[Q, R, 2]` or every query's `[R, 2]`, whose union it may see
    (`spans`'s `runs`), its rows taken from the leading axis of the 4-D form alone so a shared
    form's queries or runs are never misread as rows, or that union packed (`KeyBits`, `[B, W, Q]`
    or every row's `[1, W, Q]`). `places` `[B, S]` are a call's own
    tokens' places a window or a chunk counts by (`counted_places`), by default their indices, or a pair,
    its queries' `[B, Q]` and its keys' `[B, K]`. `query_slots` `[B, Q]` are the queries' own keys in a
    cache call, -1 for padding (`spans`' `slots`). `rows` is the call's batch, by default the
    coordinates' own, or one where none carries it, which every row shares."""
    pair = places if isinstance(places, tuple) else (places, places)
    packed = isinstance(key_runs, KeyBits)
    if packed:
        words = key_runs.words
        if (jnp.ndim(words) != 3 or words.shape[2] != query_length
                or words.shape[1] < key_words(key_length)
                or jnp.dtype(words.dtype) != jnp.dtype(jnp.int32)):
            raise ValueError(f"key bits of shape {jnp.shape(words)} and dtype {words.dtype} are no int32 "
                             f"[B, W, Q] of {query_length} queries and at least "
                             f"{key_words(key_length)} words")
    elif key_runs is not None:
        shape = jnp.shape(key_runs)
        queries = {4: shape[1:2], 3: shape[:1], 2: (query_length,)}.get(len(shape))
        bad_dtype = not jnp.issubdtype(key_runs.dtype, jnp.integer)
        if shape[-1:] != (2,) or queries != (query_length,) or bad_dtype:
            raise ValueError(f"key_runs of shape {shape} and dtype {key_runs.dtype} is none of the integer "
                             f"[B, Q, R, 2], [Q, R, 2] or [R, 2] over the call's {query_length} queries")
    if rows is None:
        rows = visibility_rows(segment_ids=segment_ids, key_value_seq_lengths=key_value_seq_lengths,
                               key_value_seq_starts=key_value_seq_starts, block_groups=block_groups,
                               image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
                               places=places, query_slots=query_slots)
    lengths, starts = (None if x is None else jnp.asarray(x, jnp.int32)
                       for x in (key_value_seq_lengths, key_value_seq_starts))
    positions = None
    if pair[0] is not None and pair[1] is not None:
        positions = (jnp.broadcast_to(jnp.atleast_2d(pair[0]), (rows, query_length)),
                     jnp.broadcast_to(jnp.atleast_2d(pair[1]), (rows, key_length)))
    slots = None if query_slots is None else jnp.broadcast_to(query_slots, (rows, query_length))
    if packed:
        runs = dataclasses.replace(key_runs, words=jnp.broadcast_to(key_runs.words,
                                                                    (rows, *key_runs.words.shape[1:])))
    else:
        runs = None if key_runs is None else jnp.broadcast_to(
            key_runs, (rows, query_length, *jnp.shape(key_runs)[-2:]))
    return spans(query_length, key_length, rows, causal=causal, sliding_window=sliding_window,
                          chunk=chunk, positions=positions, segment_ids=segment_ids, lengths=lengths,
                          starts=starts, block_groups=block_groups, image_groups=image_groups,
                          valid=key_valid, runs=runs, slots=slots)


def by_key_head(read, spans: KeySpans):
    """`read(spans)` with a query-head axis second: each query head's own where the key ids are each one's
    (`[B, H, K]`), else one shared (`[B, 1, ...]`)."""
    if spans.key_ids is None or spans.key_ids.ndim == 2:
        return read(spans)[:, None]
    return jax.vmap(lambda ids: read(dataclasses.replace(spans, key_ids=ids)),
                    in_axes=1, out_axes=1)(spans.key_ids)


def visibility_mask(query_length: int, key_length: int, causal: bool, sliding_window: int | None, mask=None,
                    segment_ids=None, key_value_seq_lengths=None, key_value_seq_starts=None, *,
                    block_groups=None, image_groups=None, key_valid=None, key_runs=None,
                    places=None, chunk: int | None = None, query_slots=None) -> jax.Array:
    """The keys each query sees, `[B or 1, H or 1, Q, K]`: the call's spans (`key_spans`) as a mask
    (`dense`), narrowed by `mask`. It is the mask a call's coordinates mean on the paths
    whose kernel does not read them all."""
    spans = key_spans(query_length, key_length, causal, sliding_window, segment_ids,
                      key_value_seq_lengths, key_value_seq_starts, block_groups=block_groups,
                      image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
                      places=places, chunk=chunk, query_slots=query_slots)
    seen = by_key_head(dense, spans)
    return seen if mask is None else jnp.logical_and(seen, mask)


def reaching_rows(key_length: int, sliding_window: int | None) -> int | None:
    """How many leading query rows see a key, by positions alone, a number a trace reads as it traces: under
    a causal window the rows up to the keys' last plus the w - 1 a window keeps before its row
    (`window_sides`), each later one's window ending before the keys do; None where every row does (no
    window, causality keeping key 0 in every row's reach); none of a call of no keys. A call with no mask,
    key bounds, key validity, counted places or another sequence's documents sees what this says
    (`visible_rows`)."""
    if int(key_length) == 0:
        return 0
    if sliding_window is None:
        return None
    before, _ = window_sides(causal=True, sliding_window=sliding_window)
    # Python's integers: a NumPy window's width plus the keys wraps in its fixed width.
    return int(key_length) + int(before)


def visible_rows(query_length: int, key_length: int, causal: bool, sliding_window: int | None,
                 mask=None, segment_ids=None, key_value_seq_lengths=None,
                 key_value_seq_starts=None, *, block_groups=None, image_groups=None, key_valid=None,
                 key_runs=None, places=None, query_slots=None) -> jax.Array | None:
    """Whether each query row sees a key, `[B or 1, Q, H or 1, 1]` over the
    output, or None where every row does.

    A row that sees no key reads nothing, so attention gives it exactly zero
    on every implementation (`scaled_dot_product_attention`): a softmax over
    no keys has no value, and a kernel left to it returns the mean of the
    values or, in Splash's backward, gradients from a uniform weight over
    masked keys. The call's spans decide a row (`reads`); an
    explicit mask is reduced over its keys, folded with them
    (`visibility_mask`). Without a mask, key bounds, key validity, counted
    places or another sequence's documents, a row sees its own key where the keys reach it,
    which the program knows as it traces, unless it is a packed row's padding.
    """
    if (mask is None and key_value_seq_lengths is None and key_value_seq_starts is None and key_valid is None
            and key_runs is None and places is None and query_slots is None
            and not isinstance(segment_ids, CrossDocuments)):
        # A call's own documents keep each row's own key, and block and image groups only add keys beside it.
        reaching = reaching_rows(key_length, sliding_window)
        reach = (None if reaching is None or query_length <= reaching
                 else np.arange(query_length)[None] < reaching)
        if segment_ids is None:
            return None if reach is None else jnp.asarray(reach)[:, :, None, None]
        documented = jnp.asarray(segment_ids) != 0
        return (documented if reach is None else jnp.asarray(reach) & documented)[:, :, None, None]
    if mask is None or jnp.shape(mask)[-1:] == (1,):
        spans = key_spans(query_length, key_length, causal, sliding_window, segment_ids,
                          key_value_seq_lengths, key_value_seq_starts, block_groups=block_groups,
                          image_groups=image_groups, key_valid=key_valid, key_runs=key_runs, places=places,
                          query_slots=query_slots)
        live = jnp.swapaxes(by_key_head(reads, spans), 1, 2)[..., None]
        if mask is None:
            return live
        # A query gate keeps or hides the entire key set.
        gate = jnp.reshape(mask, (1,) * (4 - jnp.ndim(mask)) + jnp.shape(mask))
        return jnp.logical_and(live, jnp.swapaxes(gate, -3, -2))
    seen = jnp.any(visibility_mask(query_length, key_length, causal, sliding_window, mask, segment_ids,
                                   key_value_seq_lengths, key_value_seq_starts, block_groups=block_groups,
                                   image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
                                   places=places, query_slots=query_slots), -1)
    return jnp.swapaxes(seen, -1, -2)[..., None]


def with_key_lengths(mask: jax.Array | None, lengths: jax.Array, key_length: int) -> jax.Array:
    """`mask` narrowed to each row's first `lengths[b]` keys, `[B, 1, 1, K]`
    where there was no mask. This is the mask a `key_value_seq_lengths`
    call means on the paths whose kernel takes no lengths."""
    return visibility_mask(1, key_length, causal=False, sliding_window=None, mask=mask,
                           key_value_seq_lengths=lengths)


def with_key_starts(mask: jax.Array | None, starts: jax.Array | None, key_length: int) -> jax.Array | None:
    """`mask` narrowed to each row's keys from `starts[b]`, `[B, 1, 1, K]` where there was no mask:
    the mask a `key_value_seq_starts` call means on the paths whose kernel takes no starts. None
    starts leave `mask` as it is."""
    if starts is None:
        return mask
    return visibility_mask(1, key_length, causal=False, sliding_window=None, mask=mask,
                           key_value_seq_starts=starts)


def whole_beside[T](query: jax.Array, operands: T) -> T:
    """`operands` (a call's keys, mask, bias, ids or valid keys: any pytree) with no Explicit mesh axis that
    splits `query`'s sequence splitting any of their dimensions, as their types place them
    (`sharding.explicit_spec`): a product or comparison of its queries with whole keys (the QK-Clip probe's
    visibility and logits, `max_attention_logits`) then holds that axis on its queries alone, where operands
    split over it on both free dimensions would place the result on it twice, which no sharding holds. The
    attention itself exchanges its sequence's shards (`sequence_parallel_attention`); `operands` as they lie
    where no Explicit axis splits the queries' sequence."""
    from dew.nn.sharding import explicit_spec, with_partitions

    placed = explicit_spec(query)
    if placed is None:
        return operands
    q_parts = spec_partitions(placed.spec, query.ndim)
    splitting = set(mesh_axes(q_parts[-3])) & set(placed.mesh.explicit_axes)

    def kept(part):
        names = tuple(axis for axis in mesh_axes(part) if axis not in splitting)
        return names or None

    def whole(x):
        held = explicit_spec(x) if isinstance(x, jax.Array) else None
        raw = explicit_placement(jax.typeof(x)) if held is not None else None
        if held is None or raw is None:
            return x
        parts = spec_partitions(raw.spec)
        if not any(splitting & set(mesh_axes(part)) for part in parts):
            return x
        return jax.sharding.reshard(
            x, jax.sharding.NamedSharding(raw.mesh, with_partitions(raw.spec, tuple(map(kept, parts)))))

    return jax.tree.map(whole, operands) if splitting else operands


def max_attention_logits(query: jax.Array, key: jax.Array, *, causal: bool = False,
                         sliding_window: int | None = None,
                         mask: jax.Array | None = None,
                         bias: jax.Array | None = None) -> jax.Array:
    """Return the largest pre-softmax logit per query head: `[batch, heads]`, at least fp32
    (`at_least_fp32` of the operands'), so a float64 model's maxima are float64.

    The logits are the scaled dot products the kernels softmax. Masked
    positions read -inf, so causality and packing never trip the maximum.
    Grouped key heads repeat out to the query heads first, the grouping the
    kernels run. A logit softcap and attention sinks stay out: the clip that
    reads this bounds the raw query-key growth, and a softcapped model bounds
    it already.
    """
    heads = query.shape[-2]
    key, mask, bias = whole_beside(query, (key, mask, bias))
    key = repeat_kv_heads(key, heads)
    scale = 1.0 / math.sqrt(query.shape[-1])
    wide = at_least_fp32(jnp.result_type(query.dtype, key.dtype))
    logits = float32_einsum('...qhd,...khd->...hqk',
                            query.astype(wide) * jnp.asarray(scale, wide),
                            key.astype(wide), precision=operand_precision(wide))
    if bias is not None:
        logits = logits + bias.astype(wide)
    combined = combined_attention_mask(
        query.shape[-3], key.shape[-3], causal, sliding_window, mask)
    if combined is not None:
        logits = jnp.where(combined, logits, -jnp.inf)
    return jnp.max(logits, axis=(-2, -1))
