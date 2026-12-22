"""The masks and biases an attention call reads, from which keys each query sees (`dew.nn.visibility`):
causality, a window, chunks, key lengths and starts (`visibility_mask`, `key_spans`), ALiBi's bias,
and grouped key heads repeated to the query's (`repeat_kv_heads`).
"""

import dataclasses
import math
from typing import TYPE_CHECKING, Self

import jax
import jax.numpy as jnp
import numpy as np

from dew.mesh import mesh_axes

from .documents import CrossDocuments, document_ids
from .precision import at_least_fp32, float32_einsum, operand_precision
from .visibility import same_chunk, window_sides

if TYPE_CHECKING:
    from .kernels.templates import attention as template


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


def alibi_slopes(num_heads: int) -> np.ndarray:
    """BLOOM/Falcon's ALiBi slope of each of `num_heads` heads, float32, as transformers'
    `build_alibi_tensor` computes them: a power-of-two head count's geometric run, and for another
    count the odd powers of the next one's appended, base and powers taken in float32. Lightning
    attention's decay rates follow the same schedule in Python doubles (`lightning_slopes`), as
    MiniMax's source computes them."""
    power = 2 ** math.floor(math.log2(num_heads))
    base = np.float32(2 ** (-(2 ** -(math.log2(power) - 3))))
    slopes = np.power(base, np.arange(1, power + 1, dtype=np.float32))
    if power != num_heads:
        extra = np.float32(2 ** (-(2 ** -(math.log2(2 * power) - 3))))
        slopes = np.concatenate((slopes, np.power(
            extra, np.arange(1, 2 * (num_heads - power), 2, dtype=np.float32))))
    return slopes


def alibi_bias(key_positions, num_heads: int, *, dtype) -> jax.Array:
    """BLOOM/Falcon's per-head linear key-position bias, `[B, H, 1, K]`: each head's slope
    (`alibi_slopes`) times each key's position. Dropping the query's position subtracts one constant
    from every visible logit of that query, which leaves softmax unchanged.
    """
    positions = jnp.atleast_2d(key_positions)
    return (jnp.asarray(alibi_slopes(num_heads))[None, :, None, None]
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
    bit b of word w whether query q may see key `32 w + b`, `W` at least `ceil(K / 32)`, a bit past the keys
    none. `scaled_dot_product_attention`'s `key_runs` given so are the union its runs would state, packed as
    the template's walks read it (queries last, a query block's word one contiguous read): a selection
    builds it at once (`dew.nn.sparse_selection.selected_bits`), no run list or scatter between them. The
    call's other bounds (causality, documents, lengths, starts, validity) still narrow it; it takes no chunk,
    window over places or block and image groups, whose narrowings read runs. Every route but the template
    writes out its mask (`template.dense`). `documented` bits already hold the call's documents, each set
    for a key of the query's own document alone (`selected_bits` given them), so the template's walks read
    no ids beside them (`template.spans`, which narrows any bits by the call's key validity itself).
    `bounded` bits already lie within the call's causality, documents and key validity besides (a selection
    formed within them, `dew.nn.qsa.qsa_bits`): `template.spans` narrows them by the lengths and starts a
    call gives alone, so its walks read the words as they were written, no pass over them between."""

    words: jax.Array
    documented: bool = dataclasses.field(default=False, metadata={"static": True})
    bounded: bool = dataclasses.field(default=False, metadata={"static": True})

    def over(self, keys: int) -> Self:
        """These bits of a call over `keys` keys, none set past their own: a selection formed over the slots a
        cached call's rows reach (`dew.nn.kv_cache.reaching`), read against a cache whose keys lie whole."""
        from .kernels.templates import attention as template

        words = template.key_words(keys)
        return self if self.words.shape[1] >= words else dataclasses.replace(
            self, words=template.worded(self.words, words))


def key_spans(query_length: int, key_length: int, causal: bool, sliding_window: int | None,
              segment_ids=None, key_value_seq_lengths=None, key_value_seq_starts=None, *, block_groups=None,
              image_groups=None, key_valid=None, key_runs=None, places=None, chunk: int | None = None,
              query_slots=None, rows: int | None = None) -> "template.KeySpans":
    """The keys each query of a call sees as the template's spans (`template.spans`), from the
    coordinates `scaled_dot_product_attention` takes: causality, a window, a chunk of `chunk` places
    (`chunk_mask`), documents (`CrossDocuments` aligned to their last keys), key lengths and starts, block
    and image groups, and the keys' validity `key_valid` `[B, K]`, and each query's key runs `key_runs`
    `[B, Q, R, 2]`, every row's `[Q, R, 2]` or every query's `[R, 2]`, whose union it may see
    (`template.spans`'s `runs`), its rows taken from the leading axis of the 4-D form alone so a shared
    form's queries or runs are never misread as rows, or that union packed (`KeyBits`, `[B, W, Q]`
    or every row's `[1, W, Q]`). `places` `[B, S]` are a call's own
    tokens' places a window or a chunk counts by (`counted_places`), by default their indices, or a pair,
    its queries' `[B, Q]` and its keys' `[B, K]`. `query_slots` `[B, Q]` are the queries' own keys in a
    cache call, -1 for padding (`template.spans`' `slots`). `rows` is the call's batch, by default the
    coordinates' own, or one where none carries it, which every row shares."""
    from .kernels.templates import attention as template

    pair = places if isinstance(places, tuple) else (places, places)
    packed = isinstance(key_runs, KeyBits)
    if packed:
        words = key_runs.words
        if (jnp.ndim(words) != 3 or words.shape[2] != query_length
                or words.shape[1] < template.key_words(key_length)
                or jnp.dtype(words.dtype) != jnp.dtype(jnp.int32)):
            raise ValueError(f"key bits of shape {jnp.shape(words)} and dtype {words.dtype} are no int32 "
                             f"[B, W, Q] of {query_length} queries and at least "
                             f"{template.key_words(key_length)} words")
    elif key_runs is not None:
        shape = jnp.shape(key_runs)
        queries = {4: shape[1:2], 3: shape[:1], 2: (query_length,)}.get(len(shape))
        bad_dtype = not jnp.issubdtype(key_runs.dtype, jnp.integer)
        if shape[-1:] != (2,) or queries != (query_length,) or bad_dtype:
            raise ValueError(f"key_runs of shape {shape} and dtype {key_runs.dtype} is none of the integer "
                             f"[B, Q, R, 2], [Q, R, 2] or [R, 2] over the call's {query_length} queries")
    if rows is None:
        # The batch the coordinates broadcast to: a row's lengths and starts `[B]`, every other one's
        # leading axis where it has a row axis.
        rowed = [None if segment_ids is None else document_ids(segment_ids)[0], block_groups, image_groups,
                 key_valid, pair[0], query_slots]
        batches = [(jnp.shape(x)[0],) for x in (key_value_seq_lengths, key_value_seq_starts) if x is not None]
        batches += [(jnp.shape(x)[0],) for x in rowed if x is not None and jnp.ndim(x) >= 2]
        runs_rows = (key_runs.words.shape[0] if packed else jnp.shape(key_runs)[0]
                     if key_runs is not None and jnp.ndim(key_runs) == 4 else None)
        batches += [] if runs_rows is None else [(runs_rows,)]
        rows = int(np.broadcast_shapes(*batches, (1,))[0])
    lengths, starts = (None if x is None else jnp.asarray(x, jnp.int32)
                       for x in (key_value_seq_lengths, key_value_seq_starts))
    positions = None
    if pair[0] is not None and pair[1] is not None:
        positions = (jnp.broadcast_to(jnp.atleast_2d(pair[0]), (rows, query_length)),
                     jnp.broadcast_to(jnp.atleast_2d(pair[1]), (rows, key_length)))
    valid = None if key_valid is None else jnp.broadcast_to(key_valid, (rows, key_length))
    slots = None if query_slots is None else jnp.broadcast_to(query_slots, (rows, query_length))
    if packed:
        runs = dataclasses.replace(key_runs, words=jnp.broadcast_to(key_runs.words,
                                                                    (rows, *key_runs.words.shape[1:])))
    else:
        runs = None if key_runs is None else jnp.broadcast_to(
            key_runs, (rows, query_length, *jnp.shape(key_runs)[-2:]))
    return template.spans(query_length, key_length, rows, causal=causal, sliding_window=sliding_window,
                          chunk=chunk, positions=positions, segment_ids=segment_ids, lengths=lengths,
                          starts=starts, block_groups=block_groups, image_groups=image_groups, valid=valid,
                          runs=runs, slots=slots)


def visibility_mask(query_length: int, key_length: int, causal: bool, sliding_window: int | None, mask=None,
                    segment_ids=None, key_value_seq_lengths=None, key_value_seq_starts=None, *,
                    block_groups=None, image_groups=None, key_valid=None, key_runs=None,
                    places=None, chunk: int | None = None, query_slots=None) -> jax.Array:
    """The keys each query sees, `[B or 1, 1, Q, K]`: the call's spans (`key_spans`) as a mask
    (`template.dense`), narrowed by `mask`. It is the mask a call's coordinates mean on the paths
    whose kernel does not read them all."""
    from .kernels.templates import attention as template

    seen = template.dense(key_spans(query_length, key_length, causal, sliding_window, segment_ids,
                                    key_value_seq_lengths, key_value_seq_starts, block_groups=block_groups,
                                    image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
                                    places=places, chunk=chunk, query_slots=query_slots))[:, None]
    return seen if mask is None else jnp.logical_and(seen, mask)


def reaching_rows(key_length: int, sliding_window: int | None) -> int | None:
    """How many leading query rows see a key, by positions alone, a number a trace reads as it traces: under
    a causal window the rows up to the keys' last plus the w - 1 a window keeps before its row
    (`window_sides`), each later one's window ending before the keys do; None where every row does (no
    window, causality keeping key 0 in every row's reach); none of a call of no keys. A call with no mask,
    key bounds, key validity, counted places or another sequence's documents sees what this says
    (`visible_rows`), and a recognized program's call is read by it (`dew.algebra.recognize`)."""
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
    masked keys. The call's spans decide a row (`template.reads`); an
    explicit mask is reduced over its keys, folded with them
    (`visibility_mask`). Without a mask, key bounds, key validity, counted
    places or another sequence's documents, a row sees its own key where the keys reach it,
    which the program knows as it traces, unless it is a packed row's padding.
    """
    from .kernels.templates import attention as template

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
    if mask is None:
        spans = key_spans(query_length, key_length, causal, sliding_window, segment_ids,
                          key_value_seq_lengths, key_value_seq_starts, block_groups=block_groups,
                          image_groups=image_groups, key_valid=key_valid, key_runs=key_runs, places=places,
                          query_slots=query_slots)
        return template.reads(spans)[:, :, None, None]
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
    from dew.nn.sharding import explicit_placement, explicit_spec, spec_partitions, with_partitions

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
