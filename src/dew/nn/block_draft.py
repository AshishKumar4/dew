"""A block drafter over a target's fused taps, with a recurrent Markov head: Inkling 2's multi-token
prediction draft (the release's `mtp_config` and `mtp.safetensors`), as vLLM runs it (vllm-project/vllm,
model_executor/models/inkling2/nvidia/dspark.py, its ops/dspark.py kernels and its speculator.py).

The target records the residual each tapped visit of its layers is handed (`MarkovBlockDraft.taps`: a visit
is one run of a layer in the forward's order, a looped block's layers visited once a pass; under depth
residuals the partial block) and, as its last tap, its final norm's output. Each draft layer reads the taps
mixed by its own softmax weights and normed (`fused_taps`, vLLM's `mix_rmsnorm`), projected to its context
keys and values at each token's place. A draft is a block of `block_size` places after the context: the
drawn token (the anchor, embedded as the target's first layer reads it) and `block_size - 1` copies of a
learned mask embedding, through pre-norm layers whose queries read the whole block and the context before
it, a local layer its last `window` places alone. Each mask place's final states are scored by the target's
head beside a correction the Markov head adds: a gated cell over `markov_rank` features, stepped from zero
along the block, fed the token drafted before (the anchor first) and the place's states beside the mix of
the last context token's taps, its latent read out through a projection to the stream (`hidden_out`) and
the target's head: folded into the head's rows once a block where the head is linear in the states it reads,
or once a snapshot in float64 where a server holds the fold, as vLLM folds it (`Inkling2MarkovHead.fold`),
else by scoring each correction.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.typing import Dtype, PrecisionLike

from dew._rime.composites import attention as rime_attention
from dew.layout import prefix_sum
from dew.nn.activations import logistic, silu
from dew.nn.attention import chosen_attention, scaled_dot_product_attention
from dew.nn.attention_masks import KeySpans
from dew.nn.categorical import parted_softmax
from dew.nn.dense import Dense, watched_or_owned
from dew.nn.kernels.generation import Choice, backend, route
from dew.nn.kernels.selection import Refusal
from dew.nn.kv_cache import (
    CURSOR,
    CacheSpec,
    KVCache,
    KVSpec,
    KVStore,
    Opened,
    cache_positions,
    cache_variables,
    compute_dtype,
    cursor,
    kept,
    unpaged,
)
from dew.nn.kv_formats import rotated
from dew.nn.norms import RMSNorm
from dew.nn.precision import (
    at_least_fp32,
    capped_logits,
    float32_dot_general,
    float32_einsum,
    operand_precision,
    rounded_to,
    rounds_to_bf16,
    widened,
)
from dew.nn.protocols import OutputTable, ProjectionGroup, declared_groups
from dew.nn.rope import rotary_freqs, rotate

CARRIED = 'taps'
"""The drafter's cache leaf holding each row's mix of its last context token's taps (the Markov head's
context, vLLM's `f_rnn`), under its holder (`Carried`)."""

VISITS_SKIPPED = ("a count of passes given per call fewer than its block drafter's taps' last visit runs "
                  "in (`fewest_passes`) skips a visit they name in the loop's order "
                  "(`CausalTransformer.visits`)")
"""Why a forward recording a Markov block drafter's context runs no fewer passes than its taps' last tapped
visit of a looped layer runs in (`looping._refuse_count`), and a decode drafting with one refuses such a
request as it is asked (`dew.sampling.text.passes_floor`)."""


@struct.dataclass
class CheckedPasses:
    """Each row's count of a looped target's passes (`counts`, `[B]`), every one checked no fewer than
    `floor` as its request was admitted (`dew.sampling.text.passes_floor`): a decode's, which its forwards
    take as their `loop_passes`. The floor is a static field, so a program traced at one floor is traced
    again at another or for a raw count, whose values a trace does not know: a forward recording a Markov
    block drafter's context refuses a raw traced count where its taps need more than the first pass
    (`looping._refuse_count`), as a row below the floor would record a skipped pass's visit as its tap
    (row 17499's review)."""

    counts: jax.Array | np.ndarray
    floor: int = struct.field(pytree_node=False)


class Draft(NamedTuple):
    """A drafting pass's block: `tokens` `[B, K + 1]` the drawn token then the K drafted, `logits` `[B, K,
    vocab]` the scores each drafted token was chosen from, and `confidence` `[B, K]` each one's acceptance
    score where the drafter has a confidence head (DSpark's), else None."""

    tokens: jax.Array
    logits: jax.Array
    confidence: jax.Array | None


@dataclasses.dataclass(frozen=True)
class MarkovBlockDraft:
    """The drafter, by the release's `mtp_config`: `layers` (num_hidden_layers) draft layers of `num_heads`
    query and `num_kv_heads` key heads `head_dim` wide under a NeoX rotary at `rope_theta`, their gated MLPs
    `mlp_features` wide, their norms at `norm_eps`; `local_layers` (local_layer_ids) reading their last
    `window` (sliding_window_size) context places, the others all; a block of `block_size` places, the
    anchor and its masks; `taps` (target_layer_ids), the target's visits it reads in order, the last the
    target's visit count, standing for its final norm's output; and a Markov head of `markov_rank`."""

    layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    mlp_features: int
    block_size: int
    taps: tuple[int, ...]
    markov_rank: int
    rope_theta: float
    norm_eps: float
    local_layers: tuple[int, ...] = ()
    window: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'taps', tuple(int(tap) for tap in self.taps))
        object.__setattr__(self, 'local_layers', tuple(int(layer) for layer in self.local_layers))
        if self.layers < 1 or self.block_size < 2 or len(self.taps) < 2 or self.markov_rank < 1:
            raise ValueError("a Markov block drafter drafts a block of the drawn token and a mask or more "
                             "through a layer or more, from a target visit or more beside the target's final "
                             "states, through a Markov head of a rank of one or more")
        if list(self.taps) != sorted(set(self.taps)) or self.taps[0] < 0:
            raise ValueError(f"a block drafter's taps are distinct visits in the target's order, got "
                             f"{self.taps}")
        outside = sorted(set(self.local_layers) - set(range(self.layers)))
        if outside:
            raise ValueError(f"the block drafter's local layers {outside} are outside its {self.layers}")
        if bool(self.local_layers) != (self.window is not None and self.window > 0):
            raise ValueError("a block drafter's local layers read a window of places, and its window is "
                             "its local layers'")
        if self.num_heads % self.num_kv_heads or self.head_dim % 2:
            raise ValueError("the block drafter's query heads group over its key heads, each rotated in "
                             "pairs of channels")

    @property
    def visits(self) -> tuple[int, ...]:
        """The tapped visits whose residual the target records; the last tap is its final states."""
        return self.taps[:-1]


def fewest_passes(draft: MarkovBlockDraft, order: Sequence[int], repeats: Callable[[int], bool]) -> int:
    """The fewest passes of a loop whose forward records every visit `draft`'s taps name, `order` the
    target's visits (`CausalTransformer.visits`): a tapped visit of a layer the loop repeats (`repeats`) is
    its run among that layer's, the pass it runs in, so one past it; a layer the loop runs once runs at every
    count (row 17499)."""
    return max([1, *(run + 1 for layer, run in tapped(order, draft.visits) if repeats(layer))])


def tapped(order: Sequence[int], visits: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Each of `visits`' layer and its run among that layer's, by `order`, the layer each visit runs
    (`CausalTransformer.visits`): where its record lies among those the layer appends."""
    return tuple((order[visit], order[:visit].count(order[visit])) for visit in visits)


def fused_taps(taps, weights, norm: nn.Module):
    """The target's taps `[..., T * D]` summed by `weights` `[T]` and normed (`norm`), in at least fp32
    and rounded once to the taps' dtype: vLLM's `mix_rmsnorm` (ops/dspark.py)."""
    wide = at_least_fp32(taps.dtype)
    split = taps.reshape(*taps.shape[:-1], weights.shape[0], -1).astype(wide)
    return norm(jnp.sum(split * weights.astype(wide)[:, None], axis=-2)).astype(taps.dtype)


def added_norm(norm: nn.Module, x, residual) -> tuple[jax.Array, jax.Array]:
    """The stream `residual + x`, summed in at least fp32 and rounded to the stream's dtype, and `norm` of
    the unrounded sum in `x`'s: FlashInfer's `fused_add_rmsnorm`, as vLLM's draft adds and norms."""
    summed = widened(residual) + widened(x)
    return summed.astype(residual.dtype), norm(summed).astype(x.dtype)


class Context(NamedTuple):
    """A draft layer's context as given: its keys and values `[B, M, kv_heads, head_dim]`, the slots a block
    after it sees `[B, M]`, None where it sees every one, and each row's anchor's place `[B]`, its count of
    context tokens."""

    keys: jax.Array
    values: jax.Array
    seen: jax.Array | None
    anchor: jax.Array

    def attended(self, query, keys, values, precision: PrecisionLike) -> jax.Array:
        """A block's `query` `[B, K, H, D]` over this context and the block's own `keys` and `values` `[B, K,
        KV, D]` (`read_beside`)."""
        return read_beside(query, (self.keys, keys), (self.values, values), self.seen, precision)


@dataclasses.dataclass(frozen=True)
class StoredContext:
    """A draft layer's cached context where it lies, in its `store`: each row's first slots, as many as its
    count of context tokens `anchor` `[B]` or as a ring holds, each a place a block after it sees
    (`ContextStore`)."""

    store: KVStore
    anchor: jax.Array

    def attended(self, query, keys, values, precision: PrecisionLike) -> jax.Array:
        """`Context.attended` over the store: where Rime's decode takes the list, the launch walks each row's
        slots in place and goes on from the block's own softmax (`block_state`), so no page is copied out and
        the output rounds once, after both. A merge of two finished attentions would round the context's to
        the query's dtype first. A row of no context is its block's alone, the launch walking no key of it.
        A list Rime declines, and any other kernel the run names, reads the slots the call reaches gathered
        (`read_beside`), which says why."""
        store, count = self.store, jnp.minimum(self.anchor, self.store.keys_read)
        # A launch reads 16-bit queries alone (`kv_cache.RIME_READS`), whose products are whole in fp32 at any
        # `precision`; a wider block's are the gathered read's, at its own.
        named, declined = chosen_attention(), None
        if named in ('auto', 'rime') and (
                declined := store.list_refusal(query, None, None, carried=True)) is None:
            route(Choice.ATTENTION, kernel='rime', forced=None if named == 'auto' else named)
            ends = jnp.broadcast_to(count[:, None], query.shape[:2])
            spans = KeySpans(jnp.zeros_like(ends), ends, None, None, keys=store.keys_read)
            turned = query if store.rotation is None else rotated(query, store.rotation)
            return store.attend_rows(turned, spans, None, None,
                                     carried=block_state(query, keys, values, precision))
        held, stored = store.read(cut=True)
        return read_beside(query, (store.plain(held), keys), (stored, values),
                           jnp.arange(held.shape[1]) < count[:, None], precision, declined, count)


class ContextStore(nn.Module):
    """A draft layer's cached context: each row's keys and values in a store of its own (`KVSpec`), its
    cursor each row's count of context tokens. A local layer's (`window`) holds its last `window` places
    alone, a ring each place written at its place modulo the window, so its first slots fill in order and
    then hold the latest places alone: its keys rotated at their places as they are written, it reads no
    place a window refuses and keeps no store a row's whole capacity long (row 13541)."""

    kv_cache: KVCache
    capacity: int
    kv_heads: int
    head_dim: int
    window: int | None = None

    @nn.nowrap
    def slots(self) -> int:
        """The slots each row's store holds: its window's where it has one, else the capacity."""
        return self.capacity if self.window is None else min(self.window, self.capacity)

    @nn.nowrap
    def spec(self, rows: int, dtype: jnp.dtype) -> KVSpec:
        """Its store: the cache's own layout, a window's ring unpaged (`unpaged`, its format kept), whose
        length no page size need divide."""
        layout = self.kv_cache if self.window is None else unpaged(self.kv_cache)
        return KVSpec(layout, rows, self.slots(), self.kv_heads, self.head_dim, dtype)

    @nn.nowrap
    def cache_spec(self, rows: int, dtype: jnp.dtype) -> CacheSpec:
        """The store for `rows` rows of `dtype`, with its cursor."""
        return {**self.spec(rows, dtype).leaves(), **cursor(rows)}

    @nn.compact
    def __call__(self, mixed, valid, rows: int, dtype: jnp.dtype, project: Callable) -> StoredContext:
        """The context of `rows` rows (of `dtype`, the drafter's) after writing `mixed`'s real tokens
        (`valid`, every one where None) after those the store holds, each projected at its count
        (`project(mixed, places)`, its keys and values); `mixed` None writes none."""
        store = KVStore.open(self, self.spec(rows, dtype))
        if mixed is not None:
            places = cache_positions(self, rows, mixed.shape[1], valid)
            keys, values = project(mixed, jnp.maximum(places, 0))
            if self.window is None:
                store.write(keys, values, places)
            else:
                # Only the window's last places reach the ring, one write a slot however long the call.
                size, count = self.slots(), self.get_variable('cache', CURSOR)
                kept_here = (places >= 0) & (places >= count[:, None] - size)
                store.write(keys, values, jnp.where(kept_here, places % size, -1))
        else:
            cache_variables(self, cursor(rows))
        return StoredContext(store, self.get_variable('cache', CURSOR))


class Carried(nn.Module):
    """The Markov head's carried taps `[rows, D]` a cache holds (`CARRIED`): each row's last real context
    token's mix."""

    features: int

    @nn.nowrap
    def cache_spec(self, rows: int, dtype: jnp.dtype) -> CacheSpec:
        return {CARRIED: Opened((rows, self.features), dtype)}

    @nn.compact
    def __call__(self, fresh, real, rows: int, dtype: jnp.dtype) -> jax.Array:
        """The carried taps (of `dtype`, the drafter's) after writing `fresh` `[B, D]` where `real` `[B]`
        holds (a row with no real token keeps what it carried); `fresh` None writes none."""
        held = cache_variables(self, self.cache_spec(rows, dtype))[CARRIED]
        if fresh is not None:
            kept(held, jnp.where(real[:, None], fresh.astype(dtype), held.value), CARRIED)
        return held.value


class DraftAttention(nn.Module):
    """A draft layer's attention (vLLM's `Inkling2DraftSelfAttention`): queries and keys normed per head
    and rotated at their places, reading the block both ways and the context's keys and values before it,
    projected from the layer's mix of the target's taps (`kv_proj_ctx`, its keys normed apart); cached, each
    row's context in a store of its own (`held`), uncached as given (`given`)."""

    spec: MarkovBlockDraft
    emb_features: int
    local: bool
    kv_cache: KVCache
    max_seq_len: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def _qkv_group(self) -> ProjectionGroup:
        spec = self.spec
        q_w, kv_w = spec.num_heads * spec.head_dim, spec.num_kv_heads * spec.head_dim
        return ProjectionGroup(tuple(self.path), 'qkv_proj', ('q_proj', 'k_proj', 'v_proj'),
                               (q_w, kv_w, kv_w))

    def _ctx_group(self) -> ProjectionGroup:
        kv_w = self.spec.num_kv_heads * self.spec.head_dim
        return ProjectionGroup(tuple(self.path), 'kv_proj_ctx', ('k_proj_ctx', 'v_proj_ctx'), (kv_w, kv_w))

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        params = self.variables.get('params', {})
        return tuple(group for group in (self._qkv_group(), self._ctx_group()) if group.held(params))

    def setup(self):
        spec = self.spec
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision)
        keys = spec.num_kv_heads * spec.head_dim
        if self.has_variable('params', 'qkv_proj'):
            self.qkv_proj = dense(spec.num_heads * spec.head_dim + 2 * keys, name='qkv_proj')
        else:
            self.q_proj = dense(spec.num_heads * spec.head_dim)
            self.k_proj, self.v_proj = dense(keys), dense(keys)
        if self.has_variable('params', 'kv_proj_ctx'):
            self.kv_proj_ctx = dense(2 * keys, name='kv_proj_ctx')
        else:
            self.k_proj_ctx, self.v_proj_ctx = dense(keys), dense(keys)
        self.o_proj = dense(self.emb_features)
        norm = functools.partial(RMSNorm, epsilon=spec.norm_eps, dtype=self.dtype)
        self.q_norm, self.k_norm, self.k_norm_ctx = norm(), norm(), norm()
        self.held_context = ContextStore(self.kv_cache, self.max_seq_len, spec.num_kv_heads, spec.head_dim,
                                         window=spec.window if self.local else None)

    def _heads(self, x, count: int):
        return x.reshape(*x.shape[:-1], count, self.spec.head_dim)

    def _rotated(self, x, places):
        cos, sin = rotary_freqs(places, self.spec.head_dim, self.spec.rope_theta,
                                dtype=at_least_fp32(x.dtype))
        return rotate(x, cos, sin)

    def context(self, mixed, places):
        """The context's rotated keys and values `[B, M, kv_heads, head_dim]` from the layer's mix of the
        target's taps `mixed` `[B, M, D]` at `places` `[B, M]` (`store_context_kv`)."""
        heads = self.spec.num_kv_heads
        if self.has_variable('params', 'kv_proj_ctx'):
            k_raw, v_raw = self._ctx_group().split(self.kv_proj_ctx(mixed))
        else:
            k_raw, v_raw = self.k_proj_ctx(mixed), self.v_proj_ctx(mixed)
        keys = self._rotated(self.k_norm_ctx(self._heads(k_raw, heads)), places)
        return keys, self._heads(v_raw, heads)

    def held(self, mixed, valid, rows: int, dtype: jnp.dtype) -> StoredContext:
        """The cached context of `rows` rows of `dtype` after writing `mixed`'s real tokens (`valid`, every
        one where None) after those the store holds, each at its count (`ContextStore`); `mixed` None writes
        none."""
        return self.held_context(mixed, valid, rows, dtype, self.context)

    def given(self, mixed, valid) -> Context:
        """The context `mixed` uncached, each real token (`valid`, every one where None) at its rank among its
        row's, as a cache holds it, a local layer's last `window` of them alone seen."""
        rows, length = mixed.shape[:2]
        window = self.spec.window if self.local else None
        if valid is None:
            first = 0 if window is None else max(length - window, 0)
            places = jnp.broadcast_to(jnp.arange(first, length, dtype=jnp.int32), (rows, length - first))
            count = jnp.full((rows,), length, jnp.int32)
            return Context(*self.context(mixed[:, first:], places), None, count)
        real = jnp.asarray(valid, bool)
        places = prefix_sum(real, dtype=jnp.int32) - 1
        keys, values = self.context(mixed, jnp.maximum(places, 0))
        count = jnp.sum(real, axis=1, dtype=jnp.int32)
        seen = real if window is None else real & (places >= count[:, None] - window)
        return Context(keys, values, seen, count)

    def __call__(self, x, context: Context | StoredContext):
        """The block `x` `[B, K, D]` at the places after `context`'s, read both ways beside it."""
        spec = self.spec
        rows, length = x.shape[:2]
        places = context.anchor[:, None] + jnp.arange(length)[None]
        if self.has_variable('params', 'qkv_proj'):
            q_raw, k_raw, v_raw = self._qkv_group().split(self.qkv_proj(x))
        else:
            q_raw, k_raw, v_raw = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        query = self._rotated(self.q_norm(self._heads(q_raw, spec.num_heads)), places)
        keys = self._rotated(self.k_norm(self._heads(k_raw, spec.num_kv_heads)), places)
        values = self._heads(v_raw, spec.num_kv_heads)
        attended = context.attended(query, keys, values, self.precision)
        return self.o_proj(attended.astype(x.dtype).reshape(rows, length, spec.num_heads * spec.head_dim))


def read_beside(query, keys: tuple[jax.Array, jax.Array], values: tuple[jax.Array, jax.Array],
                seen: jax.Array | None, precision: PrecisionLike = None, declined: Refusal | None = None,
                count: jax.Array | None = None) -> jax.Array:
    """A block's queries over the context's keys and its own, as `attended_beside` takes them, by the kernel
    the run names for its attention (`chosen_attention`). Where it names none, or the reference, the one
    softmax over the two where they lie, reported so, on a GPU with what Rime's launch over a store
    `declined` it for. Any other reads the two joined, through the attention's own dispatch, which runs it
    or refuses the call it does not take: the block's keys first, so a row that sees its context's first
    `count` `[B]` slots reads one run of keys from the start, stated by its length, where cuDNN would read a
    mask of it as a dense bias; a mask states a context seen in part alone. The logits are `block_scores`'s
    whichever kernel runs it: a kernel that hands the call to the reference would round them to a 16-bit
    query's dtype."""
    named = chosen_attention()
    if named in ('auto', 'reference'):
        handed = declined if named == 'auto' and backend() == 'gpu' else None
        route(Choice.ATTENTION, kernel='reference', preferred=None if handed is None else 'rime',
              refusal=handed, forced=None if named == 'auto' else named)
        return attended_beside(query, keys, values, seen, precision)
    joined = (jnp.concatenate([part.astype(query.dtype) for part in reversed(parts)], axis=1)
              for parts in (keys, values))
    rows, block = keys[1].shape[:2]
    real = None if seen is None or count is not None else jnp.concatenate(
        [jnp.ones((rows, block), bool), seen], axis=1)
    return scaled_dot_product_attention(query, *joined, dtype=query.dtype, precision=precision,
                                        implementation=named, key_valid=real, scale_logits=True,
                                        key_value_seq_lengths=None if count is None else count + block)


def attended_beside(query, keys: tuple[jax.Array, jax.Array], values: tuple[jax.Array, jax.Array],
                    seen: jax.Array | None, precision: PrecisionLike = None) -> jax.Array:
    """A block's queries `[B, K, H, D]` over the context's keys and its own, `[B, M, KV, D]` and `[B, K, KV,
    D]`, each where it lies, `[B, K, H, Dv]` in at least fp32: one softmax over both, each context key where
    `seen` `[B, M]`, every one where None, the block's every key by every query
    (`categorical.parted_softmax`). The two share one maximum and one mass, so neither is normalized apart and
    merged after, and no context key is copied beside the block's; a row that sees no context reads its block
    alone."""
    context = block_scores(query, keys[0], precision)
    logits = (context if seen is None else jnp.where(seen[:, None, None, None, :], context, -jnp.inf),
              block_scores(query, keys[1], precision))
    # Every query sees its block, so the maximum is finite whatever it sees of the context.
    return functools.reduce(jnp.add, (weighed_values(weights, held, query.dtype, precision) for weights, held
                                      in zip(parted_softmax(logits, -1), values, strict=True)))


def block_state(query, keys, values, precision: PrecisionLike = None) -> rime_attention.Carried:
    """A block's softmax over its own keys and values `[B, K, KV, D]` as a launch over the context goes on
    from it: its maximum logit and its mass at that `[B, H, K]`, and its values weighed and not yet
    normalized `[B, K, H, Dv]`, each in at least fp32."""
    rows, length, heads, _ = query.shape
    logits = block_scores(query, keys, precision)
    peak = jnp.max(logits, axis=-1, keepdims=True)
    shares = jnp.exp(logits - peak)
    return rime_attention.Carried(peak.reshape(rows, heads, length),
                                  jnp.sum(shares, axis=-1).reshape(rows, heads, length),
                                  weighed_values(shares, values, query.dtype, precision))


def block_scores(query, keys, precision: PrecisionLike) -> jax.Array:
    """The scaled logits `[B, KV, H / KV, K, S]` of a block's queries `[B, K, H, D]` over the keys `[B, S, KV,
    D]`, each key head read by its group of query heads, their product in the query's dtype, its sums in at
    least fp32."""
    rows, length, _, width = query.shape
    compute, kv_heads = query.dtype, keys.shape[2]
    wide = at_least_fp32(compute)
    logits = float32_einsum("blkgd,bskd->bkgls", query.reshape(rows, length, kv_heads, -1, width),
                            keys.astype(compute), precision=operand_precision(compute, precision),
                            preferred_element_type=wide)
    return logits * jnp.asarray(width ** -0.5, wide)


def weighed_values(weights, values, compute, precision: PrecisionLike) -> jax.Array:
    """The values `[B, S, KV, Dv]` summed by `weights` `[B, KV, H / KV, K, S]`, `[B, K, H, Dv]` in at least
    fp32, multiplied in the `compute` dtype: a weight as two parts of it, which hold its fp32 value to 16
    bits. Its wide value would read every value widened, a copy of the context as long as the call."""
    wide = at_least_fp32(compute)
    parts = [weights.astype(compute)]
    if compute != wide:
        parts.append((weights - parts[0].astype(wide)).astype(compute))
    summed = float32_einsum("pbkgls,bskd->pblkgd", jnp.stack(parts), values.astype(compute),
                            precision=operand_precision(compute, precision), preferred_element_type=wide)
    rows, kv_heads, group, length, _ = weights.shape
    return jnp.sum(summed, axis=0).reshape(rows, length, kv_heads * group, values.shape[-1])


class DraftMLP(nn.Module):
    """A draft layer's gated MLP: `down(silu(gate(x)) * up(x))`, its product in at least fp32 rounded once
    (vLLM's `silu_and_mul`), through Dew's one logistic (`silu`)."""

    features: int
    emb_features: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def _group(self) -> ProjectionGroup:
        return ProjectionGroup(tuple(self.path), 'gate_up_proj', ('gate_proj', 'up_proj'),
                               (self.features, self.features))

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        group = self._group()
        return (group,) if group.held(self.variables.get('params', {})) else ()

    def setup(self):
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision)
        if self.has_variable('params', 'gate_up_proj'):
            self.gate_up_proj = dense(2 * self.features, name='gate_up_proj')
        else:
            self.gate_proj, self.up_proj = dense(self.features), dense(self.features)
        self.down_proj = dense(self.emb_features)

    def __call__(self, x):
        if self.has_variable('params', 'gate_up_proj'):
            gate, up = self._group().split(self.gate_up_proj(x))
        else:
            gate, up = self.gate_proj(x), self.up_proj(x)
        wide = at_least_fp32(gate.dtype)
        return self.down_proj((silu(gate.astype(wide)) * up.astype(wide)).astype(gate.dtype))


class DraftLayer(nn.Module):
    """A pre-norm draft layer (vLLM's `Inkling2DraftLayer`): its norm before the attention takes the
    stream's sum with the layer before's output, as before its MLP (`added_norm`); its taps' norm
    (`dflare_norm`) normalizes its mix of them."""

    spec: MarkovBlockDraft
    emb_features: int
    local: bool
    kv_cache: KVCache
    max_seq_len: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        spec = self.spec
        norm = functools.partial(RMSNorm, epsilon=spec.norm_eps, dtype=self.dtype)
        self.input_layernorm, self.post_attention_layernorm = norm(), norm()
        # The mix's norm in its own wide arithmetic, rounded to the taps' dtype after (`fused_taps`).
        self.dflare_norm = RMSNorm(epsilon=spec.norm_eps)
        self.self_attn = DraftAttention(spec, self.emb_features, self.local, self.kv_cache, self.max_seq_len,
                                        dtype=self.dtype, precision=self.precision)
        self.mlp = DraftMLP(spec.mlp_features, self.emb_features, dtype=self.dtype, precision=self.precision)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        return declared_groups(self.self_attn, self.mlp)

    def __call__(self, x, residual, context: Context | StoredContext):
        """The layer's MLP output and the stream before it, from the layer before's output `x` and its
        stream `residual` (None into the first layer, whose stream `x` is)."""
        residual, normed = ((x, self.input_layernorm(x)) if residual is None
                            else added_norm(self.input_layernorm, x, residual))
        attended = self.self_attn(normed, context)
        residual, normed = added_norm(self.post_attention_layernorm, attended, residual)
        return self.mlp(normed), residual


class MarkovHead(nn.Module):
    """The recurrent correction (vLLM's `Inkling2MarkovHead`, the release's `rnn_hidden`): its `rnn_proj`
    `[3r, 2r + 2D]` read as its step's columns (`rnn_step`, over the state and the token before's
    embedding `markov_w1`) and its context's (`rnn_context`, over a place's states and the carried taps,
    with the bias), each product accumulated and kept in at least fp32; the gate, candidate and output each
    rounded to the states' dtype, and every op of the cell after them, as the reference's torch ops round
    (`markov_gate`); its latent read out through `hidden_out` to the stream."""

    rank: int
    rows: int
    emb_features: int
    norm_eps: float
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        wide = at_least_fp32(self.dtype)
        self.markov_w1 = self.param('markov_w1', nn.initializers.normal(1.0), (self.rows, self.rank),
                                    jnp.float32)
        self.rnn_step = Dense(3 * self.rank, use_bias=False, dtype=wide, precision=self.precision,
                              dot_general=float32_dot_general)
        self.rnn_context = Dense(3 * self.rank, dtype=wide, precision=self.precision,
                                 dot_general=float32_dot_general)
        self.hidden_out = Dense(self.emb_features, dtype=self.dtype, precision=self.precision)
        self.dflare_norm = RMSNorm(epsilon=self.norm_eps)

    def context(self, hidden, carried):
        """The context's part of each step's gates `[B, K, 3r]` (`Inkling2MarkovHead.context`): over each
        place's states `hidden` `[B, K, D]` beside the carried taps `carried` `[B, D]`."""
        return self.rnn_context(jnp.concatenate([hidden, jnp.broadcast_to(carried[:, None], hidden.shape)],
                                                axis=-1))

    def step(self, state, previous, context):
        """One step of the cell from `state` `[B, r]` after the token `previous` `[B]` under its place's
        `context` `[B, 3r]`: the next state and the latent `[B, r]` its correction to the place's states is
        read out of (`readout`)."""
        narrow, wide = state.dtype, at_least_fp32(state.dtype)

        def rounded(x):
            return rounded_to(x, narrow)

        embedded = jnp.take(self.markov_w1, previous, axis=0).astype(narrow)
        raw = context + self.rnn_step(jnp.concatenate([state, embedded], axis=-1))
        gate, candidate, out = jnp.split(rounded(raw), 3, axis=-1)
        gate, candidate = rounded(logistic(gate)), rounded(jnp.tanh(candidate))
        kept_state = rounded(gate * state.astype(wide))
        update = rounded(rounded(1.0 - gate) * candidate)
        return rounded(kept_state + update).astype(narrow), rounded(jnp.tanh(out)).astype(narrow)

    def readout(self, latent):
        """The correction to a place's states `[B, D]` of a step's `latent` `[B, r]`."""
        return self.hidden_out(latent)

    def matrix(self) -> tuple[jax.Array, jax.Array] | None:
        """`readout`'s kernel `[r, D]` and bias where they are all of it: not at init, which makes them, nor
        where its layer holds more (an adapter's factors, a packed kernel) or its calls are watched."""
        held = self.hidden_out.variables
        if self.is_initializing() or watched_or_owned(self.hidden_out) or {
                name: set(leaves) for name, leaves in held.items()} != {'params': {'kernel', 'bias'}}:
            return None
        return held['params']['kernel'], held['params']['bias']


class BlockDrafter(nn.Module):
    """The drafter's layers, final norm, Markov head, the taps' mixing weights (`fuse_weight`, a row a
    layer and the Markov head's last) and the mask embedding (`mask_embed`), as the release's
    `mtp.safetensors` holds them; the target's embedding and head are the drafter's (`draft`)."""

    spec: MarkovBlockDraft
    emb_features: int
    vocab_rows: int
    kv_cache: KVCache
    max_seq_len: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        spec = self.spec
        self.layers = [DraftLayer(spec, self.emb_features, index in spec.local_layers, self.kv_cache,
                                  self.max_seq_len, dtype=self.dtype, precision=self.precision)
                       for index in range(spec.layers)]
        self.norm = RMSNorm(epsilon=spec.norm_eps, dtype=self.dtype)
        self.markov_head = MarkovHead(spec.markov_rank, self.vocab_rows, self.emb_features, spec.norm_eps,
                                      dtype=self.dtype, precision=self.precision)
        self.fuse_weight = self.param('fuse_weight', nn.initializers.zeros, (spec.layers + 1, len(spec.taps)),
                                      jnp.float32)
        self.mask_embed = self.param('mask_embed', nn.initializers.normal(0.02), (self.emb_features,),
                                     jnp.float32)
        self.carried = Carried(self.emb_features)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        return declared_groups(*self.layers)

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """Each layer's context store for `rows` rows (`ContextStore`), and each row's carried taps
        (`Carried`), each under its holder's name."""
        spec, dtype = self.spec, compute_dtype(self, self.dtype)

        def store(index: int) -> ContextStore:
            return ContextStore(self.kv_cache, self.max_seq_len, spec.num_kv_heads, spec.head_dim,
                                window=spec.window if index in spec.local_layers else None, parent=None)

        carried = Carried(self.emb_features, parent=None)
        return {**{f'layers_{index}': {'self_attn': {'held_context': store(index).cache_spec(rows, dtype)}}
                   for index in range(spec.layers)},
                'carried': carried.cache_spec(rows, dtype)}

    def contexts(self, taps, valid, rows: int, decode: bool
                 ) -> tuple[list[Context | StoredContext], jax.Array]:
        """Each layer's context and the Markov head's carried taps `[B, D]`: cached, after writing the
        real tokens of `taps` `[B, M, T * D]` (`valid`, every one where None; None writes none) and carrying
        each row's last; uncached, of `taps` as given."""
        # The drafter's activations' dtype, which its cache keeps them in (`cache_spec`), the taps' weights
        # rounded to it after their softmax (vLLM's `refresh_derived_weights`).
        dtype = compute_dtype(self, self.dtype)
        weights = jax.nn.softmax(widened(self.fuse_weight),
                                 axis=-1).astype(dtype)
        if not decode and taps is None:
            raise ValueError("uncached, a block drafter reads its whole context, given")
        contexts = []
        for index, layer in enumerate(self.layers):
            mixed = None if taps is None else fused_taps(taps, weights[index], layer.dflare_norm)
            contexts.append(layer.self_attn.held(mixed, valid, rows, dtype) if decode
                            else layer.self_attn.given(mixed, valid))
        carried = None if taps is None else self._carried(taps, valid, weights[-1])
        if not decode:
            assert carried is not None
            fresh, real = carried
            return contexts, jnp.where(real[:, None], fresh, jnp.zeros_like(fresh))
        fresh, real = (None, None) if carried is None else carried
        return contexts, self.carried(fresh, real, rows, dtype)

    def _carried(self, taps, valid, weights) -> tuple[jax.Array, jax.Array]:
        """Each row's last real context token's taps mixed for the Markov head (`compute_f_rnn` over vLLM's
        `prepare_context_anchor` rows) `[B, D]`, and whether the row has any real token `[B]`."""
        rows, length = taps.shape[:2]
        real = jnp.ones((rows, length), bool) if valid is None else jnp.asarray(valid, bool)
        at = length - 1 - jnp.argmax(real[:, ::-1], axis=1)
        return (fused_taps(taps[jnp.arange(rows), at], weights, self.markov_head.dflare_norm),
                jnp.any(real, axis=1))

    def states(self, embedded, contexts: Sequence[Context | StoredContext]):
        """The block's final states `[B, K, D]` from the anchor's embedding `embedded` `[B, D]` and the
        mask embedding after it, through every layer over its context."""
        rows, width = embedded.shape
        x = jnp.concatenate([embedded[:, None], jnp.broadcast_to(self.mask_embed.astype(embedded.dtype),
                                                                 (rows, self.spec.block_size - 1, width))],
                            axis=1)
        residual = None
        for layer, context in zip(self.layers, contexts, strict=True):
            x, residual = layer(x, residual, context)
        return added_norm(self.norm, x, residual)[1]

    def markov_context(self, hidden, carried):
        """The Markov head's context part of every step (`MarkovHead.context`)."""
        return self.markov_head.context(hidden, carried)

    def markov_step(self, state, previous, context):
        """One step of the Markov head (`MarkovHead.step`)."""
        return self.markov_head.step(state, previous, context)

    def markov_readout(self, latent):
        """The Markov head's correction to a place's states (`MarkovHead.readout`)."""
        return self.markov_head.readout(latent)

    def markov_matrix(self) -> tuple[jax.Array, jax.Array] | None:
        """`markov_readout` as a matrix and its bias (`MarkovHead.matrix`)."""
        return self.markov_head.matrix()

    def folded(self, scores_of: Callable, narrow) -> tuple[jax.Array, jax.Array] | None:
        """The Markov head's readout matrix as the target's head scores it: its rows' scores `[vocab, r]` in
        `narrow`, the states' dtype, laid out as a product reads its second operand's rows (`nk`, a
        vocabulary row's `r` values together), and its bias's `[vocab]`. A server holds them for the weights
        it serves, folded once in float64 (`hold_folded`, `MARKOV_FOLDED`), a row for each the head stores,
        its scored ones first; any other draft scores them once a block by the head's own product
        (`scores_of`). None where the readout is no matrix."""
        if self.has_variable(MARKOV_FOLDED, 'spread'):
            return self.get_variable(MARKOV_FOLDED, 'spread'), self.get_variable(MARKOV_FOLDED, 'offset')
        out = self.markov_matrix()
        if out is None:
            return None
        kernel, bias = out
        spread, offset = jnp.split(scores_of(jnp.concatenate([kernel, bias[None]]).astype(narrow)),
                                   [kernel.shape[0]])
        return jnp.swapaxes(spread.astype(narrow), 0, 1), offset

    def hold_folded(self, scores_of: Callable, table: OutputTable, narrow) -> None:
        """Hold the readout folded into the rows of the target's head `table` (`folded_rows`) in
        `MARKOV_FOLDED`, which a server derives once for the weights it serves
        (`dew.nn.backbones.decoder_drafts.served_tables`), so no drafting call scores the readout's matrix by
        the head again; nothing where the readout is no matrix. A TPU has no float64 (XLA writes it as pairs
        of float32, and not for every operation), so its fold is the head's own product, as a draft of no
        server makes it (`folded`)."""
        out = self.markov_matrix()
        if out is None:
            return
        folded = self.folded(scores_of, narrow) if backend() == 'tpu' else folded_rows(table, *out, narrow)
        assert folded is not None, "a readout that is a matrix folds"
        for name, held in zip(('spread', 'offset'), folded, strict=True):
            self.put_variable(MARKOV_FOLDED, name, held)


def folded_rows(table: OutputTable, kernel: jax.Array, bias: jax.Array, narrow
                ) -> tuple[jax.Array, jax.Array]:
    """The scores the linear head `table` gives a readout's `kernel` `[r, D]` and `bias` `[D]`, `[vocab, r]`
    and `[vocab]` in `narrow`: each summed in float64 from the operands the two products multiply (the head's
    rows in its product's dtype, the readout in `narrow`) and rounded once, as vLLM's
    `Inkling2MarkovHead.fold` holds them. It folds every row the head stores, those past the ones it scores
    too (`OutputTable.scored`), as a cached step's head multiplies them all: a vocabulary stored padded gives
    the product rows of whole vectors to store, and what reads it takes the scored columns (`draft`). The
    head is read where it lies, a tile of its rows at a time, the most whose float64 copy takes no more room
    than the folded table: a reload folds beside a cache that holds the rest of the device."""
    from dew.nn.kernels import mixed_sources

    head, over = table.decoded_matrix(), 0 if table.vocab_major else 1
    vocab, width = head.shape[over], head.shape[1 - over]
    multiplied = (jnp.bfloat16 if rounds_to_bf16(narrow if table.compute is None else table.compute,
                                                 table.precision) else head.dtype)
    readout = jnp.concatenate([kernel, bias[None]]).astype(narrow)
    with jax.enable_x64(new_val=True):
        double = functools.partial(jnp.asarray, dtype=jnp.float64)
        read = double(readout)
        if (projection := table.projection) is not None:
            compute = (jnp.result_type(narrow, projection.kernel) if projection.compute is None
                       else projection.compute)
            read = read @ double(projection.kernel.astype(compute))

        def scored(tokens):
            rows = double(jnp.take(head, tokens, axis=over, mode='clip').astype(multiplied))
            scores = jnp.einsum('vd,rd->vr' if table.vocab_major else 'dv,rd->vr', rows, read)
            if table.scale is not None:
                scores = scores * double(jnp.take(table.scale, tokens, mode='clip'))[:, None]
            return (), scores.astype(narrow)

        tile = max(1, vocab * readout.shape[0] * readout.itemsize // (width * read.itemsize))
        _, folded = mixed_sources.over_row_tiles(scored, jnp.arange(vocab, dtype=jnp.int32), tile)
    return folded[:, :-1], folded[:, -1]


MARKOV_FOLDED = 'markov_folded'
"""The collection a served block drafter's folded Markov readout lies in (`BlockDrafter.hold_folded`): tables
of the served weights alone, derived once a snapshot, which no checkpoint holds."""


def draft(drafter: BlockDrafter, taps, valid, tokens, embed: Callable, scores_of: Callable,
          softcap: float | None, *, decode: bool, choose: Callable | None = None, linear: bool = False
          ) -> Draft | None:
    """One drafting pass of `drafter` (vLLM's `Inkling2DSparkSpeculator`): its context from `taps` `[B, M,
    T * D]`, the real tokens `valid` marks (every one where None), written to its cache where `decode` (None
    drafts after what the cache holds), and with `tokens` `[B]` drawn after it a block drafted, each token
    chosen by `choose(index, logits)` or greedily where None; `tokens` None writes the context alone and
    returns None. `embed` embeds the anchor as the target's first layer reads it. A place's logits are the
    target head's scores (`scores_of`, before its cap) of its states and of its correction, each rounded to
    the states' dtype, summed and rounded again, then capped at `softcap` (vLLM's `markov_logits`,
    `add_softcap`), each rounding one the compiler keeps (`rounded_to`). Where the scores are `linear` in
    their states and the Markov head reads its correction out by a matrix, each place's correction is its
    latent's product with the target head's scores of that matrix's rows (`BlockDrafter.folded`, `[vocab,
    r]`) and their bias, summed in at least fp32 before the one rounding, as torch's `addmm` sums them. They
    are scored once a block, or once a snapshot where a server holds them: the head's own matrix, many times
    as large, was read again for each token drafted. The rows are scored apart from the places, which lie
    split over the devices where a server's rows do, and which no device then needs whole. A block's base
    scores are held in the states' dtype, which each place rounds them to."""
    rows = (tokens if tokens is not None else taps).shape[0]
    contexts, carried = drafter.contexts(taps, valid, rows, decode)
    if tokens is None:
        return None
    hidden = drafter.states(embed(tokens), contexts)[:, 1:]
    narrow, wide = hidden.dtype, at_least_fp32(hidden.dtype)

    def rounded(x):
        return rounded_to(x.astype(wide), narrow)

    base = rounded(scores_of(hidden)).astype(narrow)
    folded = drafter.folded(scores_of, narrow) if linear else None

    def correction(latent):
        if folded is None:
            return rounded(scores_of(drafter.markov_readout(latent))).astype(narrow)
        spread, offset = folded
        summed = float32_dot_general(latent, spread, (((1,), (1,)), ((), ())),
                                     precision=operand_precision(narrow, drafter.precision),
                                     preferred_element_type=wide) + offset.astype(wide)
        # A held fold has a row for each the head stores; narrow right after the bias add so the
        # product writes `narrow` directly (matching torch.addmm) and halves vocab bandwidth.
        return summed.astype(narrow)[:, :base.shape[-1]]

    context = drafter.markov_context(hidden, carried)
    state = jnp.zeros((rows, drafter.spec.markov_rank), narrow)
    drafted, scored = [tokens.astype(jnp.int32)], []
    for index in range(drafter.spec.block_size - 1):
        state, latent = drafter.markov_step(state, drafted[-1], context[:, index])
        corr = correction(latent)
        logits = rounded(capped_logits(rounded(base[:, index].astype(wide) + rounded(corr)),
                                       softcap))
        chosen = jnp.argmax(logits, axis=-1) if choose is None else choose(index, logits)
        drafted.append(chosen.astype(jnp.int32))
        scored.append(logits)
    return Draft(jnp.stack(drafted, 1), jnp.stack(scored, 1), None)
