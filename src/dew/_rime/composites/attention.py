"""Attention prefill and FlashDecoding `rime.*` composites."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew._hashing import fmix32

from .common import (
    SCHEMA,
    AttrInput,
    Work,
    _dtype_tag,
    _emit_working,
    _first_split,
    _logistic_f32,
    _silu_f32,
    _take_optional,
    bounded_products_work,
    formed_accurate,
    zero_work,
)


def _visible(mask: str, window_size: int, q_pos: jax.Array, k_pos: jax.Array) -> jax.Array:
    """Which keys the static `mask` lets each query see, broadcast over the positions."""
    if mask == "full":
        return jnp.ones(jnp.broadcast_shapes(q_pos.shape, k_pos.shape), bool)
    if mask == "causal":
        return k_pos <= q_pos
    if mask == "sliding_window":
        return (k_pos <= q_pos) & (k_pos > q_pos - window_size)
    raise ValueError(f"Unsupported attention mask: {mask!r}")


# 4. Attention prefill and FlashDecoding (4 composites)
# ---------------------------------------------------------------------------

def _softcap_pair(softcap: float | None) -> tuple[bool, float | None]:
    if softcap is not None and softcap > 0.0:
        return True, float(softcap)
    return False, None


LOG2E = 1.4426950408889634
"""log2(e): a natural logit's base-2 scale, Rime's softmax statistics' unit."""


def _present(fields: tuple) -> tuple[jax.Array, ...]:
    """A part's arrays in its fields' order, each given (`rime.attention`'s optional operands)."""
    return tuple(each for each in fields if each is not None)


class Spans(NamedTuple):
    """Which keys each query sees beside the static mask (`rime.attention`'s `spans`): per batch row and
    query, the `runs` intervals `[start, end)` (int32 `[B, Sq]`, or `[B, Sq, runs]`), a key seen in any of
    them. Matching `query_ids` and `key_ids` restrict it to its document. Query ids are int32
    `[B, Sq]` and key ids are int32 `[B, Skv]` or `[B, Hq or 1, Skv]` for per-query-head validity.
    The `bits` (int32 `[B, ceil(Skv / 32), Sq]`) are packed words whose bit `k % 32` of word `k // 32` a
    key has to have set."""

    start: jax.Array
    end: jax.Array
    query_ids: jax.Array | None = None
    key_ids: jax.Array | None = None
    bits: jax.Array | None = None

    @property
    def runs(self) -> int:
        return 1 if self.start.ndim == 2 else self.start.shape[-1]

    def operands(self) -> tuple[jax.Array, ...]:
        """Its operands in `rime.attention`'s order: the bounds, the ids where given, the bits where given."""
        return _present(self)

    def seen(self, key: jax.Array) -> jax.Array:
        """Whether each query sees each of the keys at positions `key` (int32 `[K]`, each within the call's),
        `[B, Hq or 1, Sq, K]`."""
        start, end = (bound if bound.ndim == 3 else bound[..., None] for bound in (self.start, self.end))
        seen = jnp.any((key >= start[..., None]) & (key < end[..., None]), axis=-2)
        if self.bits is not None:
            words = jnp.moveaxis(jnp.take(self.bits, key // 32, axis=1), 1, 2)  # [B, Sq, K]
            seen = seen & (((words >> (key % 32)) & 1) != 0)
        seen = seen[:, None]
        if self.query_ids is not None and self.key_ids is not None:
            ids = jnp.take(self.key_ids, key, axis=-1)
            if ids.ndim == 2:
                ids = ids[:, None]
            seen = seen & (self.query_ids[:, None, :, None] == ids[:, :, None, :])
        return seen


class Carried(NamedTuple):
    """The online softmax's state before the first key (`rime.attention`'s `initial`): its running maximum
    `m` of natural logits (after the scale and the cap) and its `total` (sum of exp(s - m)), each in the
    statistics' layout, and with `acc` (the output's layout) its unnormalized sum of weighted values at that
    maximum."""

    m: jax.Array
    total: jax.Array
    acc: jax.Array | None = None


class Bias(NamedTuple):
    """A logit bias added after the cap (`rime.attention`'s `bias`), in one of its forms, each term f32 and
    an extent of one shared: 'key' `[B, H, Skv]`; 'dense' `[B, H, Sq, Skv]`; 'separable' `[B, H, Sq]` and
    `[B, H, Skv]`, their sum; 'band' `[B, H, Sq, width]` beside its `origins` (int32 `[B, Sq]`), a key k
    reading column `k - origin`, a key outside the band none."""

    form: str
    terms: tuple[jax.Array, ...]
    origins: jax.Array | None = None

    def operands(self) -> tuple[jax.Array, ...]:
        """Its operands in `rime.attention`'s order: its terms, then a band's origins."""
        return (*self.terms, *(() if self.origins is None else (self.origins,)))

    @property
    def keyed(self) -> tuple[bool, ...]:
        """Whether each term runs along the keys (its last axis theirs), a block of keys reading its own."""
        return {"key": (True,), "dense": (True,), "separable": (False, True), "band": (False,)}[self.form]

    def logits(self, terms: tuple[jax.Array, ...], key: jax.Array) -> jax.Array:
        """`terms` (its own, or their stand-ins a gradient is taken of), each running along the keys the
        block's of keys at positions `key` (int32 `[K]`), as the logits they add to them, `[B, H, Sq, K]` with
        an extent of one shared."""
        if self.form == "key":
            return terms[0][:, :, None, :]
        if self.form == "dense":
            return terms[0]
        if self.form == "separable":
            return terms[0][..., :, None] + terms[1][..., None, :]
        assert self.origins is not None
        return band_dense(terms[0], self.origins, key)


def band_dense(values: jax.Array, origins: jax.Array, keys: jax.Array) -> jax.Array:
    """A band's `values` `[B|1, H|1, Sq, W]` written out over the keys at positions `keys` (int32 `[K]`), `[B,
    H, Sq, K]`, as a launch reads the band (`Bias`): key `k` takes its query's column `k - origin` (`origins`
    int32 `[B|1, Sq]`) where that lies in `[0, W)`, and zero outside it, in at least fp32 as a launch reads a
    bf16 band's columns."""
    values = values.astype(jnp.promote_types(values.dtype, jnp.float32))
    width = values.shape[-1]
    rows = jnp.broadcast_shapes(values.shape[:1], origins.shape[:1])[0]
    laid = (rows, values.shape[1], origins.shape[1])
    column = keys[None, None, :] - origins[:, :, None]  # [B|1, Sq, K]
    taken = jnp.take_along_axis(jnp.broadcast_to(values, (*laid, width)), jnp.broadcast_to(
        jnp.clip(column, 0, width - 1)[:, None], (*laid, keys.shape[0])), axis=-1)
    return jnp.where(((column >= 0) & (column < width))[:, None], taken, jnp.zeros((), values.dtype))


DROP_DOMAIN = SCHEMA["dropout_domain"]
"""The domain a dropout mask's hash starts from (Dew's `Draw`, Rime's launch alike: Rime's schema's)."""


class Dropping(NamedTuple):
    """Dropout of the softmax's probabilities within its product with the values (`rime.attention`'s
    `dropout`): a key kept where its hash of `seed`, its batch row's, query head's, query's and key's global
    places (`rows` `[B]`, `heads` `[Hq]`, `queries` `[Sq]` and `keys` `[Skv]`, each local position where
    None) passes `rate`, weighed `1 / (1 - rate)`."""

    rate: float
    seed: jax.Array
    rows: jax.Array
    heads: jax.Array
    queries: jax.Array | None = None
    keys: jax.Array | None = None

    def operands(self) -> tuple[jax.Array, ...]:
        """Its operands in `rime.attention`'s order, each given: its seed, rows, heads, queries and keys."""
        return _present(self[1:])

    def weights(self, queries: int, key: jax.Array) -> jax.Array:
        """Each kept probability's weight of the keys at positions `key` (int32 `[K]`), a dropped one's zero,
        `[B, Hq, Sq, K]` f32."""
        def word(part) -> jax.Array:
            return jnp.asarray(part).astype(jnp.uint32)

        at_query = jnp.arange(queries) if self.queries is None else self.queries
        at_key = key if self.keys is None else jnp.take(self.keys, key)
        hashed = fmix32(word(self.seed[0]) ^ jnp.uint32(DROP_DOMAIN))
        for part in (self.seed[1], word(self.rows)[:, None, None], word(self.heads)[None, :, None],
                     word(at_query)[None, None, :]):
            hashed = fmix32(hashed ^ word(part))
        bits = fmix32(hashed[..., None] ^ word(at_key)[None, None, None, :])
        kept = bits >= jnp.uint32(int(self.rate * SCHEMA["dropout_threshold_scale"]))
        return jnp.where(kept, jnp.float32(1.0 / (1.0 - self.rate)), jnp.float32(0.0))


def _bshd(value: jax.Array, layout: str, heads: int) -> jax.Array:
    """`value` `[B, S, H, D]` from its `layout`, a bhsd `[B * H, S, D]`'s `heads` a batch row."""
    if layout == "bshd":
        return value
    rows, length, width = value.shape
    return jnp.moveaxis(value.reshape(rows // heads, heads, length, width), 1, 2)


def _laid(value: jax.Array, layout: str) -> jax.Array:
    """A bshd `[B, S, H, D]` value back in `layout`."""
    if layout == "bshd":
        return value
    batch, length, heads, width = value.shape
    return jnp.moveaxis(value, 2, 1).reshape(batch * heads, length, width)


def _stats_shape(q: jax.Array | jax.ShapeDtypeStruct, layout: str, heads: int) -> tuple[int, int, int]:
    """A call's statistics' `(B, Hq, Sq)` from its queries `q` laid as `layout` (`heads` a bhsd call's)."""
    return ((q.shape[0], q.shape[2], q.shape[1]) if layout == "bshd"
            else (q.shape[0] // heads, heads, q.shape[1]))


def _stats(value: jax.Array, layout: str) -> jax.Array:
    """Statistics `[B, Hq, Sq]` in `layout`'s statistics layout (bhsd's `[B * Hq, Sq]`)."""
    return value if layout == "bshd" else value.reshape(-1, value.shape[-1])


def _stats_bhs(value: jax.Array, layout: str, heads: int) -> jax.Array:
    """Statistics in `layout`'s layout as `[B, Hq, Sq]`."""
    return value if layout == "bshd" else value.reshape(-1, heads, value.shape[-1])


class _Walk(NamedTuple):
    """A `rime.attention` call's keys as its decomposition walks them, a block at a time (`_key_block`): the
    queries fp32 `[B, Sq, Hq, D]`, the keys and values fp32 each query head's, padded to whole blocks and
    the blocks leading (`[N, B, K, Hq, D]`), each term of the bias running along the keys its blocks alike
    (`[N, ..., K]`), and what each logit takes beside them; a quantized call's (`rime.attention`'s A3) codes'
    products scaled by each query's `query_scales` `[B, Hq, Sq]` and each key's `key_scales` (blocked
    `[N, B, Hq, K]`) before the cap, its weights coded at `rounds` from each row's exact maximum."""

    queries: jax.Array
    keys: jax.Array
    values: jax.Array
    keyed: tuple[jax.Array, ...]
    others: tuple[jax.Array, ...]
    length: int
    scale: float
    mask: str
    window_size: int
    softcap: float | None
    spans: Spans | None
    bias: Bias | None
    fill: float | None
    dropout: Dropping | None
    query_scales: jax.Array | None = None
    key_scales: tuple[jax.Array, ...] = ()
    rounds: float | None = None

    def blocks(self) -> tuple:
        """The walk's inputs a block at a time: its index, keys, values, keyed bias terms and key scales."""
        return (jnp.arange(self.keys.shape[0], dtype=jnp.int32), self.keys, self.values, self.keyed,
                self.key_scales)

    @property
    def block(self) -> int:
        return self.keys.shape[2]

    def terms(self, keyed: tuple[jax.Array, ...], others: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """The bias's terms in its order from a block's keyed terms and the others."""
        assert self.bias is not None
        pending = iter(keyed), iter(others)
        return tuple(next(pending[0] if each else pending[1]) for each in self.bias.keyed)

    def scored(self, at: jax.Array, keys: jax.Array, keyed: tuple[jax.Array, ...],
               others: tuple[jax.Array, ...], scales: tuple[jax.Array, ...] = ()
               ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        """Block `at`'s logits `[B, Hq, Sq, K]`, each capped, then biased, a key the mask or the spans hide
        taking the fill (else none) and a padded key none; beside them, whether each is seen and the capped
        logits."""
        key = at * self.block + jnp.arange(self.block, dtype=jnp.int32)
        held = jnp.minimum(key, self.length - 1)  # a padded key's position stands in for a real one's
        capped = _product("bqhd,bkhd->bhqk", self.queries, keys) * jnp.float32(self.scale)
        if self.query_scales is not None:
            capped = capped * self.query_scales[..., None]
        for each in scales:
            capped = capped * each[:, :, None, :]
        if self.softcap is not None:
            capped = jnp.float32(self.softcap) * jnp.tanh(capped / jnp.float32(self.softcap))
        logits = capped if self.bias is None else capped + self.bias.logits(self.terms(keyed, others), held)
        q_pos = jnp.arange(self.queries.shape[1], dtype=jnp.int32)[None, None, :, None]
        seen = _visible(self.mask, self.window_size, q_pos, key[None, None, None, :])
        if self.spans is not None:
            seen = seen & self.spans.seen(held)
        real = (key < self.length)[None, None, None, :]
        hidden = jnp.float32(-jnp.inf if self.fill is None else self.fill)
        logits = jnp.where(real, jnp.where(seen, logits, hidden), jnp.float32(-jnp.inf))
        return logits, (seen & real, capped)

    def kept(self, at: jax.Array) -> jax.Array | float:
        """Block `at`'s dropout weights (`Dropping.weights`), else one."""
        if self.dropout is None:
            return 1.0
        key = jnp.minimum(at * self.block + jnp.arange(self.block, dtype=jnp.int32), self.length - 1)
        return self.dropout.weights(self.queries.shape[1], key)


def _walk(q: jax.Array, k: jax.Array, v: jax.Array, terms: tuple[jax.Array, ...], *,
          key_scales: jax.Array | None = None, **given) -> _Walk:
    """The walk over bshd `q`, `k` and `v` (`_Walk`), the bias's `terms` and `key_scales` as its own."""
    group = q.shape[2] // k.shape[2]
    length = k.shape[1]
    block = _key_block(v.shape[-1], length)
    blocks = -(-length // block)

    def blocked(each: jax.Array, axis: int) -> jax.Array:
        padded = jnp.pad(each, [(0, blocks * block - length if at == axis else 0) for at in range(each.ndim)])
        laid = padded.reshape(*each.shape[:axis], blocks, block, *each.shape[axis + 1:])
        return jnp.moveaxis(laid, axis, 0)

    k, v = (blocked(jnp.repeat(each.astype(jnp.float32), group, axis=2), 1) for each in (k, v))
    bias = given["bias"]
    keyed = () if bias is None else bias.keyed
    terms = tuple(term.astype(jnp.float32) for term in terms)
    return _Walk(q.astype(jnp.float32), k, v,
                 tuple(blocked(term, term.ndim - 1) for term, each in zip(terms, keyed, strict=True) if each),
                 tuple(term for term, each in zip(terms, keyed, strict=True) if not each), length,
                 key_scales=() if key_scales is None else (blocked(key_scales.astype(jnp.float32), 2),),
                 **given)


def _weighed(logits: jax.Array, lse: jax.Array, tail: jax.Array) -> jax.Array:
    """A block's probabilities from its logits and its forward's base-2 log-sum-exp `lse` and `tail`
    (`[B, Hq, Sq, 1]`): the logits taken to base 2 as the forward took its maximum (`_base2`), so a row one
    key holds weighs it exactly one."""
    return jnp.exp2((_base2(logits) - lse) - tail)


def _product(subscripts: str, left: jax.Array, right: jax.Array) -> jax.Array:
    """A block's products, one dot whatever the program around it fuses (an optimization barrier): each walk
    over the keys reads them bitwise alike, so the backward's `D`, formed from its first walk's weights, is a
    one-hot row's own `dP` in its second, and its `dP - D` exactly zero."""
    return jax.lax.optimization_barrier(jnp.einsum(subscripts, left, right))


def _unblocked(each: jax.Array, axis: int, length: int) -> jax.Array:
    """A walk's per-block outputs `[N, ...]`, a block's keys at `axis + 1`, as one array of the keys at
    `axis`, its padding cut."""
    laid = jnp.moveaxis(each, 0, axis)
    whole = laid.reshape(*laid.shape[:axis], -1, *laid.shape[axis + 2:])
    return jax.lax.slice_in_dim(whole, 0, length, axis=axis)


def _surface_forward_f32(walk: _Walk, *, sinks: jax.Array | None,
                         carried: Carried | None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`rime.attention`'s forward in fp32 (`_Walk`): the normalized output `[B, Sq, Hq, Dv]`, the softmax's
    log-sum-exp in base 2 `[B, Hq, Sq]`, its maximum taken over the keys a query sees, its sink (a logit of no
    value, taken as given) and its carried state, and its tail (`[B, Hq, Sq]`): the part of log2 of the total
    its rounding to f32 dropped, the whole of it where a row's every logit is a fill far below one (every
    call's `lse_tail`, its backward's probabilities' exact exponent at a peaked row's large maximum too); the
    probabilities the dropout drops weighed within their product with the values
    alone, the log-sum-exp undropped. Its walk carries the online softmax's maximum,
    total and weighted values from block to block, as the launch does, so no more of the scores is held at
    once than a block's."""
    batch, queries, heads, _ = walk.queries.shape
    width = walk.values.shape[-1]
    if carried is not None:
        m, total = carried.m.astype(jnp.float32), carried.total.astype(jnp.float32)
        acc = (jnp.zeros((batch, heads, queries, width), jnp.float32) if carried.acc is None
               else jnp.moveaxis(carried.acc.astype(jnp.float32), 1, 2))
    else:
        m = jnp.full((batch, heads, queries), -jnp.inf, jnp.float32)
        total, acc = jnp.zeros_like(m), jnp.zeros((batch, heads, queries, width), jnp.float32)
    if sinks is not None:
        # The sink one more key of no value, joined to the state before the first (a decode's carried one).
        sink = (jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None], (batch, heads, queries))
                if sinks.ndim == 1 else jnp.moveaxis(sinks.astype(jnp.float32), 2, 1))
        joined = jnp.maximum(m, sink)
        before = jnp.where(jnp.isneginf(m), 0.0, jnp.exp(m - joined))
        m, total, acc = joined, total * before + jnp.exp(sink - joined), acc * before[..., None]

    if walk.rounds is not None:
        return _rounded_forward_f32(walk, m)

    def walked(state, block):
        m, total, acc = state
        at, keys, values, keyed, scales = block
        logits, _ = walk.scored(at, keys, keyed, walk.others, scales)
        peak = jax.lax.stop_gradient(jnp.maximum(m, jnp.max(logits, axis=-1)))
        # A row of no mass yet keeps its maximum at minus infinity and exponentiates at a finite shift, its
        # exponentials all zero, so a row's maximum is its first seen logit's whatever blocks came before;
        # the output and the log-sum-exp are the shift's alike, so no gradient flows through it.
        shift = jnp.where(jnp.isfinite(peak), peak, jnp.float32(0.0))
        before = jnp.exp(m - shift)
        weights = jnp.exp(logits - shift[..., None])
        acc = acc * before[..., None] + jnp.einsum("bhqk,bkhd->bhqd", weights * walk.kept(at), values)
        return (peak, total * before + jnp.sum(weights, axis=-1), acc), None

    (m, total, acc), _ = jax.lax.scan(walked, _seeded((m, total, acc), walk), walk.blocks())
    return _finished(m, total, acc)


def _seeded(carry, walk: _Walk, *read):
    """A walk's scan `carry` varying over every manual axis the walk's operands and the arrays it `read`s
    vary over (`sharding.varying_like`): its steps compute from them, so a carry seeded invariant took
    another type than theirs under a checked map (a step's Manual experts beside its Explicit FSDP axis)."""
    from dew.nn.sharding import varying_like

    operands = [leaf for leaf in jax.tree.leaves((walk, read)) if isinstance(leaf, jax.Array)]
    return jax.tree.map(lambda each: varying_like(each, *operands), carry)


def _finished(m: jax.Array, total: jax.Array, acc: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A walk's state finished: the normalized output `[B, Sq, Hq, Dv]`, the base-2 log-sum-exp and its
    tail (`_surface_forward_f32`), as the launch forms them in base 2: the maximum taken to base 2 and
    saturated at f32's largest (`_base2`, a fill far below every logit, JAX's -0.7 of it, keeping its
    mass), the log-sum-exp that plus log2 of the total, saturated, and the tail what the saturation and
    the rounding left of log2 of the total."""
    some = total > 0
    out = jnp.where(some[..., None], acc / jnp.where(some, total, 1.0)[..., None], 0.0)
    held = jnp.log2(jnp.where(some, total, 1.0))
    peak = _base2(m)
    lse = jnp.where(some, _saturated(peak + held), -jnp.inf)
    tail = jnp.where(some, held - (lse - peak), 0.0)
    return jnp.moveaxis(out, 1, 2), lse, tail


def _saturated(x: jax.Array) -> jax.Array:
    """`x`'s finite values within f32's range, its infinities as they are."""
    largest = jnp.finfo(jnp.float32).max
    return jnp.where(jnp.isfinite(x), jnp.clip(x, -largest, largest), x)


def _base2(logits: jax.Array) -> jax.Array:
    """Natural logits taken to base 2 as the launch takes them, saturated (`_saturated`), rounded on their own
    (an optimization barrier, which no fused multiply-add contracts into what reads them)."""
    return jax.lax.optimization_barrier(_saturated(logits * jnp.float32(LOG2E)))


def _rounded_forward_f32(walk: _Walk, start: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A quantized call's forward (`_Walk.rounds`): a first walk for each row's exact maximum over its keys,
    then each weight `p = e^(s - m)` coded at it, `min(round(rounds p), floor(rounds))`, into its product with
    the values, the total the weights' own; it starts from no sink or carried state (`start`, no mass)."""
    def peaked(m, block):
        at, keys, _, keyed, scales = block
        return jnp.maximum(m, jnp.max(walk.scored(at, keys, keyed, walk.others, scales)[0], axis=-1)), None

    m, _ = jax.lax.scan(peaked, _seeded(start, walk), walk.blocks())
    shift = jnp.where(jnp.isfinite(m), m, jnp.float32(0.0))
    rounds = jnp.float32(walk.rounds)

    def walked(state, block):
        total, acc = state
        at, keys, values, keyed, scales = block
        weights = jnp.exp(walk.scored(at, keys, keyed, walk.others, scales)[0] - shift[..., None])
        coded = jnp.minimum(jnp.round(rounds * weights), jnp.floor(rounds))
        return (total + jnp.sum(weights, axis=-1),
                acc + jnp.einsum("bhqk,bkhd->bhqd", coded * walk.kept(at), values)), None

    zero = jnp.zeros((*m.shape, walk.values.shape[-1]), jnp.float32)
    (total, acc), _ = jax.lax.scan(walked, _seeded((jnp.zeros_like(m), zero), walk), walk.blocks())
    return _finished(shift, total, acc)


class _Reverse(NamedTuple):
    """A reverse walk's rows (`_reverse`): the forward's base-2 log-sum-exp where finite and its tail,
    each `[B, Hq, Sq, 1]`, and the output's cotangent `[B, Hq, Sq, Dv]`, all fp32."""

    held: jax.Array
    tail: jax.Array
    cotangent: jax.Array

    def weights(self, walk: _Walk, block) -> tuple[jax.Array, jax.Array, jax.Array]:
        """A block's probabilities `P = 2^((s log2(e) - lse) - tail)` (`_weighed`), which keys its queries
        see, and its capped logits."""
        at, keys, _, keyed, scales = block
        logits, (seen, capped) = walk.scored(at, keys, keyed, walk.others, scales)
        return _weighed(logits, self.held, self.tail), seen, capped

    def drawn(self, values: jax.Array, kept: jax.Array | float) -> jax.Array:
        """A block's `dP`, the cotangent's products with its values weighed by the dropout's, rounded on its
        own (an optimization barrier): no fused multiply-add contracts its weighing into `dP - D` past the
        rounding `D` took of it, so a one-hot row's is exactly zero, its key kept or dropped."""
        return jax.lax.optimization_barrier(_product("bhqd,bkhd->bhqk", self.cotangent, values) * kept)


def _reverse(dout: jax.Array, lse: jax.Array, tail: jax.Array) -> _Reverse:
    """`_Reverse` of the cotangent `dout` (`[B, Sq, Hq, Dv]`), the base-2 `lse` and its `tail`
    (`[B, Hq, Sq]`)."""
    return _Reverse(jnp.where(jnp.isfinite(lse), lse.astype(jnp.float32), 0.0)[..., None],
                    tail.astype(jnp.float32)[..., None], jnp.moveaxis(dout.astype(jnp.float32), 1, 2))


def _surface_delta_f32(walk: _Walk, dout: jax.Array, out: jax.Array | None, lse: jax.Array,
                       tail: jax.Array, terms: jax.Array) -> jax.Array:
    """`rime.attention`'s delta in fp32 (`_Walk`): the backward's `D` (`[B, Hq, Sq]`), its form plus `terms`.
    The form is `rowsum(dO o O)` of the output `out` (`[B, Sq, Hq, Dv]`), or with dropout (`out` None) the
    keys' `sum P z dP`, which holds no carried state's share (the caller's `terms` then do). Formed here from
    the weights, `sum P z dP` walked as the backward walks it, plus without dropout the share of the output
    its keys' `O_keys = sum P V` leaves (a carried state's values'): a row one key holds weighs that key
    exactly one, its `O` and `O_keys` that key's values alike, so its `D` is its own `dP`, bitwise."""
    reverse = _reverse(dout, lse, tail)

    def weighed(state, block):
        rows, keyed = state
        at, _, values, _, _ = block
        probabilities, _, _ = reverse.weights(walk, block)
        rows = rows + jnp.sum(probabilities * reverse.drawn(values, walk.kept(at)), axis=-1)
        if out is None:
            return (rows, keyed), None
        return (rows, keyed + jnp.einsum("bhqk,bkhd->bhqd", probabilities, values)), None

    # Without an output (a dropping call's) no keyed share is summed: its carry one zero.
    start = (jnp.zeros(reverse.held.shape[:-1], jnp.float32),
             jnp.zeros(reverse.cotangent.shape if out is not None else (), jnp.float32))
    (rows, keyed), _ = jax.lax.scan(weighed, _seeded(start, walk, reverse), walk.blocks())
    if out is not None:
        rows = rows + jnp.sum(reverse.cotangent * (jnp.moveaxis(out.astype(jnp.float32), 1, 2) - keyed),
                              axis=-1)
    return rows + terms.astype(jnp.float32)


def _surface_backward_f32(walk: _Walk, dout: jax.Array, lse: jax.Array, tail: jax.Array,
                          delta: jax.Array, *, keys_too: bool
                          ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, tuple[jax.Array, ...]]:
    """`rime.attention`'s backward in fp32 (`_Walk`) from the forward's base-2 log-sum-exp `lse` and its tail
    (`_surface_forward_f32`'s) and its `D` (`delta`, `[B, Hq, Sq]`, `_surface_delta_f32`'s), as
    the launch forms it: each block's probabilities `P = 2^((s log2(e) - lse) - tail)`, kept ones weighed
    into the values' gradient, `dS = P (dP - D)` of the keys a query sees (a hidden key's logit a constant),
    through the cap. `(dq, dk, dv, dterms)`, each query head's keys and values (`[B, Skv, Hq, D]`, none
    without `keys_too`) and each bias term's in its order."""
    reverse = _reverse(dout, lse, tail)
    rows = delta.astype(jnp.float32)[..., None]

    def walked(state, block):
        dq, dothers = state
        at, keys, values, keyed, _ = block
        # The bias terms' gradients are the logits' pulled back through its terms, as a block reads them.
        logits, pull, (seen, capped) = jax.vjp(
            lambda keyed, others: walk.scored(at, keys, keyed, others), keyed, walk.others, has_aux=True)
        probabilities = _weighed(logits, reverse.held, reverse.tail)
        kept = walk.kept(at)
        ds = jnp.where(seen, probabilities * (reverse.drawn(values, kept) - rows), 0.0)
        draw = ds if walk.softcap is None else ds * (1.0 - jnp.square(capped / jnp.float32(walk.softcap)))
        dq = dq + jnp.einsum("bhqk,bkhd->bqhd", draw, keys) * jnp.float32(walk.scale)
        found = () if not keys_too else (
            jnp.einsum("bhqk,bqhd->bkhd", draw, walk.queries) * jnp.float32(walk.scale),
            jnp.einsum("bhqk,bhqd->bkhd", probabilities * kept, reverse.cotangent))
        if walk.bias is None:
            return (dq, dothers), (found, ())
        dkeyed, dblock = pull(ds)
        return (dq, tuple(each + more for each, more in zip(dothers, dblock, strict=True))), (found, dkeyed)

    start = (jnp.zeros_like(walk.queries), tuple(jnp.zeros_like(each) for each in walk.others))
    (dq, dothers), (found, dkeyed) = jax.lax.scan(walked, _seeded(start, walk, reverse, rows), walk.blocks())
    dk, dv = (None, None) if not keys_too else (_unblocked(each, 1, walk.length) for each in found)
    dkeyed = tuple(_unblocked(each, each.ndim - 2, walk.length) for each in dkeyed)
    return dq, dk, dv, (walk.terms(dkeyed, dothers) if walk.bias is not None else ())


def _softplus2(gate: jax.Array) -> jax.Array:
    """log2(1 + 2^x) as Rime's launch forms it: its larger part plus the base-2 log of one and the
    smaller's."""
    return jnp.maximum(gate, 0.0) + jnp.log2(1.0 + jnp.exp2(-jnp.abs(gate)))


GATES = {
    "sigmoid": _logistic_f32,
    "silu": _silu_f32,
    "softplus": lambda gate: jnp.float32(math.log(2)) * _softplus2(gate * jnp.float32(LOG2E)),
    "softplus2": _softplus2,
}
"""An output gate's activations by `rime.attention`'s `gate` name, each in f32 as Rime's launch forms it:
softplus `ln(1 + e^x)` and softplus2 `log2(1 + 2^x)` each by its larger part and the base-2 log of one and
the smaller's."""


class Gate(NamedTuple):
    """An output gate in the launch's epilogue (`rime.attention`'s `gate`): the softmax's output `O_u` times
    `scale * act(values)` in f32, `values` `[B, Sq, Hq, Dv]` or one a head (`[B, Sq, Hq, 1]`), `act` its
    `activation`'s (`GATES`)."""

    values: jax.Array
    activation: str
    scale: float = 1.0


def _rotated(y: jax.Array, angles: tuple[jax.Array, jax.Array], rope: str, span: str, *,
             back: bool = False) -> jax.Array:
    """`y` (bshd `[B, S, H, D]`, f32) rotated at its rows' angles (cos and sin `[B or 1, S, rotary / 2]`) as
    `dew.nn.rope.rotate` rotates a head: Rime's `rope` "half" its halves, "interleaved" its adjacent pairs,
    its rotary channels leading or trailing the head (`span`); rotated back (by `-sin`, the transpose) with
    `back`."""
    from dew.nn.rope import rotate

    cos, sin = (each.astype(jnp.float32) for each in angles)
    return rotate(y, cos, -sin if back else sin, pairs="half" if rope == "half" else "adjacent",
                  span="leading" if span == "leading" else "trailing")


class Prologue(NamedTuple):
    """The queries' prologue before their scores (`rime.attention`'s): each head's RMS norm over its width
    (weight `norm` `[D]` at `eps`) and its rotation at its own position's angles (`angles`, f32 cos and sin
    `[B or 1, Sq, rotary / 2]`, `_rotated`'s `rope` and `span`), normed then rotated (`order` "norm_rope") or
    rotated then normed ("rope_norm"). The keys arrive prologued."""

    norm: jax.Array | None = None
    eps: float = 1e-6
    angles: tuple[jax.Array, jax.Array] | None = None
    rope: str = "half"
    span: str = "leading"
    order: str = "norm_rope"

    def operands(self) -> tuple[jax.Array, ...]:
        return (*_present((self.norm,)), *(self.angles or ()))

    def attributes(self) -> dict:
        """Its `rime.attention` attributes, none where unset."""
        angles = self.angles
        rotated = angles is not None
        return {"query_norm": self.norm is not None or None,
                "query_norm_eps": None if self.norm is None else float(self.eps),
                "query_rope": rotated or None, "rope": self.rope if rotated else None,
                "rotary_dim": None if angles is None else 2 * angles[0].shape[-1],
                "rope_span": self.span if rotated else None,
                "prologue_order": self.order if rotated and self.norm is not None else None}

    def applied(self, x: jax.Array, norm: jax.Array | None = None, *, rounded: bool = True) -> jax.Array:
        """The queries `x` (bshd) normed (by `norm`, its own where None) and rotated in f32 as the launch
        takes them, rounded to their dtype (in f32 where not `rounded`, a pullback's form)."""
        from dew.nn.precision import rms_statistics, rms_weighted

        weight = self.norm if norm is None else norm

        def normed(y):
            return y if weight is None else rms_weighted(y, rms_statistics(y, self.eps)[1], weight=weight)

        def rotated(y):
            return y if self.angles is None else _rotated(y, self.angles, self.rope, self.span)

        y = x.astype(jnp.float32)
        for step in (normed, rotated) if self.order == "norm_rope" else (rotated, normed):
            y = step(y)
        return y.astype(x.dtype) if rounded else y


class Rotary(NamedTuple):
    """The rotations a backward takes its queries' and keys' gradients back through (`rime.attention`'s
    `query_rope` and `key_rope`): their angles (`_rotated`'s, the queries' `[B or 1, Sq, rotary / 2]`, the
    keys' `[B or 1, Skv, rotary / 2]`), each its prologue's last step."""

    query_angles: tuple[jax.Array, jax.Array] | None = None
    key_angles: tuple[jax.Array, jax.Array] | None = None
    rope: str = "half"
    span: str = "leading"

    def operands(self) -> tuple[jax.Array, ...]:
        return (*(self.query_angles or ()), *(self.key_angles or ()))

    def attributes(self) -> dict:
        angles = self.query_angles or self.key_angles
        if angles is None:
            return {}
        return {"query_rope": self.query_angles is not None, "key_rope": self.key_angles is not None,
                "rope": self.rope, "rotary_dim": 2 * angles[0].shape[-1], "rope_span": self.span}


def _prologue_taken(operands: tuple[jax.Array, ...], at: int,
                    attributes: dict) -> tuple[Prologue | None, int]:
    """The queries' `Prologue` a forward's attributes state from `operands` at `at`, and the place past it."""
    normed, rotated = bool(attributes.get("query_norm")), bool(attributes.get("query_rope"))
    if not (normed or rotated):
        return None, at
    (norm,), at = _take_optional(operands, at, normed)
    angles = (operands[at], operands[at + 1]) if rotated else None
    at += 2 if rotated else 0
    return Prologue(norm, attributes.get("query_norm_eps") or 1e-6, angles,
                    attributes.get("rope") or "half", attributes.get("rope_span") or "leading",
                    attributes.get("prologue_order") or "norm_rope"), at


def _rotary_taken(operands: tuple[jax.Array, ...], at: int, attributes: dict) -> tuple[Rotary | None, int]:
    """The `Rotary` a backward's attributes state from `operands` at `at`, and the place past it."""
    queries, keys = bool(attributes.get("query_rope")), bool(attributes.get("key_rope"))
    if not (queries or keys):
        return None, at
    query_angles = (operands[at], operands[at + 1]) if queries else None
    at += 2 if queries else 0
    key_angles = (operands[at], operands[at + 1]) if keys else None
    at += 2 if keys else 0
    return Rotary(query_angles, key_angles, attributes.get("rope") or "half",
                  attributes.get("rope_span") or "leading"), at


def gate_applied(out: jax.Array, gate: Gate) -> jax.Array:
    """The gated output `scale * act(gate) * out` in f32 (bshd)."""
    return jnp.float32(gate.scale) * GATES[gate.activation](gate.values.astype(jnp.float32)) * out


def _gate_pulled(dout: jax.Array, out_u: jax.Array, gate: Gate) -> tuple[jax.Array, jax.Array]:
    """A gated output's cotangent `dout` (bshd) back through the gate: the softmax output's `dO_eff` in f32
    and the gate's gradient in its own dtype and shape (summed over the values' width for one a head)."""
    values = gate.values.astype(jnp.float32)
    act, slope = jax.jvp(GATES[gate.activation], (values,), (jnp.ones_like(values),))
    scaled = dout.astype(jnp.float32) * jnp.float32(gate.scale)
    dgate = scaled * out_u * slope
    if gate.values.shape[-1] == 1:
        dgate = jnp.sum(dgate, axis=-1, keepdims=True)
    return scaled * act, dgate.astype(gate.values.dtype)


def _key_block(width: int, keys: int) -> int:
    """The keys the decomposition's walk takes a block (`_Walk`): at most as many as a row's values are wide,
    a block's scores then no larger than the output they weigh, and the most that divide the keys, so none is
    padded: on a mesh XLA inlines a composite that holds a pad (row 20153). Where that takes more than twice
    the blocks, as many as the values are wide, the last block padded."""
    most = min(keys, max(width, 1))
    filling = next(block for block in range(most, 0, -1) if keys % block == 0)
    return filling if 2 * filling >= most else most


_BIAS_TERMS = {"key": 1, "dense": 1, "separable": 2, "band": 1}
"""Each bias form's terms (`Bias.terms`), a band's origins beside its one."""


def _counted(deterministic: bool) -> int:
    """The counters a delta call of `rime.attention` takes where `deterministic`, each a zero operand after
    its `D` terms that its launch returns aliased after its gradients and before a bias's: the turns, then
    the ticket. A backward takes none: a deterministic one, or one pulling its queries' rotations back, runs
    as Rime's two passes, the queries' gradient a pass of its own (`_dq_summed`)."""
    return 2 if deterministic else 0


def _counters(stats: tuple[int, int, int], layout: str, *, deterministic: bool) -> tuple[jax.Array, ...]:
    """`_counted`'s zeros for a delta call of `stats` `(B, Hq, Sq)`: the turns int32 laid as its statistics,
    the ticket int32 `[1]`."""
    if not deterministic:
        return ()
    return _stats(jnp.zeros(stats, jnp.int32), layout), jnp.zeros((1,), jnp.int32)


def _dq_summed(deterministic: bool, turned: bool) -> bool:
    """Whether a backward call of `rime.attention` sums its queries' gradient into a zero operand `dq` its
    launch returns aliased (its atomic adds); a `deterministic` one, or one pulling its queries' rotations
    back (`turned`), writes it whole, a pass of its own over the keys, and takes none."""
    return not (deterministic or turned)


def _stripped(found: tuple[jax.Array, ...], lead: int, taken: int) -> tuple[jax.Array, ...]:
    """A reverse call's results without its `taken` counters, which follow its `lead` gradients."""
    return (*found[:lead], *found[lead + taken:])


def _precision_scope(precision: str):
    """Context setting IEEE fp32 matmuls when `precision == "highest"`, keeping decompositions pure
    zero-closure module functions so `derivatives.seal_span` seals `rime.attention*` spans."""
    return jax.default_matmul_precision("highest") if precision == "highest" else contextlib.nullcontext()


def _surface_decomp(*operands: jax.Array, direction: str, mask: str, scale: float, layout: str = "bhsd",
                    heads: int = 1, spans: bool = False, runs: int = 1, ids: bool = False, bits: bool = False,
                    sinks: str | None = None, initial: str | None = None, values: str = "value",
                    value_dim: int | None = None, accurate: bool = False, grads: str = "all",
                    window_size: int = 0, softcap: bool = False, softcap_val: float | None = None,
                    bias: str | None = None, bias_grads: bool = False, fill: float | None = None,
                    dropout: float | None = None, drop_queries: bool = False, drop_keys: bool = False,
                    query_scales: bool = False, key_scales: bool = False, rounds: float | None = None,
                    gate: str | None = None, output_scale: float | None = None, keeps_ungated: bool = False,
                    keeps_prologued: bool = False, deterministic: bool = False, uses_pdl: bool = False,
                    delta_form: str | None = None, precision: str = "default", output_only: bool = False,
                    output_dtype: str | None = None, **prologue: AttrInput) -> tuple[jax.Array, ...]:
    """`rime.attention`'s own arithmetic over its operands as its attributes order them, in XLA: what a host
    lowering no Rime composite runs, and the meaning a Rime launch holds to. A forward returns its output, its
    base-2 log-sum-exp and that's tail; a delta and a backward take the tail after the log-sum-exp. A
    backward's `delta` operand is its whole `D`, the delta direction's (`_surface_delta_f32`), which takes
    the ungated output in `D`'s place (its `delta_form` "output"'s; the "products" form, a dropping call's,
    `D` from its keys' weights, takes neither it nor a gate), then `D`'s terms in the queries' gradient's,
    and the gate after V; a deterministic backward's two counters follow the queries' gradient. A forward's
    query prologue's operands follow every other input, as a backward's rotary angles do (the bias
    gradients' storage after them); a backward and a delta take the prologued queries and keys in their
    places. Its products at the launch's `precision` (`_precision_scope`)."""
    # The portable delta uses the same score products as the backward, including single-key rows.
    del accurate, uses_pdl, runs, output_only
    with _precision_scope(precision):
        return _surface_decomp_body(
            operands, direction=direction, mask=mask, scale=scale, layout=layout, heads=heads, spans=spans,
            ids=ids, bits=bits, sinks=sinks, initial=initial, values=values, value_dim=value_dim,
            grads=grads, window_size=window_size, softcap=softcap, softcap_val=softcap_val, bias=bias,
            bias_grads=bias_grads, fill=fill, dropout=dropout, drop_queries=drop_queries,
            drop_keys=drop_keys, query_scales=query_scales, key_scales=key_scales, rounds=rounds, gate=gate,
            output_scale=output_scale, keeps_ungated=keeps_ungated, keeps_prologued=keeps_prologued,
            deterministic=deterministic, delta_form=delta_form, output_dtype=output_dtype, prologue=prologue)


def _surface_decomp_body(
    operands: tuple[jax.Array, ...], *, direction: str, mask: str, scale: float, layout: str, heads: int,
    spans: bool, ids: bool, bits: bool, sinks: str | None, initial: str | None, values: str,
    value_dim: int | None, grads: str, window_size: int, softcap: bool, softcap_val: float | None,
    bias: str | None, bias_grads: bool, fill: float | None, dropout: float | None, drop_queries: bool,
    drop_keys: bool, query_scales: bool, key_scales: bool, rounds: float | None, gate: str | None,
    output_scale: float | None, keeps_ungated: bool, keeps_prologued: bool, deterministic: bool,
    delta_form: str | None, output_dtype: str | None, prologue: dict[str, AttrInput],
) -> tuple[jax.Array, ...]:
    forward = direction in ("forward", "fwd")
    in_key = values == "key"
    q, k = operands[0], operands[1]
    at = 2 if in_key else 3
    v = None if in_key else operands[2]
    gated = None
    if gate is not None and direction != "backward":
        gated, at = Gate(operands[at], gate, 1.0 if output_scale is None else float(output_scale)), at + 1
    reverse, counters = None, ()
    products = (delta_form or ("products" if dropout is not None else "output")) == "products"
    if not forward:
        dout, lse, tail = operands[at:at + 3]
        at += 3
        if direction == "delta":
            # The output form reads the ungated output; the products form neither it nor a gate.
            (out,), at = _take_optional(operands, at, not products)
            reverse, at = (dout, lse, tail, out, operands[at]), at + 1
            taken = _counted(bool(deterministic))
            counters, at = tuple(operands[at:at + taken]), at + taken
        else:
            # The delta, then the zero `dq` a summing backward adds its queries' gradient into.
            taken = 1 + int(_dq_summed(bool(deterministic), bool(prologue.get("query_rope"))))
            reverse, at = (dout, lse, tail, *operands[at:at + taken]), at + taken
    walked, at = _walked_parts(operands, at, layout, heads, spans=spans, ids=ids, bits=bits, bias=bias,
                               dropout=dropout, drop_queries=drop_queries, drop_keys=drop_keys,
                               query_scales=query_scales, key_scales=key_scales)
    sink, carried = None, None
    if forward:
        (sink,), at = _take_optional(operands, at, sinks is not None)
        if initial is not None:
            acc = operands[at + 2] if initial == "carried_values" else None
            carried = Carried(_stats_bhs(operands[at], layout, heads),
                              _stats_bhs(operands[at + 1], layout, heads),
                              None if acc is None else _bshd(acc, layout, heads))
            at += 3 if acc is not None else 2
    prologued, rotary = None, None
    if forward:
        prologued, at = _prologue_taken(operands, at, prologue)
    elif direction == "backward":
        rotary, at = _rotary_taken(operands, at, prologue)
    hkv = k.shape[0] // (q.shape[0] // heads) if layout == "bhsd" else k.shape[2]
    qs, ks = _bshd(q, layout, heads), _bshd(k, layout, hkv)
    if prologued is not None:
        qs = prologued.applied(qs)
    vs = ks[..., :value_dim] if v is None else _bshd(v, layout, hkv)
    biased = walked["bias"]
    walk = _walk(qs, ks, vs, () if biased is None else biased.terms, scale=scale, mask=mask,
                 window_size=window_size, softcap=softcap_val if softcap else None, spans=walked["spans"],
                 bias=biased, fill=fill, dropout=walked["dropout"], query_scales=walked["query_scales"],
                 key_scales=walked["key_scales"], rounds=rounds)
    if reverse is None:
        out, lse, tail = _surface_forward_f32(walk, sinks=sink, carried=carried)
        found = gate_applied(out, gated) if gated is not None else out
        if output_dtype is not None:
            # A narrow output (`output_dtype`, the queries' 16-bit dtype): stored rounded once, as the launch
            # stores it, the kept ungated output alike.
            found, out = found.astype(q.dtype), out.astype(q.dtype)
        return (_laid(found, layout), _stats(lse, layout), _stats(tail, layout),
                *((_laid(out, layout),) if gated is not None and keeps_ungated else ()),
                *((_laid(qs, layout),) if prologued is not None and keeps_prologued else ()))
    if direction == "delta":
        dout, lse, tail, out, terms = reverse
        cotangent = _bshd(dout, layout, heads).astype(jnp.float32)
        out_u = None if out is None else _bshd(out, layout, heads).astype(jnp.float32)
        if gated is not None and out_u is None:
            raise ValueError("a gated delta reads its ungated output: the products form takes no gate")
        pulled = () if gated is None or out_u is None else _gate_pulled(cotangent, out_u, gated)
        # D and the backward read the same rounded gate pullback, including a one-key row.
        effective = pulled[0].astype(dout.dtype) if pulled else cotangent
        delta = _surface_delta_f32(
            walk, effective.astype(jnp.float32),
            None if products else out_u,
            _stats_bhs(lse, layout, heads), _stats_bhs(tail, layout, heads), _stats_bhs(terms, layout, heads))
        return (_stats(delta, layout),
                *(() if not pulled else (_laid(effective, layout), pulled[1])), *counters)
    return _surface_backward_decomp(operands, reverse, walk, rotary, layout, heads, hkv, counters,
                                    in_key=in_key, keys_too=grads != "dq", bias_grads=bias_grads)




def _bias_taken(operands, at: int, form: str | None) -> tuple[Bias | None, int]:
    """All attention walks use the same terms and optional band origin."""
    if form is None:
        return None, at
    stop = at + _BIAS_TERMS[form]
    terms = tuple(operands[at:stop])
    if form == "band":
        return Bias(form, terms, operands[stop]), stop + 1
    return Bias(form, terms), stop


def _walked_parts(operands: tuple[jax.Array, ...], at: int, layout: str, heads: int, *, spans: bool,
                  ids: bool, bits: bool, bias: str | None, dropout: float | None, drop_queries: bool,
                  drop_keys: bool, query_scales: bool, key_scales: bool) -> tuple[dict, int]:
    """A call's spans, bias, dropout and quantized scales from `operands` at `at`, as its walk takes them, and
    the place past them."""
    taken = None
    if spans:
        (start, end), at = operands[at:at + 2], at + 2
        (query_ids, key_ids, words), at = _take_optional(operands, at, ids, ids, bits)
        taken = Spans(start, end, query_ids, key_ids, words)
    biased, at = _bias_taken(operands, at, bias)
    dropping = None
    if dropout is not None:
        (seed, rows, heads_at), at = operands[at:at + 3], at + 3
        (queries, keys), at = _take_optional(operands, at, drop_queries, drop_keys)
        dropping = Dropping(dropout, seed, rows, heads_at, queries, keys)
    (query_scaled, key_scaled), at = _take_optional(operands, at, query_scales, key_scales)
    return {"spans": taken, "bias": biased, "dropout": dropping,
            "query_scales": None if query_scaled is None else _stats_bhs(query_scaled, layout, heads),
            "key_scales": None if key_scaled is None else _stats_bhs(key_scaled, layout, heads)}, at


def _surface_backward_decomp(operands: tuple[jax.Array, ...], reverse: tuple, walk: _Walk,
                             rotary: Rotary | None, layout: str, heads: int, hkv: int,
                             counters: tuple[jax.Array, ...], *, in_key: bool, keys_too: bool,
                             bias_grads: bool) -> tuple[jax.Array, ...]:
    """The backward direction's results (`_surface_decomp`): `dq`, then `dk` and `dv` (each query head's
    summed over its key head's group, the values' within the keys' where they are its columns), then its
    `counters` as given (`_counted`'s), then each bias term's; the queries' and keys' rotated back where
    `rotary` names theirs; `dq` added to the zero operand a summing backward takes (`_dq_summed`), after its
    delta among its `reverse` operands."""
    dout, lse, tail, delta, *summed = reverse
    dq, dk, dv, dterms = _surface_backward_f32(
        walk, _bshd(dout, layout, heads), _stats_bhs(lse, layout, heads), _stats_bhs(tail, layout, heads),
        _stats_bhs(delta, layout, heads), keys_too=keys_too)
    if dk is not None and dv is not None:
        dk, dv = (each.reshape(*each.shape[:2], hkv, -1, each.shape[-1]).sum(axis=3) for each in (dk, dv))
        if in_key:
            dk = dk + jnp.pad(dv, [(0, 0)] * 3 + [(0, dk.shape[-1] - dv.shape[-1])])
        if rotary is not None and rotary.key_angles is not None:
            dk = _rotated(dk, rotary.key_angles, rotary.rope, rotary.span, back=True)
    if rotary is not None and rotary.query_angles is not None:
        dq = _rotated(dq, rotary.query_angles, rotary.rope, rotary.span, back=True)
    found = (_laid(dq, layout) + summed[0].astype(jnp.float32) if summed else _laid(dq, layout),)
    if dk is not None and dv is not None:
        found += (_laid(dk, layout),) + (() if in_key else (_laid(dv, layout),))
    found += counters
    if bias_grads:
        found += tuple(each + zero.astype(jnp.float32)
                       for each, zero in zip(dterms, operands[len(operands) - len(dterms):], strict=True))
    return found


def _narrower(side: int, bound: int) -> int:
    """The fewer keys of a side of a query's own two bounds reach (-1 unbounded)."""
    return side if bound < 0 else bound if side < 0 else min(side, bound)


@dataclasses.dataclass(frozen=True)
class _SurfaceWork:
    """`rime.attention`'s work (`WorkRule`) as a fused attention's is counted (`instrumentation.
    attention_work`), never its decomposition's walk (every key block of the square): the pairs its static
    mask lets each query see (`_visible`, the first query's own key the first key), at most `reads` of them
    where given (a selection's budget, QSA's), at its queries' width and its values', a backward's two
    products of each (the queries' gradient's alone one, `grads` "dq") and the scores it recomputes, the
    hardware's alone; a delta's model none, its output form's rows' sums pointwise work, its products form
    (`delta_form`, a dropping call's always: a sink's or dropout's `D` from its keys' weights) recomputing the
    scores and `dP`, a forward's products, the hardware's alone; the most its data takes where its spans
    hide keys beside the mask (`spans`), and within `reached` where given: the keys left and right of its own
    a query reaches beside a static mask that states them not (a call over spans under its static causality
    or window, `dew.nn.attention_masks.KeySpans.reached`)."""

    reads: int | None
    reached: tuple[int, int] | None = None

    def __call__(self, decomposition: Callable, operands: tuple[jax.ShapeDtypeStruct, ...], *, direction: str,
                 mask: str, layout: str, heads: int, window_size: int = 0, value_dim: int | None = None,
                 grads: str = "all", spans: bool = False, delta_form: str | None = None,
                 dropout: float | None = None, fill: float | None = None, **unread: AttrInput) -> Work:
        from dew.telemetry.instrumentation import attention_work

        del decomposition, unread
        products = (delta_form or ("products" if dropout is not None else "output")) == "products"
        if direction == "delta" and not products:
            return Work(0.0, 0.0, bounded=False)
        q, k = operands[0], operands[1]
        batch, query_heads, queries = _stats_shape(q, layout, heads)
        # A finite fill weighs even keys outside the mask and spans. Every tile participates.
        window = (-1, -1)
        if fill is None:
            window = (window_size - 1 if mask == "sliding_window" else -1, -1 if mask == "full" else 0)
            if self.reached is not None:
                window = (_narrower(window[0], self.reached[0]), _narrower(window[1], self.reached[1]))
        model, hardware = attention_work(
            queries, k.shape[1], window, first=0, reads=self.reads if fill is None else None,
            rows=batch * query_heads,
            width=q.shape[-1], value=operands[2].shape[-1] if value_dim is None else value_dim,
            backward=direction == "backward", keys_too=grads != "dq")
        return Work(0.0 if direction == "delta" else model, hardware, bounded=spans and fill is None)


def _surface_attributes(q: jax.Array, *, layout: str, heads: int, mask: str, scale: float, window_size: int,
                        softcap: float | None, spans: Spans | None, bias: Bias | None, fill: float | None,
                        dropout: Dropping | None, value_dim: int | None, accurate: bool | None,
                        precision: str, uses_pdl: bool) -> dict:
    """The attributes a forward and its backward state alike (`rime.attention`'s, none where unset): its
    products' `precision` ("highest": an fp32 call's in IEEE fp32's accuracy, `Precision`; "default" TF32's)
    among them."""
    sc_on, sc_val = _softcap_pair(softcap)
    return {
        "mask": mask, "scale": float(scale),
        "window_size": window_size if mask == "sliding_window" else None,
        "softcap": sc_on, "softcap_val": sc_val, "uses_pdl": uses_pdl, "layout": layout,
        "heads": q.shape[2] if layout == "bshd" else heads, "spans": True if spans is not None else None,
        "runs": None if spans is None or spans.runs == 1 else spans.runs,
        "ids": True if spans is not None and spans.query_ids is not None else None,
        "bits": True if spans is not None and spans.bits is not None else None,
        "bias": None if bias is None else bias.form, "fill": None if fill is None else float(fill),
        "dropout": None if dropout is None else float(dropout.rate),
        "drop_queries": True if dropout is not None and dropout.queries is not None else None,
        "drop_keys": True if dropout is not None and dropout.keys is not None else None,
        "values": "key" if value_dim is not None else None, "value_dim": value_dim, "accurate": accurate,
        "precision": None if precision == "default" else precision}


def _taken(*parts: Spans | Bias | Dropping | None) -> tuple[jax.Array, ...]:
    """The operands of each part given, in order."""
    return tuple(each for part in parts if part is not None for each in part.operands())


def attention_surface(q: jax.Array, k: jax.Array, v: jax.Array | None = None, *, scale: float,
                      layout: str = "bshd", mask: str = "full", window_size: int = 0,
                      softcap: float | None = None, spans: Spans | None = None, bias: Bias | None = None,
                      fill: float | None = None, dropout: Dropping | None = None,
                      sinks: jax.Array | None = None, carried: Carried | None = None,
                      value_dim: int | None = None, heads: int = 1, accurate: bool | None = None,
                      query_scales: jax.Array | None = None, key_scales: jax.Array | None = None,
                      rounds: float | None = None, gate: Gate | None = None, keeps_ungated: bool = False,
                      prologue: Prologue | None = None, keeps_prologued: bool = False,
                      precision: str = "default", uses_pdl: bool = False, reads: int | None = None,
                      reached: tuple[int, int] | None = None, rounded: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.attention`'s forward over `layout`'s Q, K and V (`bshd` `[B, S, H, D]`, `bhsd`
    `[B * H, S, D]`, `heads` of Q's rows a batch row), V the leading `value_dim` columns of K where `v` is
    None: the output in V's width, f32 or stored narrow where `rounded` (`_narrow_output`), and the softmax's
    base-2 log-sum-exp in the statistics' layout (`[B, Hq, Sq]`, bhsd's `[B * Hq, Sq]`). `spans` the keys
    each query sees beside `mask`; `bias` added to each capped logit, a hidden key's `fill` where given;
    `dropout` within the probabilities' product with the values; `sinks` a logit a query head (`[Hq]`) or a
    query and head (`[B, Sq, Hq]`) of no value,
    `carried` the softmax's state before its first key. It returns the log-sum-exp's tail third (`lse_tail`,
    in its layout): the part of log2 of a row's total its f32 log-sum-exp dropped, which a row of fills alone
    holds whole, and which its delta and backward take. A quantized call (A3) multiplies each
    logit before the cap by its query's `query_scales` and its key's `key_scales` (f32, the statistics'
    layout over its queries and its keys), and with `rounds` codes each weight at its row's exact maximum
    (`min(round(rounds p), floor(rounds))`) into the values' product, its total the weights' own; it starts
    from no sinks or carried state. Its `prologue` norms and rotates the queries before their scores (bshd;
    its keys arrive prologued), and its `gate` multiplies the output (`Gate`); a call keeping its residuals
    returns the softmax's ungated output (`keeps_ungated`) and then the prologued queries
    (`keeps_prologued`) after the rest. Its products at `precision`: TF32's at the default, an fp32 call's,
    IEEE fp32's accuracy at the highest (its fp32 operands split into TF32 parts). Without a fill, `reads`
    bounds the keys per query and `reached` bounds the keys on either side of it (`_SurfaceWork`). `rounded`
    where its caller rounds the output to the queries' dtype as it returns it and no backward reads it."""
    if (v is None) != (value_dim is not None):
        raise ValueError("values from the keys' leading columns take their width (`value_dim`), and V none")
    if sinks is not None and carried is not None:
        raise ValueError("a call starts from its sinks or from a carried state, never both")
    if rounds is not None and (sinks is not None or carried is not None):
        raise ValueError("a quantized call's coded weights start from no sinks or carried state")
    initial = _initial(carried)
    ops = [q, k, *(() if v is None else (v,)), *(() if gate is None else (gate.values,)),
           *_taken(spans, bias, dropout), *_present((query_scales, key_scales)),
           *(() if sinks is None else (sinks,)),
           *(() if carried is None else (each for each in carried if each is not None)),
           *(() if prologue is None else prologue.operands())]
    return _emit_working(
        "rime.attention", _surface_decomp, _SurfaceWork(reads, reached), *ops, direction="forward",
        **_gate_attributes(gate),
        keeps_ungated=True if gate is not None and keeps_ungated else None,
        keeps_prologued=True if prologue is not None and prologue.operands() and keeps_prologued else None,
        **({} if prologue is None else prologue.attributes()),
        sinks=None if sinks is None else ("head" if sinks.ndim == 1 else "query"), initial=initial,
        output_dtype=_narrow_output(q, rounded=rounded, accurate=accurate),
        query_scales=True if query_scales is not None else None,
        key_scales=True if key_scales is not None else None, rounds=None if rounds is None else float(rounds),
        **_surface_attributes(q, layout=layout, heads=heads, mask=mask, scale=scale, window_size=window_size,
                              softcap=softcap, spans=spans, bias=bias, fill=fill, dropout=dropout,
                              value_dim=value_dim, accurate=accurate, precision=precision,
                              uses_pdl=uses_pdl))


def stored_output_dtype(q: jax.Array, *, rounded: bool, accurate: bool | None = None) -> jnp.dtype:
    """The dtype `attention_surface` returns its output in: the queries' where it stores it narrow
    (`_narrow_output`), else f32."""
    return jnp.dtype(q.dtype if _narrow_output(q, rounded=rounded, accurate=accurate) else jnp.float32)


def _narrow_output(q: jax.Array, *, rounded: bool, accurate: bool | None) -> str | None:
    """The dtype a forward stores its output in (`rime.attention`'s `output_dtype`): the queries' own where
    they are 16-bit, its caller rounds the output to them and nothing else reads it (`rounded`), and the
    launch's forms (`formed_accurate`) are fast, so no pass rounds an fp32 output after the launch. None
    (fp32) otherwise: the accurate forms keep the output their walk sums, and a backward's delta reads the
    output its walk sums, whose bf16 rounding would sit in each row's `D` against products near it."""
    dtype = jnp.dtype(q.dtype)
    if (not rounded or formed_accurate(accurate)
            or dtype not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))):
        return None
    return _dtype_tag(dtype)


def _gate_attributes(gate: Gate | None) -> dict:
    """A gate's `rime.attention` attributes (its activation's name and its scale), none without one."""
    if gate is None:
        return {}
    return {"gate": gate.activation, "output_scale": None if gate.scale == 1.0 else float(gate.scale)}


def attention_surface_delta(q: jax.Array, k: jax.Array, v: jax.Array | None, dout: jax.Array,
                            out: jax.Array, lse: jax.Array, lse_tail: jax.Array, *, scale: float,
                            layout: str = "bshd", mask: str = "full", window_size: int = 0,
                            softcap: float | None = None, spans: Spans | None = None,
                            bias: Bias | None = None, fill: float | None = None,
                            dropout: Dropping | None = None, products: bool = False,
                            dlse: jax.Array | None = None, carried: Carried | None = None,
                            value_dim: int | None = None, heads: int = 1, accurate: bool | None = None,
                            gate: Gate | None = None, deterministic: bool = False,
                            precision: str = "default", uses_pdl: bool = False, reads: int | None = None,
                            reached: tuple[int, int] | None = None) -> tuple[jax.Array, ...]:
    """Emit `rime.attention`'s delta of `attention_surface`'s call: its backward's `D` (f32, the statistics'
    layout) from its output's cotangent `dout`, its base-2 `lse` and that's `lse_tail`, plus its terms: the
    base-2 log-sum-exp's cotangent `dlse` times -log2(e). Its output form `rowsum(dO o O)` reads the output
    `out`; its `products` form (a dropping call's always) `sum P z dP` from its keys' weights, which no
    rounding of the output enters (a row a sink dominates, whose `dP - D` is all but zero), a `carried`
    state's values' share of the output among its terms, its weight `2^((m0 log2(e) - lse) - tail)` times
    `dO . acc0`. A gated call's `out` is its ungated output and `dout` the gated output's cotangent: then
    `(D, dO_eff, dgate)`, the cotangent through the gate (in `dout`'s dtype, which the backward takes) and
    the gate's gradient (`_gate_pulled`); else `(D,)`. A gated products call takes two: its gate's pullback
    (the output form's), then its products `D` from the cotangent through the gate (the products form takes
    no gate, a pullback per row no key tile walks). A prologued call's `q` and `k` are its prologued queries
    and keys. A `deterministic` call sums a products `D`'s partials in a fixed order over two counters of
    zeros (`_counters`). `reads` and `reached` as `attention_surface`'s."""
    products = products or dropout is not None
    given = {"scale": scale, "layout": layout, "mask": mask, "window_size": window_size, "softcap": softcap,
             "spans": spans, "bias": bias, "fill": fill, "dlse": dlse, "carried": carried,
             "value_dim": value_dim, "heads": heads, "accurate": accurate, "deterministic": deterministic,
             "precision": precision, "uses_pdl": uses_pdl, "reads": reads, "reached": reached}
    if gate is not None and products:
        _, effective, dgate = attention_surface_delta(q, k, v, dout, out, lse, lse_tail, gate=gate, **given)
        (delta,) = attention_surface_delta(q, k, v, effective, out, lse, lse_tail, dropout=dropout,
                                           products=True, **given)
        return delta, effective, dgate
    terms = (jnp.zeros(lse.shape, jnp.float32) if dlse is None
             else -dlse.astype(jnp.float32) * jnp.float32(LOG2E))
    if products and carried is not None and carried.acc is not None:
        weight = jnp.exp2((_stats_bhs(carried.m, layout, heads).astype(jnp.float32) * jnp.float32(LOG2E)
                           - _stats_bhs(lse, layout, heads).astype(jnp.float32))
                          - _stats_bhs(lse_tail, layout, heads).astype(jnp.float32))
        cotangent = _bshd(dout, layout, heads).astype(jnp.float32)
        rowed = jnp.sum(cotangent * _bshd(carried.acc, layout, heads).astype(jnp.float32), axis=-1)
        terms = terms + _stats(weight * jnp.moveaxis(rowed, 1, 2), layout)
    counters = _counters(_stats_shape(q, layout, heads), layout, deterministic=deterministic)
    ops = [q, k, *(() if v is None else (v,)), *(() if gate is None else (gate.values,)), dout, lse, lse_tail,
           *(() if products else (out.astype(jnp.float32),)), terms, *counters, *_taken(spans, bias, dropout)]
    return _stripped(tuple(_emit_working(
        "rime.attention", _surface_decomp, _SurfaceWork(reads, reached), *ops, direction="delta",
        **_gate_attributes(gate),
        deterministic=True if deterministic else None, delta_form="products" if products else None,
        **_surface_attributes(q, layout=layout, heads=heads, mask=mask, scale=scale, window_size=window_size,
                              softcap=softcap, spans=spans, bias=bias, fill=fill, dropout=dropout,
                              value_dim=value_dim, accurate=accurate, precision=precision,
                              uses_pdl=uses_pdl))),
        1 if gate is None else 3, len(counters))


def attention_surface_backward(q: jax.Array, k: jax.Array, v: jax.Array | None, dout: jax.Array,
                               lse: jax.Array, lse_tail: jax.Array, delta: jax.Array, *, scale: float,
                               layout: str = "bshd", mask: str = "full", window_size: int = 0,
                               softcap: float | None = None, spans: Spans | None = None,
                               bias: Bias | None = None, fill: float | None = None,
                               dropout: Dropping | None = None, value_dim: int | None = None,
                               heads: int = 1, dq_only: bool = False, accurate: bool | None = None,
                               output_only: bool = False,
                               rotary: Rotary | None = None, deterministic: bool = False,
                               precision: str = "default", uses_pdl: bool = False, reads: int | None = None,
                               reached: tuple[int, int] | None = None) -> tuple[jax.Array, ...]:
    """Emit `rime.attention`'s backward of `attention_surface`'s call (without sinks or a carried state, whose
    gradients `initial_gradients` states) from its base-2 `lse` and that's `lse_tail`, its output's
    cotangent `dout` and its `D` (`delta`, `attention_surface_delta`'s): `(dq, dk, dv, *dbias)`, each fp32,
    `dk` holding the values' gradient where V is K's leading columns (no `dv`), `dq` alone with `dq_only`, a
    gradient of each of `bias`'s terms after them, laid out as its term; a prologued call's `q` and `k` its
    prologued queries and keys, whose gradients `rotary` rotates back to before their rotations, and a gated
    call's `dout` the delta's `dO_eff`. A `deterministic` call, or one rotating its queries' gradient back,
    writes that gradient whole in a pass of its own (Rime's two passes); any other sums it into a zero
    operand (`_dq_summed`). `output_only` certifies that only the output contributes a cotangent
    and all softmax mass comes from these keys, without sinks, prior state or a mask fill. Then
    a row with a single visible key has exactly zero score derivative."""
    terms = () if bias is None else bias.terms
    turned = rotary is not None and rotary.query_angles is not None
    summed = _dq_summed(deterministic, turned)
    ops = [q, k, *(() if v is None else (v,)), dout, lse, lse_tail, delta,
           *((jnp.zeros(q.shape, jnp.float32),) if summed else ()), *_taken(spans, bias, dropout),
           *(() if rotary is None else rotary.operands()),
           *(jnp.zeros(term.shape, jnp.float32) for term in terms)]
    return tuple(_emit_working(
        "rime.attention", _surface_decomp, _SurfaceWork(reads, reached), *ops, direction="backward",
        grads="dq" if dq_only else None, output_only=True if output_only else None,
        bias_grads=True if bias is not None else None, deterministic=True if deterministic else None,
        **({} if rotary is None else rotary.attributes()),
        **_surface_attributes(q, layout=layout, heads=heads, mask=mask, scale=scale, window_size=window_size,
                              softcap=softcap, spans=spans, bias=bias, fill=fill, dropout=dropout,
                              value_dim=value_dim, accurate=accurate, precision=precision,
                              uses_pdl=uses_pdl)))


def initial_gradients(dout: jax.Array, delta: jax.Array, lse: jax.Array, lse_tail: jax.Array, *,
                      sinks: jax.Array | None = None,
                      carried: Carried | None = None) -> tuple[jax.Array, ...]:
    """The gradients of a forward's sinks or carried state, which its backward leaves out, from its output's
    cotangent `dout` (bshd `[B, Sq, Hq, Dv]`), `delta` (the backward's `D`, `[B, Hq, Sq]`) and its base-2
    `lse` and that's `lse_tail` (`[B, Hq, Sq]`), per row: a sink's `-D 2^((sink log2(e) - lse) - tail)`
    (summed over batch rows and queries for a head's sink); a carried state's, its weight `w0 = 2^((m0
    log2(e) - lse) - tail)`, `dacc0 = dO w0`, `dl0 = -D w0` and `dm0 = w0 (dO . acc0 - D l0)`."""
    delta, lse, tail = delta.astype(jnp.float32), lse.astype(jnp.float32), lse_tail.astype(jnp.float32)
    if sinks is not None:
        sink = (sinks.astype(jnp.float32)[None, :, None] if sinks.ndim == 1
                else jnp.moveaxis(sinks.astype(jnp.float32), 2, 1))
        dsink = -delta * jnp.exp2((sink * jnp.float32(LOG2E) - lse) - tail)
        return (jnp.sum(dsink, axis=(0, 2)),) if sinks.ndim == 1 else (jnp.moveaxis(dsink, 1, 2),)
    assert carried is not None
    weight = jnp.exp2((carried.m.astype(jnp.float32) * jnp.float32(LOG2E) - lse) - tail)  # [B, Hq, Sq]
    cotangent = jnp.moveaxis(dout.astype(jnp.float32), 1, 2)  # [B, Hq, Sq, Dv]
    dl0 = -delta * weight
    if carried.acc is None:
        return weight * (-delta * carried.total.astype(jnp.float32)), dl0
    acc0 = jnp.moveaxis(carried.acc.astype(jnp.float32), 1, 2)
    dm0 = weight * (jnp.sum(cotangent * acc0, axis=-1) - delta * carried.total.astype(jnp.float32))
    return dm0, dl0, jnp.moveaxis(cotangent * weight[..., None], 1, 2)


_CODES = {jnp.dtype(jnp.int8): "s8", jnp.dtype(jnp.float8_e4m3fn): "e4m3"}
"""A quantized cache's codes' `codes` attribute, by their dtype."""


class DecodeCache(NamedTuple):
    """A decode call's cache as `rime.attention_decode_*` reads it, where it lies: the keys `[B, S, KV, D]`,
    a cache's rows `[R, S, KV, D]` each batch row reads by `sources` (int32 `[B]`), or a pool's pages,
    head-major `[KV, P, page, D]` (else `[P, page, KV, D]`), each batch row's by `table` (int32
    `[B, pages]`); the values likewise, or none where they are the keys' leading `value_dim` columns; codes
    (s8, f8e4m3fn, or MXFP8's e4m3 under block-32 E8M0 scales) dequantized in the walk by `scales`, the
    keys' and the values' (the keys' alone where the values are theirs): a key's `[R or B, KV, S]` (a
    pool's `[KV, P, page]`), or a pool's block-32 `[KV, P, page, D / 32]`."""

    keys: jax.Array
    values: jax.Array | None = None
    sources: jax.Array | None = None
    table: jax.Array | None = None
    head_major: bool = True
    scales: tuple[jax.Array, ...] | None = None
    value_dim: int | None = None

    @property
    def page_size(self) -> int:
        return 0 if self.table is None else self.keys.shape[2 if self.head_major else 1]

    @property
    def length(self) -> int:
        """The keys a batch row's walk can reach: its cache's, its pages' whole."""
        return self.keys.shape[1] if self.table is None else self.table.shape[1] * self.page_size

    @property
    def kv_heads(self) -> int:
        return self.keys.shape[0] if self.table is not None and self.head_major else self.keys.shape[-2]

    @property
    def width(self) -> int:
        """The values' width: `value_dim` where they are the keys' columns (all of them where it states
        none)."""
        if self.values is not None:
            return self.values.shape[-1]
        return self.keys.shape[-1] if self.value_dim is None else self.value_dim

    @property
    def codes(self) -> str | None:
        """`codes`: a quantized cache's codes, int8 ('s8') or e4m3 ('e4m3'), None where it holds values."""
        return _CODES.get(jnp.dtype(self.keys.dtype))

    @property
    def scale_form(self) -> str | None:
        """`kv_scales`: a key's scale ('token') or a block of 32 columns' ('block32')."""
        return None if self.scales is None else ("block32" if self.scales[0].ndim == 4 else "token")

    def operands(self) -> tuple[jax.Array, ...]:
        """Its keys and values, which `rime.attention_decode_*` takes after the query (`reads` after the
        spans and lengths)."""
        return (self.keys, *(() if self.values is None else (self.values,)))

    def reads(self) -> tuple[jax.Array, ...]:
        """The table or the sources where given."""
        return _present((self.table, self.sources))

    def rows(self, pool: jax.Array, scale: jax.Array | None) -> jax.Array:
        """`pool`'s keys each batch row reads, `[B, S, KV, D]` fp32, dequantized by `scale` where given as
        their format decodes them (`kv_formats.dequantize`: a token's scale, or MXFP8's block of 32)."""
        from dew.nn.kv_formats import dequantize

        if self.table is not None:
            held = (jnp.moveaxis(pool[:, self.table], 0, 3) if self.head_major else pool[self.table])
            laid = held.reshape(self.table.shape[0], -1, *held.shape[3:])
        else:
            laid = pool if self.sources is None else pool[self.sources]
        if scale is None:
            return laid.astype(jnp.float32)
        if self.table is not None:
            per = jnp.moveaxis(scale[:, self.table], 0, 3)  # [B, pages, page, KV(, D / 32)]
            per = per.reshape(self.table.shape[0], -1, *per.shape[3:])
        else:
            per = jnp.swapaxes(scale if self.sources is None else scale[self.sources], 1, 2)  # [B, S, KV]
        return dequantize(laid, per, jnp.dtype(jnp.float32))


def _decode_attributes(cache: DecodeCache, *, scale: float, spans: Spans | None, bias: Bias | None,
                       sinks: jax.Array | None,
                       carried: Carried | None, softcap: float | None, accurate: bool | None, precision: str,
                       uses_pdl: bool) -> dict:
    """The attributes `rime.attention_decode_direct` and `_split_kv` state alike (none where unset): its
    products' `precision` as a surface's (`attention_surface`), which a decode on the forward's tiles takes
    (TF32's at the default, an fp32 call's IEEE accuracy at the highest) and its vector kernels exceed."""
    sc_on, sc_val = _softcap_pair(softcap)
    return {
        "scale": float(scale), "mask": "full", "page_size": cache.page_size,
        "kv_head_major_pages": True if cache.table is not None and cache.head_major else None,
        "sources": True if cache.sources is not None else None,
        "spans": True if spans is not None else None,
        "runs": None if spans is None or spans.runs == 1 else spans.runs,
        "ids": True if spans is not None and spans.query_ids is not None else None,
        "bits": True if spans is not None and spans.bits is not None else None,
        "sinks": None if sinks is None else ("head" if sinks.ndim == 1 else "query"),
        "bias": None if bias is None else bias.form,
        "initial": _initial(carried), "kv_scales": cache.scale_form, "codes": cache.codes,
        "values": "key" if cache.value_dim is not None else None, "value_dim": cache.value_dim,
        "softcap": sc_on, "softcap_val": sc_val, "accurate": accurate,
        "precision": None if precision == "default" else precision, "uses_pdl": uses_pdl}


def _initial(carried: Carried | None) -> str | None:
    """`initial`: a carried state's form, its values with it ('carried_values') or not."""
    return None if carried is None else ("carried" if carried.acc is None else "carried_values")


def _decode_decomp(*operands: jax.Array, scale: float, page_size: int = 0, kv_head_major_pages: bool = False,
                   sources: bool = False, spans: bool = False, ids: bool = False, bits: bool = False,
                   bias: str | None = None, sinks: str | None = None, initial: str | None = None,
                   kv_scales: str | None = None,
                   codes: str | None = None, values: str | None = None, value_dim: int | None = None,
                   softcap: bool = False, softcap_val: float | None = None,
                   requested_splits: int | None = None, gate: str | None = None,
                   output_scale: float | None = None, precision: str = "default",
                   **unread: AttrInput) -> tuple[jax.Array, jax.Array]:
    """`rime.attention_decode_direct`'s and `_split_kv`'s arithmetic in XLA (`DecodeCache`): each query of
    each batch row over its row's first `kv_lens` keys, within its `spans` where given, as
    `rime.attention`'s walk takes them (`_surface_forward_f32`). Direct (`requested_splits` None) its output
    in the query's dtype `[B, T, H, Dv]` and base-2 log-sum-exp `[B, H, T]` from its sinks and carried
    state; split, its partials `[B * H, T, splits, Dv]` and their base-2 log-sum-exps (the walk's whole the
    first split's), the sinks and carried state the merge's. Direct, an output `gate` after the carried state
    (`[B, T, H, Dv]` or a head's `[B, T, H, 1]`, `Gate`) gates its output in f32 before it is rounded once, as
    the merge's epilogue does (`attention_decode_split`'s derivative). Its products at the launch's
    `precision` (`_precision_scope`), so its declared tangent is the derivative of what the launch
    computes."""
    del unread
    with _precision_scope(precision):
        return _decode_decomp_body(
            operands, scale=scale, page_size=page_size, kv_head_major_pages=kv_head_major_pages,
            sources=sources, spans=spans, ids=ids, bits=bits, bias=bias, sinks=sinks, initial=initial,
            kv_scales=kv_scales, codes=codes, values=values, value_dim=value_dim, softcap=softcap,
            softcap_val=softcap_val, requested_splits=requested_splits, gate=gate,
            output_scale=output_scale)


def _decode_decomp_body(
    operands: tuple[jax.Array, ...], *, scale: float, page_size: int, kv_head_major_pages: bool,
    sources: bool, spans: bool, ids: bool, bits: bool, bias: str | None, sinks: str | None,
    initial: str | None, kv_scales: str | None, codes: str | None, values: str | None,
    value_dim: int | None, softcap: bool, softcap_val: float | None, requested_splits: int | None,
    gate: str | None, output_scale: float | None,
) -> tuple[jax.Array, jax.Array]:
    q, k = operands[:2]
    in_key = values == "key"
    v = None if in_key else operands[2]
    at = 2 if in_key else 3
    taken = None
    if spans:
        (start, end), at = operands[at:at + 2], at + 2
        (query_ids, key_ids, words), at = _take_optional(operands, at, ids, ids, bits)
        taken = Spans(start, end, query_ids, key_ids, words)
    kv_lens, at = operands[at], at + 1
    (table, rows), at = _take_optional(operands, at, page_size > 0, sources)
    scaled = kv_scales is not None
    (k_scale, v_scale), at = _take_optional(operands, at, scaled, scaled)
    terms, at = _bias_taken(operands, at, bias)
    (sink,), at = _take_optional(operands, at, sinks is not None)
    carried = None
    if initial is not None:
        acc = operands[at + 2] if initial == "carried_values" else None
        carried, at = Carried(operands[at], operands[at + 1], acc), at + (3 if acc is not None else 2)
    gating = None if gate is None else Gate(operands[at], gate, 1.0 if output_scale is None else output_scale)
    del codes
    cache = DecodeCache(k, v, rows, table, kv_head_major_pages, None, value_dim)
    keys = cache.rows(k, k_scale)
    vals = keys[..., :value_dim] if v is None else cache.rows(v, v_scale)
    # The keys past a row's length are no key of it: every query's span ends there.
    bound = kv_lens.astype(jnp.int32)[:, None]
    if taken is None:
        taken = Spans(jnp.zeros(q.shape[:2], jnp.int32), jnp.broadcast_to(bound, q.shape[:2]))
    else:
        taken = taken._replace(end=jnp.minimum(taken.end, bound if taken.end.ndim == 2 else bound[..., None]))
    walk = _walk(q, keys, vals, () if terms is None else terms.terms, scale=scale, mask="full",
                 window_size=0, softcap=softcap_val if softcap else None, spans=taken, bias=terms,
                 fill=None, dropout=None)
    split = requested_splits is not None
    out, lse, _ = _surface_forward_f32(walk, sinks=None if split else sink,
                                       carried=None if split else carried)
    if not split:
        return (out if gating is None else gate_applied(out, gating)).astype(q.dtype), lse
    batch, queries, heads, width = out.shape
    splits = max(1, requested_splits)
    partials = jnp.swapaxes(out, 1, 2).reshape(batch * heads, queries, width)
    return (_first_split(partials, splits, 2),
            _first_split(lse.reshape(batch * heads, queries), splits, 2, -math.inf))



def _decode_operands(q: jax.Array, kv_lens: jax.Array, cache: DecodeCache, spans: Spans | None,
                     bias: Bias | None, sinks: jax.Array | None, carried: Carried | None) -> list[jax.Array]:
    """A direct or split decode's operands in `rime.attention_decode_*`'s order: the query, the cache's keys
    and values, spans, lengths, table or sources, scale pair, logit bias, sinks and carried state."""
    scales = cache.scales or ()
    if cache.values is None and len(scales) == 1:
        # The ABI reserves both slots even when the values are columns of the keys.
        scales = scales * 2
    return [q, *cache.operands(), *_taken(spans), kv_lens, *cache.reads(), *scales, *_taken(bias),
            *(() if sinks is None else (sinks,)), *(() if carried is None else _present(carried))]


def attention_decode_direct(q: jax.Array, cache: DecodeCache, kv_lens: jax.Array, *, scale: float,
                            spans: Spans | None = None, bias: Bias | None = None,
                            sinks: jax.Array | None = None, carried: Carried | None = None,
                            softcap: float | None = None, accurate: bool | None = None,
                            precision: str = "default",
                            uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_direct`, one launch: `q` `[B, T, H, D]` over each batch row's first
    `kv_lens` (int32 `[B]`) keys of its `cache` (`DecodeCache`), within `spans` where given, from `sinks`
    (`[H]` or `[B, T, H]`, each one more key) and a `carried` state (`[B, H, T]` natural statistics,
    `[B, T, H, Dv]` values): its output in `q`'s dtype and its base-2 log-sum-exp `[B, H, T]`."""
    # Its work its walk's over every key the cache holds, the most its rows' cached lengths take.
    return _emit_working("rime.attention_decode_direct", _decode_decomp, bounded_products_work,
                         *_decode_operands(q, kv_lens, cache, spans, bias, sinks, carried),
                         **_decode_attributes(cache, scale=scale, spans=spans, bias=bias, sinks=sinks,
                                              carried=carried,
                                              softcap=softcap, accurate=accurate, precision=precision,
                                              uses_pdl=uses_pdl))


def attention_decode_split_kv(q: jax.Array, cache: DecodeCache, kv_lens: jax.Array, *, scale: float,
                              splits: int, spans: Spans | None = None, bias: Bias | None = None,
                              softcap: float | None = None,
                              accurate: bool | None = None, precision: str = "default",
                              uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_split_kv` at `splits` (Rime's plan's, `attention_decode_merge` folding the
    sinks and carried state): `attention_decode_direct`'s call's partials `[B * H, T, splits, Dv]` f32 and
    their base-2 log-sum-exps `[B * H, T, splits]`."""
    return _split_kv(_decode_operands(q, kv_lens, cache, spans, bias, None, None), splits,
                     _decode_attributes(cache, scale=scale, spans=spans, bias=bias, sinks=None, carried=None,
                                        softcap=softcap, accurate=accurate, precision=precision,
                                        uses_pdl=uses_pdl))


def _split_kv(operands: Sequence[jax.Array], splits: int,
              attrs: Mapping[str, AttrInput]) -> tuple[jax.Array, jax.Array]:
    """`rime.attention_decode_split_kv` of its `operands` and `attrs` (`_decode_operands`,
    `_decode_attributes`) at `splits`."""
    return _emit_working("rime.attention_decode_split_kv", _decode_decomp, bounded_products_work, *operands,
                         requested_splits=splits, **attrs)


def attention_decode_split(q: jax.Array, cache: DecodeCache, kv_lens: jax.Array, *, scale: float,
                           splits: int, spans: Spans | None = None, bias: Bias | None = None,
                           sinks: jax.Array | None = None, carried: Carried | None = None,
                           softcap: float | None = None, accurate: bool | None = None,
                           precision: str = "default", uses_pdl: bool = False,
                           gate: Gate | None = None) -> jax.Array:
    """A decode step of `q` `[B, T, H, D]` over each batch row's first `kv_lens` keys of its `cache` in
    `splits` launches (`attention_decode_split_kv`) and their merge folding the `sinks`, a `carried` state
    and an output `gate` (`attention_decode_merge`, `attention_decode_direct`'s layouts): `[B, T, H, Dv]` in
    `q`'s dtype, gated in f32 and rounded once.
    Its derivative is the direct walk's (`_decode_decomp` of every key at once), of the one function the
    launches compute: the merge weighs its partials at their base-2 log-sum-exps, each rounded once, which
    holds its value to the launches' accuracy but took a sink's tangent (`-out p_sink`, its weight's gap
    from those anchors) to three times an fp32 reference's error from float64, whatever the splits."""
    from dew.nn.derivative_kinds import KernelGlue
    from dew.nn.derivatives import contracted, declared_tangent

    given = {"scale": scale, "spans": spans, "bias": bias, "softcap": softcap, "accurate": accurate,
             "precision": precision, "uses_pdl": uses_pdl}
    split_attrs = _decode_attributes(cache, sinks=None, carried=None, **given)
    # The attributes the composite states, its unset ones left at the decomposition's defaults.
    whole = {name: value for name, value in {**_decode_attributes(cache, sinks=sinks, carried=carried,
                                                                  **given), **_gate_attributes(gate)}.items()
             if value is not None}
    inputs = _decode_operands(q, kv_lens, cache, spans, bias, None, None)
    count = len(inputs)
    if gate is not None:
        # The merge gates every row, query and head (`[B, T, H, Dv]` or a head's `[B, T, H, 1]`): a hook's
        # axes its rows, queries or heads share (`attention._side_shards`) laid out to them.
        gate = gate._replace(values=jnp.broadcast_to(gate.values, (*q.shape[:3], gate.values.shape[-1])))
    # The span reads its operands alone, and of the sinks, carried state and gate only what is static:
    # capturing a caller's tracer leaves the span no statement (`derivatives._span_key`), traced afresh at
    # every call, and prevents planner replay.
    sinking, carrying = sinks is not None, None if carried is None else type(carried)
    gated = None if gate is None else (gate.activation, gate.scale)

    def launched(*operands: jax.Array) -> jax.Array:
        query = operands[0]
        rows, queries, heads, _ = query.shape
        partials, sums = _split_kv(operands[:count], splits, split_attrs)
        held = list(operands[count:])
        sink = held.pop(0) if sinking else None
        gating = None if gated is None else Gate(held.pop(), *gated)
        merged, _ = attention_decode_merge(partials, sums, out_dtype=query.dtype, sinks=sink,
                                           carried=None if carrying is None else carrying(*held),
                                           gate=gating, accurate=accurate, uses_pdl=uses_pdl)
        return jnp.swapaxes(merged.reshape(rows, heads, queries, -1), 1, 2)

    def walked(*operands: jax.Array) -> jax.Array:
        return _decode_decomp(*operands, **whole)[0]

    def tangent(primals, tangents):
        # The value the declared function's own, so a derivative of this rule meets the rule again.
        return declared(*primals), jax.jvp(walked, primals, tangents)[1]

    declared = contracted("test_the_paged_decode_kernel_holds_every_order")(
        declared_tangent(KernelGlue(), launched, tangent))
    return declared(*inputs, *_present((sinks,)), *(() if carried is None else _present(carried)),
                    *(() if gate is None else (gate.values,)))


def _attention_decode_merge_decomp(partial_o: jax.Array, partial_lse: jax.Array, *rest: jax.Array,
                                   sinks: str | None = None, initial: str | None = None,
                                   gate: str | None = None, output_scale: float | None = None,
                                   accurate: bool = False, uses_pdl: bool = False,
                                   _out_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    """The partials `[B * H, T, splits, Dv]` merged as finished states (`means.merged_state`, the convex
    mean), each anchored at its base-2 log-sum-exp at a total of one, beside the sinks (a natural logit of no
    value) and a carried state (its natural maximum, its total and its values' over it) as more, their
    anchors taken to base 2: `[B * H, T, Dv]` in `_out_dtype` and the merged base-2 log-sum-exp `[B * H,
    T]`. Base-2 anchors are a fold's (`means.Units`), each weighed by `exp2` of its gap, `ln 2 log2(e)`
    one in f32. An output `gate` last (`[B, T, H, Dv]` or a head's `[B, T, H, 1]` in `_out_dtype`, `Gate`)
    gates the merged output in f32 before it is rounded once."""
    from dew.nn import means

    del accurate, uses_pdl
    rows, queries, _, width = partial_o.shape
    anchors = [partial_lse.astype(jnp.float32)]
    outs, totals = [partial_o.astype(jnp.float32)], [jnp.ones_like(anchors[0])]
    (sink,), at = _take_optional(rest, 0, sinks is not None)
    if sink is not None:
        laid = (jnp.broadcast_to(sink[None, :, None], (rows // sink.shape[0], sink.shape[0], queries))
                if sink.ndim == 1 else jnp.moveaxis(sink, 2, 1))
        anchors.append(laid.reshape(rows, queries, 1).astype(jnp.float32) * jnp.float32(LOG2E))
        outs.append(jnp.zeros((rows, queries, 1, width), jnp.float32))
        totals.append(jnp.ones((rows, queries, 1), jnp.float32))
    if initial is not None:
        m, total = (each.reshape(rows, queries, 1).astype(jnp.float32) for each in rest[at:at + 2])
        acc = (jnp.zeros((rows, queries, 1, width), jnp.float32) if initial == "carried"
               else jnp.swapaxes(rest[at + 2], 1, 2).reshape(rows, queries, 1, width).astype(jnp.float32))
        anchors.append(m * jnp.float32(LOG2E))
        outs.append(means.finished(acc, total))
        totals.append(total)
        at += 2 if initial == "carried" else 3
    gating = None if gate is None else Gate(rest[at], gate, 1.0 if output_scale is None else output_scale)
    merged, total, anchor = means.merged_state(
        jnp.concatenate(outs, axis=2), jnp.concatenate(totals, axis=-1), jnp.concatenate(anchors, axis=-1),
        means.Units(math.log(2.0), compensated=False), axis=2)
    some = means.holding(total)
    lse = jnp.where(some, anchor + jnp.log2(jnp.where(some, total, 1.0)), -jnp.inf)
    if gating is not None:
        # The gate bshd, each head's rows laid as the merge's `[B * H, T]`.
        laid = jnp.swapaxes(gating.values, 1, 2).reshape(rows, queries, gating.values.shape[-1])
        merged = gate_applied(merged, gating._replace(values=laid))
    return merged.astype(_out_dtype), lse


@functools.cache
def _merge_of(out_dtype: jnp.dtype) -> Callable[..., tuple[jax.Array, jax.Array]]:
    """`_attention_decode_merge_decomp` of one output dtype: one function a dtype, so a plan
    (`common._plan_of`) and a trace each key it once."""
    return functools.partial(_attention_decode_merge_decomp, _out_dtype=out_dtype)


def attention_decode_merge(partial_o: jax.Array, partial_lse: jax.Array, *, out_dtype: jnp.dtype,
                           sinks: jax.Array | None = None, carried: Carried | None = None,
                           gate: Gate | None = None, accurate: bool | None = None,
                           uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_merge` of `attention_decode_split_kv`'s partials, folding the call's
    `sinks` (`[H]` or `[B, T, H]`) and `carried` state (`[B, H, T]` natural statistics, `[B, T, H, Dv]`
    values) after them, its output `gate` (`Gate`, its values `[B, T, H, Dv]` or a head's `[B, T, H, 1]` in
    `out_dtype`) in its epilogue in f32: `[B * H, T, Dv]` in `out_dtype`, rounded once, and the base-2
    log-sum-exp `[B * H, T]`."""
    # `out_dtype` is the bridge's from `results[0].dtype` (no attribute).
    decomp = _merge_of(jnp.dtype(out_dtype))
    return _emit_working("rime.attention_decode_merge", decomp, zero_work, partial_o, partial_lse,
                 *(() if sinks is None else (sinks,)), *(() if carried is None else _present(carried)),
                 *(() if gate is None else (gate.values,)),
                 sinks=None if sinks is None else ("head" if sinks.ndim == 1 else "query"),
                 initial=_initial(carried), accurate=accurate, uses_pdl=uses_pdl, **_gate_attributes(gate))
