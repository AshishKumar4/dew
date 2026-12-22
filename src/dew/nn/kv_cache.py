"""How a decode cache stores its keys and values: dense or paged, full precision or quantized.

`open_kv_cache` keeps the cursor and the compact slot positions. A `KVCache`
value names the storage layout behind them, and `KVStore` reads and writes
that storage inside one attention module.

Dense storage is one `[rows, capacity, kv_heads, head_dim]` block per row.
Paged storage is one pool `[kv_heads, pages, page_size, head_dim]` shared by
every row, which is the layout the Pallas TPU paged attention kernel reads.
A `[rows, capacity // page_size]` page table maps slot `s` to page
`table[row, s // page_size]` at offset `s % page_size`. With pages, a server
can assign pages on demand, share the pages of a common prefix, and hold more
than `pages * page_size / capacity` rows while they are short. A pool split
into `groups` gives each equal group of rows its own part of the pool,
indexed from the part's start. A server whose mesh splits rows `n` ways then
reads and writes only the pages each device holds, and does not gather the
whole pool.

A quantized cache stores int8 or float8 (e4m3) values with one float32 scale
per token and head, and dequantizes them on read. The scale is the absmax
over the head's features divided by the format's largest value. int8 keys
are stored rotated by the orthonormal Hadamard matrix over head_dim, the way
QuaRot (arXiv:2404.00456) rotates its cache, so a few outlier channels
(Qwen3's keys) do not set the whole per-token scale. The query gets the same
rotation (`Append.query`), and every logit stays the same because
`H Hᵀ = I`. Values and float8 keys are not rotated, because e4m3 rounds each
element relative to itself. On Qwen3-0.6B over wikitext-2, compared with a
bf16 cache, perplexity changed by +0.66 for unrotated int8 and +0.008 for
rotated int8, and by -0.03 for unrotated float8 and +1.03 for rotated float8
(docs/concepts/inference.md).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, Protocol, get_args, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from flax import linen as nn, struct
from jax.sharding import PartitionSpec as P
from typing_extensions import TypeIs

from dew import _cache
from dew._records import ADDED
from dew.layout import prefix_sum
from dew.mesh import LayoutRefused, logical_spec, mesh_axes
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed_at
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.host_memory import fetched, fetched_at, on_host, placed_like, stored_at
from dew.nn.kernels import decode_attention, generation
from dew.nn.kernels.generation import INHERENT, Choice, Route, backend, published
from dew.nn.kernels.selection import Kernel, Op, Requirement, decided
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.precision import (
    at_least_fp32,
    correctly_rounded_divide,
    declares_fp32_products,
    exact_float32,
    float32_einsum,
)
from dew.nn.protocols import computes_in
from dew.nn.scatter import DROPPED
from dew.nn.sharding import manual_map, sequence_shards

if TYPE_CHECKING:
    from dew.nn.inputs import Admitted

_log = logging.getLogger(__name__)

KVDtype = Literal["int8", "float8_e4m3fn"]
"""The storage formats a quantized cache takes."""
PagedKernel = Literal["template", "triton", "tpu"]
"""The paged decode kernels `KVStore.paged_kernel` returns and `KVStore.decode` runs."""
_PAGED_KERNELS: frozenset[str] = frozenset(get_args(PagedKernel))


def _is_paged_kernel(kernel: str) -> TypeIs[PagedKernel]:
    """Narrow a selector's kernel name to `PagedKernel` against its declared literal members."""
    return kernel in _PAGED_KERNELS


TABLE = "page_table"
"""A paged cache's per-row page table, `[rows, capacity // page_size]`."""
CURSOR = "cache_index"
"""The per-row count of tokens a cache holds (`cache_positions`)."""
POSITION = "next_position"
"""A wrapper's per-row next position, past the last its row holds (`dew.nn.inputs.next_position`),
which for a text row is its cursor's count of tokens."""
ROW_CURSORS = frozenset({CURSOR, POSITION})
"""The per-row cursors a paged server seats a row at, from the row's own place in its pages."""
PLACES = "cached_places"
"""Each cached key's place, kept beside the key where a chunk or ALiBi reads it (`Append.places`)."""
GROUPS = {"image_groups": "cached_image_groups", "block_groups": "cached_block_groups"}
"""Each cached key's image or block group (`dew.nn.inputs.AttentionMetadata`), kept beside the key where a
layer reads it (`Append.groups`), by the field's name."""
DOCUMENTS = "cached_documents"
"""Each cached key's document, numbered from 1 along its row (`Append.documents`), which every cache keeps
but one of a document a row (`KVCache.documents`): a cached call's tokens read their own document's keys
alone, however many a row holds."""
SCALES = frozenset({"key_scale", "value_scale"})
"""A quantized pool's scale leaves (`scale_shape`)."""
BOUND = "value_bound"
"""Each written token's and key head's largest value magnitude, float32, laid out as a scale is
(`scale_shape`): the bound a decode reads on its values' magnitudes, which chooses the attention template's
common kernel or its scaled one with no pass over the cache (`attention_decode.attend`'s `bounds`). The
values as the decode reads them, the payload that serves as them (`payloads`): a quantized cache's largest
code times its scale, in float32, before the dequantized values' cast, which a 16-bit read can exceed by
half its ulp (a factor of 1 + 2^-8 at most). The decode's rule keeps a binade for that rounding: it skips
the scaled walk only where a row's summed bound is below 2^126, and a value 1 + 2^-8 past its bound
still sums far below the 2^127 a row's sums must stay under (`attention_decode.attend`). 0 where nothing
is written. Kept only where a decode chooses by it (`KVSpec.bounded`)."""
PER_TOKEN_HEAD = frozenset({*SCALES, BOUND})
"""The leaves holding one float32 a token and key head (`scale_shape`): a quantized pool's scales and a
cache's value bound."""
INDEX_KEYS, INDEX_PLACES, INDEX_STARTS = "qsa_index_keys", "qsa_index_places", "qsa_index_starts"
INDEX_WINDOWS, INDEX_FIRSTS = "qsa_windows", "qsa_window_firsts"
"""A QSA layer's slot leaves (`SlotLeaf`): its indexer's raw keys and their rotary places and each slot's
document's first slot, a slot's each, and its windows' keys and their first slots, a window's each
(`dew.nn.mixers.attention`, `dew.nn.qsa`)."""
SLOT_LEAVES = frozenset({INDEX_KEYS, INDEX_PLACES, INDEX_STARTS, INDEX_WINDOWS, INDEX_FIRSTS})
"""The leaves a module may keep beside its store's keys (`KVSpec.slot_leaves`), each pooled as the keys are
(`POOLED`): a slot leaf of another name is refused (`KVSpec.leaves`), so a paged pool's every leaf moves with
its pages through admission, a prefix's pages, regrouping, a bank and a host tier."""
POOLED = frozenset({"cached_key", "cached_value", *SCALES, BOUND, PLACES, DOCUMENTS, *GROUPS.values(),
                    *SLOT_LEAVES})
"""The leaves a paged cache keeps in its shared pool rather than per row."""
ROUNDING_KEYS = "rounding_keys"
"""A per-row cache leaf, each row's key data of its stochastic-rounding stream `[rows, words]`, which a
decoding layer that rounds stochastically (a quantized memory's moving weights) folds with each token's
place and head, so a row's draws are its request's key's and its places' alone; a serving driver writes
it from the request's key (`with_rounding_keys`), zeros where none does."""

_LIMITS = {"int8": 127.0, "float8_e4m3fn": E4M3_MAX}


def _typed(leaf) -> None:
    """A frozen leaf spec's `shape` as a tuple of ints and its `dtype` a NumPy dtype (`Opened`,
    `SlotLeaf`)."""
    object.__setattr__(leaf, "shape", tuple(int(size) for size in leaf.shape))
    object.__setattr__(leaf, "dtype", jnp.dtype(leaf.dtype))


@dataclasses.dataclass(frozen=True)
class Opened:
    """One decode-cache leaf as its holder opens it: its shape, its dtype, and what it holds before any
    write, `fill` (the value every element takes, or a function of no argument that builds the leaf: a
    paged cache's page table). Each holder states its leaves so, its `cache_spec`, and both its decode's
    first write and `init_cache` open them from that statement (`cache_variables`, `materialized`), so
    neither can open a leaf the other does not. The dtype is the one the holder's writes carry, which
    `kept` holds them to. A slot leaf's entry holds a run of `per` slots (`SlotLeaf.per`), written where
    its run's last slot is (`paged_places`); 1 for every other leaf."""

    shape: tuple[int, ...]
    dtype: jax.typing.DTypeLike
    fill: float | int | bool | Callable[[], jax.Array] = 0
    per: int = 1

    def __post_init__(self) -> None:
        _typed(self)

    def __call__(self) -> jax.Array:
        if callable(self.fill):
            return self.fill()
        return jnp.full(self.shape, self.fill, self.dtype)


type CacheSpec = Mapping[str, Opened | CacheSpec]
"""A cache's leaves as their holders state them (`Opened`), nested as the modules that hold them are: a
holder's own leaves under their names, each child's under the child's name."""


@runtime_checkable
class HoldsCache(Protocol):
    """A module that keeps a decode cache states it: its leaves for `rows` rows, its children's under their
    names (`CacheSpec`), which its decode's writes and `init_cache` both open."""

    def cache_spec(self, rows: int) -> CacheSpec: ...


def cache_of(module: nn.Module, rows: int) -> CacheSpec:
    """`module`'s decode cache for `rows` rows as it states it (`HoldsCache`), none for a module that keeps
    none."""
    return module.cache_spec(rows) if isinstance(module, HoldsCache) else {}


@dataclasses.dataclass(frozen=True)
class Opening:
    """A cache variable the call that reads it opened (`cache_variables`): the call reads it as opened and
    writes nothing to it, so a call that opens a cache only opens it, as `init_cache` and an initialization
    do, and the call after it writes its first tokens."""

    variable: nn.Variable

    @property
    def value(self):
        return self.variable.value


def cache_variables(module: nn.Module, spec: Mapping[str, object]) -> dict[str, nn.Variable | Opening]:
    """`module`'s cache variables `spec` states, each an `Opened` leaf or a tree of them (a memory's
    weights): the cache's where the cache holds it, else opened as `spec` states it (`Opening`)."""
    held = {}
    for name, value in spec.items():
        opening = not module.has_variable("cache", name)
        variable = module.variable("cache", name, functools.partial(jax.tree.map, _open, value))
        held[name] = Opening(variable) if opening else variable
    return held


def _open(leaf: Opened) -> jax.Array:
    return leaf()


def stacked_spec(specs: Sequence[CacheSpec]) -> CacheSpec:
    """The cache of a run of like layers, each of `specs` one layer's alike, stacked on a leading layer
    axis as a scanned run's bank keeps it (`dew.nn.backbones.decoder_stack.StackView`)."""
    def stacked(*leaves: Opened) -> Opened:
        first = leaves[0]
        if any(leaf.shape != first.shape or leaf.dtype != first.dtype or leaf.per != first.per
               for leaf in leaves):
            raise ValueError(f"a run's layers keep alike caches, got {leaves}")
        fill = first.fill
        if callable(fill) or any(leaf.fill != fill for leaf in leaves):
            # Each layer's own fill, a page table's among them, stacked.
            fill = functools.partial(lambda held: jnp.stack([leaf() for leaf in held]), leaves)
        return Opened((len(leaves), *first.shape), first.dtype, fill, first.per)

    return jax.tree.map(stacked, *specs)


def put_opened(module: nn.Module, spec: CacheSpec) -> None:
    """Put the cache `spec` states into `module`'s cache collection, each leaf opened (`materialized`), under
    the names the holders keep them by, its children's in theirs: a model's `init_cache`, which traces no
    forward."""
    for name, value in materialized(spec).items():
        module.put_variable("cache", name, value)


def materialized(spec: CacheSpec) -> dict:
    """The cache `spec` states, each leaf opened (`Opened`): what `init_cache` returns, with no forward
    traced."""
    return jax.tree.map(_open, dict(spec))


def written_as(name: str, leaf: jax.typing.DTypeLike, written: jax.typing.DTypeLike) -> None:
    """Refuse a write to the cache leaf `name` of values in another dtype than the leaf's, which its
    holder's spec states (`Opened`): a defect of the spec or of the write, raised by the leaf's name
    rather than converted."""
    if jnp.dtype(written) != jnp.dtype(leaf):
        raise TypeError(f"the cache leaf {name!r} holds {jnp.dtype(leaf)} as its holder states it, and a "
                        f"write gave {jnp.dtype(written)}")


def stated(spec: Mapping[str, object], name: str, shape: tuple[int, ...],
           dtype: jax.typing.DTypeLike) -> None:
    """Refuse a forward whose cache leaf `name` is `shape` in `dtype` where its holder's `spec` states it
    otherwise: a defect of the spec's rule, raised by the leaf's name (`written_as`)."""
    leaf = spec[name]
    assert isinstance(leaf, Opened), f"{name!r} is a tree of leaves, which a forward states leaf by leaf"
    written_as(name, leaf.dtype, dtype)
    if leaf.shape != tuple(shape):
        raise ValueError(f"the cache leaf {name!r} is {list(leaf.shape)} as its holder states it, and its "
                         f"forward computes {list(shape)}")


_STAGED: contextvars.ContextVar[bool] = contextvars.ContextVar("dew_staged_decode", default=False)
"""Whether a decode call keeps each state it overwrites after every token it feeds (`staged`)."""
_HELD: contextvars.ContextVar[jax.Array | None] = contextvars.ContextVar("dew_held_rows", default=None)
_REACH: contextvars.ContextVar[int | None] = contextvars.ContextVar("dew_cache_reach", default=None)
"""The slots of each row a call's reads take at most (`reaching`), None for every slot the cache holds."""


@contextlib.contextmanager
def reaching(slots: int | None) -> Iterator[None]:
    """Within the block, every read of a cache's stores (`KVStore`) takes each row's first `slots` slots
    alone: a paged pool's through each row's first pages of its table, a dense cache's slot leaves
    (`SlotLeaf`) their entries within them. A serving step whose rows hold at most `slots` tokens after it
    (the server's host knows each row's extent) reads, scores and attends that much, not the whole capacity:
    a QSA layer's indexer scores `slots / ratio` windows, and one whose rows hold no more than its budget
    reads every key as plain attention does. None reads every slot. The caller states it, a static choice of
    its program: no row writes or reads past it."""
    token = _REACH.set(slots)
    try:
        yield
    finally:
        _REACH.reset(token)


STAGED = "staged_cache"
"""The collection a staged call (`staged`) keeps each cache leaf it overwrites in, after every token it
feeds: the leaf's own path, the call's tokens an axis before the leaf's rows (`row_axis`)."""


@contextlib.contextmanager
def staged() -> Iterator[None]:
    """Within the block, a decode call keeps each cache leaf it overwrites rather than appends to (a
    recurrent mixer's state, a convolution's window, a selection) after every token it feeds as well as
    after the call, in the `STAGED` collection (`kept`), which the call holds mutable, so `committed` keeps
    any prefix of the call: a speculative block's one verify of its candidates, which keeps those the
    target accepts (row 17289). A leaf written at its tokens' places behind the row's cursor, or keyed by
    them, its writer declaring it so (`kept(..., positioned=True)`, a key pool's `put_variable`), and a
    cursor (`ROW_CURSORS`), are written as ever: the commit sets the cursor back. A staged call's write of
    any other leaf after its last token alone is refused (`kept`), so no rejected token's state is kept."""
    token = _STAGED.set(True)
    try:
        yield
    finally:
        _STAGED.reset(token)


@contextlib.contextmanager
def holding(rows: jax.Array | None) -> Iterator[None]:
    """Within the block, every write of a cache's stores (`KVStore`: its keys and values, their scales, its
    slot leaves, a mixed call's tokens) drops each token of a row `rows` holds (`[rows]` bool, the cache's
    rows; none held where None): a looped call's passes after a row's last, over one cache its passes share,
    write none of its entries, so the cache holds each row's last pass's as that pass wrote them, wherever
    its writer placed them (row 17667: a retention after the passes restored a compressed window at a slot
    its writer placed none at; row 17668: it moved an offloaded pool's every entry a token).
    `kv_retention.kept_rows` keeps the rows' leaves a store writes none of."""
    token = _HELD.set(rows)
    try:
        yield
    finally:
        _HELD.reset(token)


def pooled_as(entering: Mapping, current: Mapping | None) -> dict:
    """`entering`, a layer's (or a run's) cache entries, with every KV store's positional leaves (`POOLED`,
    dense and paged alike) as `current` holds them: a later pass over one cache its passes share starts from
    its row state and cursors as the step entered them (`decoder_stack.SharedPassView`), while keeping
    positional payloads as the pass before left them so `holding` drops held rows' writes without resetting
    or re-selecting full KV buffers."""
    if not isinstance(current, Mapping):
        return dict(entering)
    return {
        name: (current[name] if name in POOLED and name in current
               else pooled_as(value, current.get(name)) if isinstance(value, Mapping) else value)
        for name, value in entering.items()
    }


def is_staged() -> bool:
    """Whether the call is a staged one (`staged`): each state it overwrites written after every token."""
    return _STAGED.get()


def committed(before: Mapping[str, object], after: Mapping[str, object], steps: Mapping[str, object],
              kept_tokens: jax.Array, whole: jax.Array | None = None) -> dict:
    """The cache a staged call (`staged`) leaves where each row keeps the first `kept_tokens` `[rows]` of
    the tokens it fed, from the cache `before` the call, the one `after` it and the states the call kept
    after every token (`steps`, its `STAGED` collection): each cursor (`ROW_CURSORS`) moved on by the kept
    tokens of those the call moved it by (a cursor the call left, a drafter's, as it was); each leaf
    `steps` holds its value after the row's last kept token, `before`'s where the row keeps none; every
    other leaf `after`'s: the call wrote it at its tokens' places behind the cursor or keyed by them, or not
    at all, as `kept` holds a staged call's writes to (a leaf it overwrites keeps a value after each token
    in `steps`), so a slot past the cursor is read by no call and written again as the row refills it. A row
    `whole` names (`[rows]`, one whose call rebuilt its caches) keeps `after`'s every leaf."""
    stepped = dict(jax.tree_util.tree_flatten_with_path(steps)[0])

    def keep(path: tuple[jax.tree_util.KeyEntry, ...], held, wrote):
        axis = row_axis(path)
        rows = (1,) * axis + (-1,) + (1,) * (jnp.ndim(held) - axis - 1)
        each = stepped.get(path)
        if leaf_name(path) in ROW_CURSORS:
            left = held + jnp.minimum(kept_tokens.reshape(rows).astype(held.dtype), wrote - held)
        elif each is not None:
            index = jnp.clip(kept_tokens - 1, 0, each.shape[axis] - 1)
            index = index.reshape((1,) * (axis + 1) + rows[axis:])
            last = jnp.squeeze(jnp.take_along_axis(each, index, axis=axis), axis)
            left = jnp.where((kept_tokens > 0).reshape(rows), last.astype(held.dtype), held)
        else:
            return wrote
        return left if whole is None else jnp.where(whole.reshape(rows), wrote, left)

    return jax.tree_util.tree_map_with_path(keep, before, after)


def kept(held: nn.Variable | Opening, value, name: str, *, positioned: bool = False) -> None:
    """Write `value` to the cache variable `held`, named `name`, which holds its dtypes and shapes as its
    holder's spec states (`Opened`), a leaf or a tree of them: a value of another is refused by the
    variable's name (`written_as`). Under a staged call (`staged`) a value after each token the call feeds,
    a leading axis of them, is kept in the `STAGED` collection and its last written to the cache; a value
    after the call alone is refused, a rejected token's write left in it, but for a cursor (`ROW_CURSORS`)
    and a leaf `positioned`, written at its tokens' places behind the row's cursor or keyed by them (an
    index's keys, a compressor's pooled entries, a selection keyed by its origin), which the commit's cursor
    sets back (`committed`). A variable the call opened takes no write (`Opening`)."""
    leaves, structure = jax.tree.flatten(held.value)
    written, written_structure = jax.tree.flatten(value)
    if written_structure != structure:
        raise ValueError(f"the cache variable {name!r} holds {structure} as its holder states it, and a "
                         f"write gave {written_structure}")
    steps = is_staged() and all(new.ndim == leaf.ndim + 1 and new.shape[1:] == leaf.shape
                                for leaf, new in zip(leaves, written, strict=True))
    for leaf, new in zip(leaves, written, strict=True):
        written_as(name, leaf.dtype, new.dtype)
        if leaf.shape != (new.shape[1:] if steps else new.shape):
            raise ValueError(f"the cache leaf {name!r} holds {list(leaf.shape)} as its holder states it, and "
                             f"a write gave {list(new.shape)}")
    if isinstance(held, Opening):
        return
    if is_staged() and not steps and not positioned and name not in ROW_CURSORS:
        raise ValueError(f"a staged call (a speculative block's verify) wrote the cache leaf {name!r} after "
                         "its last token alone, which keeps a rejected token's write: keep it after each "
                         "token the call feeds, a leading axis of them, or write it at the tokens' places "
                         "behind the row's cursor (positioned)")
    if steps:
        if not held.scope.is_mutable_collection(STAGED):
            raise ValueError(f"a staged call keeps {name!r} after every token in the {STAGED!r} collection, "
                             f"which this call holds immutable: apply it with {STAGED!r} mutable")
        held.scope.put_variable(STAGED, held.name, value)
        value = jax.tree.map(lambda each: each[-1], value)
    held.value = value


def compute_dtype(module: nn.Module, dtype: jax.typing.DTypeLike | None) -> jnp.dtype:
    """The dtype a module's activations carry, which its cache keeps them in (`computes_in` of its `dtype`
    and its parameters, read only where it states none: a module bound to no scope states its cache's)."""
    return computes_in(dtype, {} if dtype is not None else module.variables.get("params", {}))


def cursor(rows: int) -> dict[str, Opened]:
    """The cursor's leaf (`CURSOR`) for `rows` rows: each row's count of the tokens it holds, none at
    first (`cache_positions`)."""
    return {CURSOR: Opened((rows,), jnp.int32)}


def leaf_name(path: tuple[jax.tree_util.KeyEntry, ...]) -> str | None:
    """The variable name a cache leaf's path ends in."""
    if not path:
        return None
    last = path[-1]
    if not isinstance(last, jax.tree_util.DictKey):
        return None
    name = last.key
    return name if isinstance(name, str) else None


def row_axis(path: tuple[jax.tree_util.KeyEntry, ...]) -> int:
    """The axis a decode cache leaf at `path` holds its rows on: the second under a scanned run's bank
    (`layers_3_7`, which a decode over a banked store keeps, its layers' leaves stacked first,
    `dew.nn.backbones.decoder_stack.StackView`), the first elsewhere. A paged pool keeps no rows; under a
    bank, its own axes follow the layers' too."""
    # The stack's naming imports the mixers, which import this module.
    from dew.nn.backbones.layer_names import group_layers

    banked = any(isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str)
                 and len(group_layers(key.key) or ()) > 1 for key in path)
    return int(banked)


def continued_rows(held: Mapping[str, object], fresh: Mapping[str, object], cursors: jax.Array, *,
                   tables: jax.Array | None = None,
                   rows: Callable[[tuple[jax.tree_util.KeyEntry, ...], jax.Array], jax.Array] | None = None
                   ) -> Mapping[str, object]:
    """A decode cache whose rows continue what `held` holds of them, the one way a row resumes from the
    tokens its cache holds (a prompt's next piece, a prefix its pages share): each row's next slot its
    cursor `cursors` (the count of tokens it holds; 0 starts it), its page table `tables` where its layout
    pages, the pooled leaves `held`'s (the pages and slots every row reads, `POOLED`), and its own leaves (a
    recurrent mixer's memory, its documents' records) `held`'s where it continues and `fresh`'s, as the
    model allocates them, where it starts. `rows` reads a leaf's rows of `held` where the caller seats them
    elsewhere (a server's slots); the rows in place where None."""
    continues = cursors > 0

    def view(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array, new: jax.Array) -> jax.Array:
        name = leaf_name(path)
        if name == TABLE and tables is not None:
            return jnp.broadcast_to(tables, new.shape)
        if name in ROW_CURSORS:
            # A text row's next position is its count of tokens (`POSITION`).
            return jnp.broadcast_to(cursors, new.shape)
        if name in POOLED:
            return leaf
        axis = row_axis(path)
        kept = leaf if rows is None else rows(path, leaf)
        return jnp.where(continues.reshape(cursors.shape[0], *(1,) * (kept.ndim - axis - 1)), kept, new)

    return jax.tree_util.tree_map_with_path(view, held, fresh)


def with_rounding_keys(cache: Mapping[str, object], keys: jax.Array) -> Mapping[str, object]:
    """`cache` with every `ROUNDING_KEYS` leaf holding `keys`, each row's key data, every layer's under a
    run's bank (`row_axis`)."""
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.broadcast_to(keys.astype(leaf.dtype), leaf.shape)
        if leaf_name(path) == ROUNDING_KEYS else leaf, cache)


def with_rounding_keys_of(fresh: Mapping[str, object], held: Mapping[str, object]) -> Mapping[str, object]:
    """`fresh`, a cache allocated anew, with the `ROUNDING_KEYS` leaves `held`, the rows' cache before
    it, keeps: a rebuilt cache's rows round by their own keys still."""
    return jax.tree_util.tree_map_with_path(
        lambda path, new, old: old if leaf_name(path) == ROUNDING_KEYS else new, fresh, held)


def overflowed(cache: Mapping[str, object], capacity: int) -> jax.Array:
    """`[rows]`: whether a row's decode calls appended more real tokens than its cache's `capacity`.

    Every cursor counts each real token a call appends, writes past `capacity` drop, and the cursor
    never falls back, so a cursor past capacity is the row's lasting record that later calls read an
    incomplete prefix. `generate` and the server refuse such a prompt on the host first; a caller
    appending with `apply(decode=True)` itself checks this after its calls."""
    beyond = [jnp.any(leaf.reshape(-1, leaf.shape[-1]) > capacity, axis=0)
              for path, leaf in jax.tree_util.tree_leaves_with_path(cache) if leaf_name(path) == CURSOR]
    if not beyond:
        raise ValueError("this cache keeps no cursor, so it has no capacity to overflow")
    return functools.reduce(jnp.logical_or, beyond)


def is_paged(cache: Mapping[str, object]) -> bool:
    """Whether any layer of `cache` keeps a paged pool."""
    return any(leaf_name(path) == TABLE for path, _ in jax.tree_util.tree_leaves_with_path(cache))


@dataclasses.dataclass(frozen=True)
class KVCache:
    """The storage layout of a decode cache.

    `quantized` stores keys and values in that format with per-token, per-head
    scales. int8 keys are Hadamard-rotated, which needs a power-of-two
    head_dim. `page_size` pages the cache, and `capacity` must be a multiple of
    it. `pages` is the size of the pool. None gives every row enough pages for
    its whole capacity, and a smaller pool is for a server to assign
    (`dew.inference.serving.Server`). `groups` splits a paged pool among equal
    groups of rows, so the row count and `pages` must both divide by it.
    `offloaded` keeps the keys and values (`POOLED`, a paged pool's or each
    row's) in host memory, as Hugging Face's offloaded cache keeps them: each
    layer's is brought to the device for its step and written back after it
    (`dew.nn.host_memory`), so a server's cache is bounded by the
    host's memory rather than the device's. `documents` keeps each slot's
    document, so a cached call may pack several a row; without it a row is one
    document (a server's request), which no layer's step writes or searches for.
    """

    quantized: KVDtype | None = None
    page_size: int | None = None
    pages: int | None = None
    groups: int = 1
    offloaded: bool = False
    documents: bool = dataclasses.field(default=True, repr=False, metadata={ADDED: True})

    def __post_init__(self) -> None:
        if self.quantized is not None and self.quantized not in _LIMITS:
            raise ValueError(f"quantized is one of {sorted(_LIMITS)} or None, got {self.quantized!r}")
        if self.page_size is not None and (type(self.page_size) is not int or self.page_size < 1):
            raise ValueError(f"page_size must be a positive integer, got {self.page_size!r}")
        if self.pages is not None:
            if self.page_size is None:
                raise ValueError("a page count needs a page_size")
            if type(self.pages) is not int or self.pages < 1:
                raise ValueError(f"pages must be a positive integer, got {self.pages!r}")
        if type(self.groups) is not int or self.groups < 1:
            raise ValueError(f"groups must be a positive integer, got {self.groups!r}")
        if self.groups > 1 and self.page_size is None:
            raise ValueError("groups split a paged pool; a dense cache is already split by its rows")
        if self.pages is not None and self.pages % self.groups:
            raise ValueError(f"a pool of {self.pages} pages does not split into {self.groups} equal groups")

    def storage(self, dtype: jnp.dtype) -> jnp.dtype:
        """Return the dtype that the cache stores values of `dtype` in."""
        return jnp.dtype(dtype) if self.quantized is None else jnp.dtype(self.quantized)

    def key_rotation(self, head_dim: int) -> jax.Array | None:
        """Return the rotation that stored keys are in and a query must take, or None for unrotated keys."""
        return hadamard(head_dim) if self.quantized == "int8" else None


def quantize(values: jax.Array, dtype: KVDtype) -> tuple[jax.Array, jax.Array]:
    """`values` `[..., head_dim]` in `dtype`, and the float32 scale per vector.

    The scale maps the vector's absmax to the format's largest value. A vector
    whose scale would not be a normal float32 (all zeros, or an absmax below
    the format's largest times float32's least normal, 448 * 2**-126 for
    float8) keeps scale one, so its codes are the format's rounding of the
    values themselves, zeros, and it dequantizes to them: a subnormal scale
    divides to codes no dequantize recovers, or flushes to zero where the
    device flushes subnormals.

    The format's scale is a float32, the absmax over the format's largest value as IEEE division rounds it
    (`correctly_rounded_divide`): XLA takes a division by that constant as a product by its rounded
    reciprocal, a scale an ulp off the format's on a CPU and an H100 alike (row 6296). Each code is the
    format's rounding of the value times the scale's reciprocal, itself IEEE division's: one rounded
    product a value, the division one per vector. Each is computed at the values' width (float32 for
    16-bit ones, a float64 model's in float64) and rounded to float32, a float32 run's own bit for bit.
    """
    wide = values.astype(jnp.promote_types(values.dtype, jnp.float32))
    amax = jnp.max(jnp.abs(wide), axis=-1)
    scaled_amax = correctly_rounded_divide(amax, jnp.asarray(_LIMITS[dtype], amax.dtype)).astype(jnp.float32)
    scale = jnp.where(scaled_amax >= jnp.finfo(jnp.float32).tiny, scaled_amax, 1.0)
    inverse = correctly_rounded_divide(jnp.ones((), wide.dtype), scale.astype(wide.dtype))
    scaled = (wide * inverse[..., None]).astype(jnp.float32)
    if dtype == "int8":
        return jnp.clip(jnp.rint(scaled), -127, 127).astype(jnp.int8), scale
    return scaled.astype(jnp.dtype(dtype)), scale


def dequantize(stored: jax.Array, scale: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """`stored` codes times their `scale`, in `dtype`: their product in float32, a float64 reader's in
    float64, where a code times its scale is exact."""
    wide = jnp.promote_types(dtype, jnp.float32)
    return (stored.astype(wide) * scale[..., None].astype(wide)).astype(dtype)


def bound_dtype(storage: jax.typing.DTypeLike) -> jnp.dtype:
    """The dtype a cache of `storage` keeps its values' bound in (`BOUND`): float32 for every narrower
    storage, a quantized cache's codes included, and a float64 cache's own (a float64 truth's,
    `at_least_fp32`)."""
    return at_least_fp32(storage)


def value_bound(stored: jax.Array, scale: jax.Array | None) -> jax.Array:
    """The largest magnitude of each vector of `stored` `[..., D]` as a cache reads it back, in its bound's
    dtype `[...]` (`BOUND`, `bound_dtype`): a quantized cache's largest code times its `scale`
    (`dequantize`'s product before its cast, `scale` positive), a full-precision cache's stored values'
    own."""
    largest = jnp.max(jnp.abs(stored.astype(bound_dtype(stored.dtype))), axis=-1)
    return largest if scale is None else largest * scale


def hadamard(size: int) -> jax.Array:
    """Sylvester's Hadamard matrix of order `size`, scaled to be orthonormal and symmetric: a float32
    constant formed on the host, each entry ±1 over float32's sqrt(size), as XLA's float32 quotient is."""
    if size < 1 or size & (size - 1):
        raise ValueError(f"an int8 KV cache rotates keys by a Hadamard matrix, which needs a "
                         f"power-of-two head_dim; got {size}. quantized='float8_e4m3fn' takes any width")
    return jnp.asarray(scipy.linalg.hadamard(size).astype(np.float32) / np.float32(math.sqrt(size)))


def rotated(values: jax.Array, rotation: jax.Array) -> jax.Array:
    """`values` `[..., head_dim]` times the rotation, computed in float32 (a float64 value's in float64), in
    `values`' dtype."""
    product = float32_einsum("...d,de->...e", values.astype(jnp.promote_types(values.dtype, jnp.float32)),
                             rotation, precision=exact_float32(None))
    return product.astype(values.dtype)


def scale_shape(shape: tuple[int, ...], layout: KVCache) -> tuple[int, ...]:
    """A quantized pool's scales' shape for codes of `shape` (`KVStore.open`): a scale a token and head, each
    head's tokens contiguous, `[heads, pages, page_size]` for a paged pool's `[heads, pages, page_size, D]`,
    `[rows, heads, capacity]` for a dense cache's `[rows, capacity, heads, D]`."""
    if layout.page_size is not None:
        return shape[:-1]
    rows, capacity, heads, _ = shape
    return rows, heads, capacity


def _row_index(at: jax.Array, rows: jax.Array | None) -> jax.Array:
    """The row of each of `at`'s `[R, K]` entries `[R, 1]`: `rows`' `[R]` where given, else row `r` its
    own."""
    return (jnp.arange(at.shape[0]) if rows is None else rows)[:, None]


def _at_rows(held: jax.Array, at: jax.Array, rows: jax.Array | None) -> jax.Array:
    """`held` `[rows, entries, ...]` at each of `rows`' `[R]` (every row in order where None) entries `at`
    `[R, K]`, `[R, K, ...]`: a gather of those entries alone, no row copied whole."""
    return held[_row_index(at, rows), at]


def write_cache(buffer: jax.Array, values: jax.Array, positions: jax.Array,
                layer: jax.Array | int | None = None) -> jax.Array:
    """`values` `[rows, tokens, ...]` written at per-row slots `positions`; a slot of -1 drops. With
    `layer`, `buffer` is a run's bank `[layers, rows, slots, ...]` and the values go to that layer's
    slots, written where the bank holds them (`Banked`).

    The write is mapped over rows, so the row is a batch dimension of the
    scatter. GSPMD splits such a scatter wherever the rows split, with no
    collective; written as one scatter indexed by an iota over the rows, it
    gathers the values and indices of every row onto every device first.
    """
    slots = jnp.where(positions >= 0, positions, DROPPED)
    lead = () if layer is None else (layer,)
    current = buffer if layer is None else jax.lax.dynamic_index_in_dim(buffer, layer, 0, keepdims=False)
    if values.shape[1] >= current.shape[1]:
        # A write as wide as the buffer (a prefill into a cache at the
        # prompt's width) gathers each slot's token instead: XLA lays such a
        # buffer out with its slots minor for the attention that reads it,
        # and a scatter of whole tokens into that layout ran at 28 GB/s, 8 ms
        # of a 40 ms admission step on an RTX 4080 (docs/performance.md).
        # Only the [rows, slots] map of which token lands where is scattered.
        tokens = jnp.broadcast_to(jnp.arange(values.shape[1], dtype=jnp.int32), slots.shape)
        source = jax.vmap(lambda at, index: jnp.full(current.shape[1], -1, jnp.int32).at[at].set(
            index, mode="drop"))(slots, tokens)
        picked = jnp.take_along_axis(values, jnp.maximum(source, 0).reshape(
            *source.shape, *(1,) * (values.ndim - 2)), axis=1)
        held = (source >= 0).reshape(*source.shape, *(1,) * (values.ndim - 2))
        written = jnp.where(held, picked.astype(buffer.dtype), current)
        return written if layer is None else jax.lax.dynamic_update_index_in_dim(buffer, written, layer, 0)
    # Each row's slots of the layer, the bank's rows its second axis.
    words = jax.vmap(lambda row, incoming, at: row.at[(*lead, at)].set(incoming, mode="drop"),
                     in_axes=(len(lead), 0, 0), out_axes=len(lead))(
        as_words(buffer), as_words(values.astype(buffer.dtype)), slots)
    return from_words(words, buffer.dtype)


def write_tokens(buffer: jax.Array, values: jax.Array, rows: jax.Array, positions: jax.Array,
                 layer: jax.Array | int | None = None) -> jax.Array:
    """`values` `[tokens, ...]` written to `buffer` `[rows, slots, ...]`, each
    at its own row and slot; a row past the buffer's or a slot of -1 drops.
    With `layer`, `buffer` is a run's bank `[layers, rows, slots, ...]`, written
    at that layer where the bank holds it (`Banked`).

    A serving step's mixed call (`dew.nn.inputs.Admitted`) writes its
    decoding rows' tokens and its prompts' in this one scatter, as words.
    Rows and slots index the leading axes, which the CUDA test lane checks
    under --xla_gpu_deterministic_ops (`KVStore.write_tokens` says why a
    pool's write is mapped)."""
    slots = jnp.where(positions >= 0, positions, DROPPED)
    lead = () if layer is None else (layer,)
    written = as_words(buffer).at[(*lead, rows, slots)].set(as_words(values.astype(buffer.dtype)),
                                                            mode="drop")
    return from_words(written, buffer.dtype)


def as_words(x: jax.Array) -> jax.Array:
    """`x`'s bits with its last axis packed into uint32 words, for a scatter
    to move on a GPU.

    XLA's scatter stores one element a thread, so bf16 caches moved two bytes
    a store: Qwen3-0.6B's 8-prompt admission write took 0.63 against 0.28 ms
    as words over 16 caches on an RTX 4080, the same bits (docs/performance.md).
    `x` itself where its elements are bool or a word wide already, its last
    axis does not fill whole words, or the backend is not a GPU, where a TPU
    tiles two-byte arrays on another axis.
    """
    per_word = 4 // x.dtype.itemsize
    if backend() != 'gpu' or x.dtype == jnp.bool_ or per_word < 2 or x.shape[-1] % per_word:
        return x
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // per_word, per_word)
    return jax.lax.bitcast_convert_type(pairs, jnp.uint32)


def from_words(words: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """The `dtype` elements `as_words` packed into `words`."""
    if words.dtype == jnp.dtype(dtype):
        return words
    unpacked = jax.lax.bitcast_convert_type(words, dtype)
    # The last axis named, not inferred, so a leaf with no elements (a one-tap conv's history) keeps it.
    return unpacked.reshape(*words.shape[:-1], words.shape[-1] * unpacked.shape[-1])


def _entry_at(entries: jax.Array, per: int, size: int) -> tuple[jax.Array, jax.Array]:
    """The page column and in-page offset of each entry (a run of `per` slots) of a paged slot leaf in pages
    of `size` slots: its owning slot's, the run's last (`SlotLeaf`)."""
    owning = entries * per + per - 1
    return owning // size, (owning % size) // per


class PagedEntries(struct.PyTreeNode):
    """A paged slot leaf's entries where they lie (`KVStore.paged_entries`): its pool `[pages, entries a page,
    *shape]` and each row's `table` `[rows, pages a row]`, which names its pages within its group's part of
    the pool (`grouped`), an entry the run of `per` slots its closing slot's page of `size` slots holds."""

    pool: jax.Array
    table: jax.Array
    per: int = struct.field(pytree_node=False)
    size: int = struct.field(pytree_node=False)
    groups: int = struct.field(pytree_node=False, default=1)

    @property
    def count(self) -> int:
        """The entries a row's pages hold."""
        return self.table.shape[1] * self.size // self.per

    def places(self, entries: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Each entry's column of its row's table and its offset in that page (`_entry_at`)."""
        return _entry_at(entries, self.per, self.size)

    def ungrouped(self) -> PagedEntries:
        """The same entries, each row's table naming its pages in the whole pool."""
        if self.groups == 1:
            return self
        rows, part = self.table.shape[0], self.pool.shape[0] // self.groups
        starts = jnp.arange(rows, dtype=self.table.dtype) // (rows // self.groups) * part
        return self.replace(table=self.table + starts[:, None], groups=1)

    def at(self, entries: jax.Array) -> jax.Array:
        """Each row's `entries` `[rows, K]` alone, `[rows, K, *shape]`."""
        page, offset = self.places(entries)
        held = self.ungrouped()
        return held.pool[jnp.take_along_axis(held.table, page, axis=1), offset]

    def gathered(self) -> jax.Array:
        """Every entry of each row in order, `[rows, count, *shape]`."""
        if self.size % self.per == 0:
            return _gather_pages(self.pool[None], self.ungrouped().table, 1)[:, :, 0]
        # Entries of runs a page boundary splits lie in their closing slots' pages, not in entry order.
        return self.at(jnp.broadcast_to(jnp.arange(self.count, dtype=jnp.int32),
                                        (self.table.shape[0], self.count)))


def filled_slots(cursor: jax.Array, capacity: int) -> jax.Array:
    """Which of `capacity` slots hold a token, `[rows, capacity]`, for per-row cursors `[rows]`."""
    return jnp.arange(capacity)[None, :] < cursor[:, None]


def refuse_unassigned(layout: KVCache, rows: int, capacity: int) -> None:
    """Refuse a paged pool that cannot give each of `rows` rows its whole `capacity`.

    Writing through the default page tables, as generation does, needs a private
    block of pages per row; the shapes decide it here, before any write, where
    no device check is spent on it.
    """
    if layout.page_size is None or layout.pages is None:
        return
    needed = rows * (capacity // layout.page_size)
    if layout.pages < needed:
        raise ValueError(f"{rows} rows of {capacity} slots need {needed} pages; the pool holds "
                         f"{layout.pages}. A pool smaller than every row's capacity needs a server "
                         "to assign its pages")


def default_page_table(rows: int, per_row: int, pages: int, groups: int) -> jax.Array:
    """Each row owns a private contiguous block of `per_row` pages in its group's part.

    Row `r` of a group holds pages `r * per_row` onward, as a cache opened
    outside a server reads. In a smaller pool the pages past a part's end read
    as the part's size, an index no part holds, so a write through one drops;
    `refuse_unassigned` refuses such a pool first. A server writes its own
    tables.
    """
    part = pages // groups
    table = jnp.tile(jnp.arange(rows // groups * per_row, dtype=jnp.int32).reshape(rows // groups, per_row),
                     (groups, 1))
    return jnp.where(table < part, table, part)


def grouped(array: jax.Array, axis: int, groups: int) -> jax.Array:
    """`array` with `axis` split in two, `[groups, size // groups]`, the group outer."""
    return array.reshape(*array.shape[:axis], groups, array.shape[axis] // groups, *array.shape[axis + 1:])


def paged_places(table: jax.Array, rows: jax.Array, positions: jax.Array, size: int, *, per: int = 1
                 ) -> tuple[jax.Array, jax.Array]:
    """Each token's page and its offset in the page of a paged pool of pages `size` slots long, at its row
    `rows` and slot `positions` (alike): the page its row's `table` names, `table[row, slot // size]`, in
    its group's part (`in_groups`), `DROPPED` for a slot at -1, past the row's pages, or a row past the
    table's, whose write drops; `slot % size`, or for an entry of a run of `per` slots, the run's last slot
    its `positions`, `slot % size // per`. Where every write of a token to a pool goes (`KVStore._paged`)."""
    safe = jnp.maximum(positions, 0)
    inside = (positions >= 0) & (rows < table.shape[0]) & (safe // size < table.shape[1])
    column = jnp.where(inside, safe // size, 0)
    return jnp.where(inside, table[jnp.where(inside, rows, 0), column], DROPPED), safe % size // per


def in_groups(fn: Callable[..., jax.Array], pools: tuple[jax.Array, ...], tokens: tuple[jax.Array, ...],
              groups: int, axis: int) -> jax.Array:
    """`fn(*parts, *held)` over each of `groups` parts of `pools` (alike, their pages on `axis`), each with
    the tokens its group holds (`tokens`, split evenly along their first axis, `grouped`), the first pool's
    parts it writes joined: a grouped pool's tables index their group's part (`paged_places`), which a mesh
    sharding the pages by row group holds where its rows are."""
    return jax.vmap(fn, in_axes=(axis,) * len(pools) + (0,) * len(tokens), out_axes=axis)(
        *(grouped(pool, axis, groups) for pool in pools),
        *(grouped(held, 0, groups) for held in tokens)).reshape(pools[0].shape)


class Banked(struct.PyTreeNode):
    """One layer's key and value storage leaf (`POOLED`) as it lies in its scanned run's bank: the bank
    `[layers, ...]` and the layer, which `KVStore` reads at the layer and writes in place, a step's tokens
    at their slots alone. A layer handed its slice instead copies it out of the bank, and the bank takes
    the whole slice back after the layer writes it: at Qwen3-30B-A3B's attention over 64 rows of 512 slots
    on an H100, 45 us copying a layer's keys and values out and 47 writing them back, beside the
    attention's own 33 (OM-1342-cache-base-2474a6e4c)."""

    bank: jax.Array
    layer: jax.Array | int

    def read(self) -> jax.Array:
        """The layer's leaf on the device: the slice a reader fuses where the bank is in device
        memory, the layer's copy where an offloaded cache keeps it on the host (`host_memory.fetched_at`)."""
        if on_host(self.bank):
            return fetched_at(self.bank, self.layer)
        return jax.lax.dynamic_index_in_dim(self.bank, self.layer, 0, keepdims=False)


def cache_at_layer(cache: Mapping, layer: jax.Array | int, rows: jax.Array | None = None) -> dict:
    """A scanned run's cache, each leaf `[layers, ...]`, as its layer `layer` reads it: each key and value
    storage leaf (`POOLED`) the run's bank with the layer (`Banked`), which the layer's `KVStore` reads
    and writes in place, every other leaf (a cursor, a recurrent state) the layer's slice. With `rows` (a
    call's regrouping, `regrouping`), each leaf the layer holds by row first holds the rows `rows` names
    of its own: a bank's layer slice gathered and written back where it lies, a layer's slice gathered, a
    paged store's leaves as they are (regrouped by their pages before the call, `deferred_runs`)."""
    paged = _paged_stores(cache)

    def at(path, leaf):
        pooled = leaf_name(path) in POOLED
        held = None if pooled else jax.lax.dynamic_index_in_dim(leaf, layer, 0, keepdims=False)
        if rows is not None and path[:-1] not in paged:
            if held is not None:
                return jnp.take(held, rows, axis=0)
            mine = jax.lax.dynamic_index_in_dim(leaf, layer, 0, keepdims=False)
            leaf = jax.lax.dynamic_update_index_in_dim(leaf, jnp.take(mine, rows, axis=0), layer, 0)
        return Banked(leaf, layer) if held is None else held

    return jax.tree_util.tree_map_with_path(at, cache)


@dataclasses.dataclass
class RegroupedCall:
    """A decode call's regrouping, entered around it (`with RegroupedCall(rows) as regroup`): its scanned runs
    read their banks' rows by `rows` (each row's parent, a beam's step: `dew.sampling.text.decode_ops`'
    `regrouped`), each layer gathering its own slice as it steps (`cache_at_layer`), so no run's whole bank
    is gathered or copied apart; `taken` records the runs (by their module paths) that did, once each time
    one did (`regrouped_rows`). The caller gathers every other leaf (`gather_cache_rows`' `deferred`)."""

    rows: jax.Array
    taken: list[tuple[str, ...]] = dataclasses.field(default_factory=list)
    _entered: list[contextvars.Token] = dataclasses.field(default_factory=list)

    def __enter__(self) -> RegroupedCall:
        self._entered.append(_REGROUP.set(self))
        return self

    def __exit__(self, *raised) -> None:
        _REGROUP.reset(self._entered.pop())


# Set inside the one trace whose scanned runs read it, never around a compile point or a kernel's cached
# lowering (`dew.nn.kernels.options.trace_context`): a key holding its rows would keep the trace's tracer.
_REGROUP: contextvars.ContextVar[RegroupedCall | None] = _cache.untraced(
    contextvars.ContextVar("regroup", default=None))


def regrouped_rows(path: Sequence[str]) -> jax.Array | None:
    """The rows the scanned run at module `path` gathers its bank's rows by in this call (`RegroupedCall`),
    recorded as taken; None outside one."""
    regroup = _REGROUP.get()
    if regroup is None:
        return None
    regroup.taken.append(tuple(path))
    return regroup.rows


def deferred_runs(cache) -> frozenset[tuple[str, ...]] | None:
    """The scanned runs of `cache` (each by its keys, the run's module path) whose banks a regrouped call
    gathers a layer at a time (`regrouping`): every run holding a leaf by row under a bank (`row_axis`)
    outside a paged store. None where such a leaf lies in host memory (an offloaded bank,
    `KVCache.offloaded`), which a layer's gather would bring over whole: there the cache is gathered
    before the call (`gather_cache_rows`)."""
    leaves = jax.tree_util.tree_leaves_with_path(cache)
    paged = _paged_stores(cache)
    runs = set()
    for path, leaf in leaves:
        if not row_axis(path) or path[:-1] in paged:
            continue
        if on_host(leaf):
            return None
        runs.add(_run_of(path))
    return frozenset(runs)


def _run_of(path: tuple[jax.tree_util.KeyEntry, ...]) -> tuple[str, ...]:
    """The keys of `path` through its scanned run's (the bank's key, `row_axis`), its module path."""
    from dew.nn.backbones.layer_names import group_layers

    keys = []
    for key in path:
        keys.append(str(key.key) if isinstance(key, jax.tree_util.DictKey) else str(key))
        if (isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str)
                and len(group_layers(key.key) or ()) > 1):
            return tuple(keys)
    raise ValueError(f"{jax.tree_util.keystr(path)} lies under no scanned run's bank")


def _paged_stores(cache) -> frozenset[tuple]:
    """The paths of `cache`'s paged stores (a `TABLE`'s parent), whose leaves a regrouping reads by their
    pages rather than by row (`_regrouped_pages`)."""
    return frozenset(path[:-1] for path, _ in jax.tree_util.tree_leaves_with_path(cache)
                     if leaf_name(path) == TABLE)


def cache_from_layer(cache: Mapping, written: Mapping, layer: jax.Array | int) -> dict:
    """The run's cache after its layer `layer`, handed it as `cache_at_layer` hands it, left `written`: each
    bank as the layer wrote it in place, and every other leaf's slice written back at the layer."""
    return jax.tree.map(lambda leaf, value: value.bank if isinstance(value, Banked)
                        else jax.lax.dynamic_update_index_in_dim(leaf, value, layer, 0), cache, written)


def on_device(fn: Callable[..., jax.Array], leaf: jax.Array, *others: jax.Array, banked: bool = False
              ) -> jax.Array:
    """`fn` of one layer's `leaf` and `others` (alike in shape and place), its result where `leaf` lies:
    under a run's bank (`banked`, its layers first) of each layer's slices, mapped over the layers on the
    device and, for an offloaded bank (`KVCache.offloaded`), a layer at a time, so no more than a layer's
    keys and values reach the device at once; an offloaded layer's leaf brought over whole."""
    leaves = (leaf, *others)
    if not banked:
        return placed_like(leaf, fn(*fetched(leaves))) if on_host(leaf) else fn(*leaves)
    if not on_host(leaf):
        return jax.vmap(fn)(*leaves)

    def layer(index: jax.Array) -> jax.Array:
        return placed_like(leaf, fn(*fetched_at(leaves, index)))

    # Stacked as the layers come back, whatever shape `fn` gives a layer (a regrouping of its rows).
    return jax.lax.map(layer, jnp.arange(leaf.shape[0]))


def pages_read(leaf: jax.Array, places: jax.Array, axis: int) -> jax.Array:
    """The pool leaf's pages at `places` along `axis`, `[len(places), ...]`, its every other axis after
    them, on the device: an offloaded pool's (`KVCache.offloaded`) a page at a time, so no more than the
    pages asked for come over; a place past the pool reads its last page, which a write of it drops."""
    if not on_host(leaf):
        return jnp.moveaxis(jnp.take(leaf, places, axis=axis), axis, 0)
    return jax.lax.map(lambda place: fetched_at(leaf, place, axis), jnp.minimum(places, leaf.shape[axis] - 1))


def pages_written(leaf: jax.Array, places: jax.Array, values: jax.Array, axis: int) -> jax.Array:
    """The pool leaf with its pages at `places` along `axis` set to `values`, `[len(places), ...]` as
    `pages_read` reads them; a place past the pool dropped. An offloaded pool's (`KVCache.offloaded`) are
    written a page at a time where it lies, each page copied to the host and written where its place is in
    the pool (`host_memory.stored_at`'s `kept`, the form XLA:GPU's host offloading compiles), a dropped
    place's copy written nowhere."""
    if not on_host(leaf):
        flat = jnp.moveaxis(values, 0, axis)
        return leaf.at[(*(slice(None),) * axis, places)].set(flat.astype(leaf.dtype), mode="drop")
    last = leaf.shape[axis] - 1

    def page(index: jax.Array, pool: jax.Array) -> jax.Array:
        place = places[index]
        return stored_at(pool, values[index], place, axis, kept=place <= last)

    return jax.lax.fori_loop(0, places.shape[0], page, leaf)


def offloaded(cache: Mapping[str, object], layout: KVCache) -> Mapping[str, object]:
    """`cache` with its keys and values (`POOLED`) in host memory where `layout` offloads them
    (`KVCache.offloaded`), every other leaf where it lies: the one place a cache a program allocates
    moves to the host, which its layers bring to the device as they run (`dew.nn.host_memory`)."""
    if not layout.offloaded:
        return cache
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: jax.device_put(leaf, jax.memory.Space.Host) if leaf_name(path) in POOLED else leaf,
        cache)


def cache_leaf(module: nn.Module, name: str) -> jax.Array:
    """`module`'s cache leaf `name`, its own, or read at its layer where its run's bank holds it
    (`Banked.read`), on the device (`host_memory.fetched`)."""
    held = module.get_variable("cache", name)
    if isinstance(held, Banked):
        return held.read()
    return fetched(held) if on_host(held) else held


@dataclasses.dataclass(frozen=True)
class SlotLeaf:
    """A leaf a module keeps beside a store's keys (`KVSpec.slot_leaves`, a name of `SLOT_LEAVES`), an entry
    for each slot or for each run of `per` slots (entry `slot // per`): each entry `shape` in `dtype`, `fill`
    before any write, stored as the keys are, a dense cache's `[rows, capacity // per, *shape]` (the runs its
    capacity holds whole) and a paged pool's `[1, pages, ceil(page_size / per), *shape]` on the rows' own
    tables, each entry in the page of its run's last slot, which closes it (`_entry_at`), whatever
    pages a run spans: a page's entries are of runs its own tokens close, so a prefix's shared pages hold
    those of its runs alone, and a paged store's entries take its live pages alone. Read and written by
    entry (`KVStore.put_entries`, `KVStore.entries`)."""

    shape: tuple[int, ...]
    dtype: jax.typing.DTypeLike
    fill: int | float = 0
    per: int = 1

    def __post_init__(self) -> None:
        _typed(self)


@dataclasses.dataclass(frozen=True)
class KVSpec:
    """One attention module's key and value storage as the module states it (`KVStore`): `rows` rows of
    `capacity` slots of `kv_heads` heads, keys `head_dim` wide and values `value_dim` wide (None for the
    keys' width) in `dtype`, the dtype the module's keys and values carry, stored in `layout`. Values are
    the keys themselves where `keys_as_values` and the layout stores keys as given (no rotation), which
    keeps no storage of their own. `places` keeps each token's place beside its key (`Append.places`),
    `groups` each token's group of the fields it names (`GROUPS`, `Append.groups`), -1 where none has been
    written, and `slot_leaves` the module's own leaves of its slots, by name (`SlotLeaf`)."""

    layout: KVCache
    rows: int
    capacity: int | None
    kv_heads: int
    head_dim: int
    dtype: jnp.dtype
    value_dim: int | None = None
    keys_as_values: bool = False
    places: bool = False
    groups: tuple[str, ...] = ()
    slot_leaves: tuple[tuple[str, SlotLeaf], ...] = ()

    @property
    def once(self) -> bool:
        """Whether the values are the keys, kept once (`keys_as_values` with keys stored as given)."""
        return self.keys_as_values and self.layout.key_rotation(self.head_dim) is None

    @property
    def bounded(self) -> bool:
        """Whether a decode of the storage chooses its walk by its values' bound (`BOUND`): a paged or
        quantized cache's (`KVStore.decode`), where the template has a scaled walk to choose (the accurate
        forms' and fp32's, `attention_decode.launched`). Any other step reads none, and writes none."""
        from dew.nn.kernels.templates import attention_decode

        if self.layout.page_size is None and self.layout.quantized is None:
            return False
        dtype, coded = jnp.dtype(self.dtype), self.layout.quantized is not None
        value = dtype if coded else jnp.dtype(self.layout.storage(dtype))
        return attention_decode.launched(dtype, value, coded=coded) != ("plain",)

    def leaves(self) -> dict[str, Opened]:
        """The storage's leaves (`Opened`). A paged layout raises `ValueError` when `capacity` is not a
        multiple of `page_size`, or when `rows` does not split into the pool's groups; no capacity
        raises too, a decode cache being fixed in size."""
        layout = self.layout
        if self.capacity is None:
            raise ValueError("decoding needs max_seq_len for its fixed-capacity cache")
        layout.key_rotation(self.head_dim)
        storage = layout.storage(self.dtype)
        leaves = {}
        if layout.page_size is None:
            shape = (self.rows, self.capacity, self.kv_heads, self.head_dim)
        else:
            if self.capacity % layout.page_size:
                raise ValueError(f"a paged cache of {self.capacity} slots needs a multiple of "
                                 f"page_size {layout.page_size}")
            per_row = self.capacity // layout.page_size
            if self.rows % layout.groups:
                raise ValueError(f"{self.rows} rows do not split into the pool's {layout.groups} groups")
            pages = self.rows * per_row if layout.pages is None else layout.pages
            shape = (self.kv_heads, pages, layout.page_size, self.head_dim)
            leaves[TABLE] = Opened((self.rows, per_row), jnp.int32, functools.partial(
                default_page_table, self.rows, per_row, pages, layout.groups))
        values = (*shape[:-1], self.head_dim if self.value_dim is None else self.value_dim)
        payloads = (("cached_key", "key_scale"),) if self.once else (
            ("cached_key", "key_scale"), ("cached_value", "value_scale"))
        # A quantized pool's scales head-major, as a paged pool keeps its codes: each key head's run of a
        # row's slots contiguous, which a kernel reads as a stream beside the codes (`scale_shape`).
        for (name, scale), stored in zip(payloads, (shape, values), strict=False):
            leaves[name] = Opened(stored, storage)
            if layout.quantized is not None:
                leaves[scale] = Opened(scale_shape(shape, layout), jnp.float32, 1.0)
        if self.bounded:
            leaves[BOUND] = Opened(scale_shape(shape, layout), bound_dtype(storage))
        # A scale's storage with one head: every key head of a token sits at its place and in its group.
        held = (*shape[:2], 1) if layout.page_size is None else (1, *shape[1:3])
        if self.places:
            leaves[PLACES] = Opened(held, jnp.int32)
        if layout.documents:
            leaves[DOCUMENTS] = Opened(held, jnp.int32)
        for name in self.groups:
            leaves[GROUPS[name]] = Opened(held, jnp.int32, -1)
        for name, leaf in self.slot_leaves:
            if name not in SLOT_LEAVES:
                raise ValueError(f"the slot leaf {name!r} is none `SLOT_LEAVES` names, which a paged pool "
                                 "moves with its pages")
            # A dense row's entries the runs its capacity holds whole (a run past its last whole one an
            # unfinished tail, which takes none); a page's those whose last slots it holds (`_entry_at`).
            entries = ((self.rows, self.capacity // leaf.per) if layout.page_size is None
                       else (1, shape[1], -(-layout.page_size // leaf.per)))
            leaves[name] = Opened((*entries, *leaf.shape), leaf.dtype, leaf.fill, leaf.per)
        return leaves


@dataclasses.dataclass(frozen=True)
class KVStore:
    """Reads and writes one attention module's key and value storage, opened for `rows` rows.

    `write` puts keys `[rows, tokens, kv_heads, head_dim]` and values as wide
    as `value_dim` at
    compact slot positions `[rows, tokens]` and drops the ones at -1. `read`
    returns every slot of every row, `[rows, capacity, kv_heads, head_dim]`,
    dequantized and with the keys in the stored rotation. A slot that no token
    has reached holds whatever its page last held, and the caller's validity
    mask excludes it. A store whose values are its keys (`keys_as_values`, a
    head that serves as both) keeps them once where its keys are stored as
    given, with no rotation, and reads them back as its values; a rotated
    layout's keys are not its values' layout, so it keeps both. Keys and
    values written carry the dtype the module's spec states (`KVSpec.dtype`),
    which a write of another refuses by name.
    """

    module: nn.Module
    layout: KVCache
    rows: int
    kv_heads: int
    head_dim: int
    dtype: jnp.dtype
    keys_as_values: bool = False
    bounded: bool = False
    """Whether it keeps its values' bound (`KVSpec.bounded`)."""
    opening: bool = False
    """Whether the call opened the storage, which then takes no write (`Opening`)."""
    slot_leaves: tuple[tuple[str, SlotLeaf], ...] = ()
    """The module's own leaves of its slots (`KVSpec.slot_leaves`)."""

    @classmethod
    def open(cls, module: nn.Module, spec: KVSpec) -> KVStore:
        """Declare the module's storage leaves as `spec` states them (`cache_variables`), opening them
        where the cache holds none, and return the store."""
        held = cache_variables(module, spec.leaves())
        opening = any(isinstance(leaf, Opening) for leaf in held.values())
        return cls(module, spec.layout, spec.rows, spec.kv_heads, spec.head_dim, jnp.dtype(spec.dtype),
                   spec.once, spec.bounded, opening, spec.slot_leaves)

    @property
    def payloads(self) -> tuple[tuple[str, str], ...]:
        """The leaves the store keeps, each beside its scale's: the keys', and the values' unless the keys
        serve as them, stored as given (`keys_as_values`)."""
        keys, values = ("cached_key", "key_scale"), ("cached_value", "value_scale")
        return (keys,) if self.keys_as_values else (keys, values)

    @property
    def rotation(self) -> jax.Array | None:
        return self.layout.key_rotation(self.head_dim)

    def _get(self, name: str) -> jax.Array:
        """The layer's leaf `name`, read where its run's bank holds it, if one does (`Banked`)."""
        return cache_leaf(self.module, name)

    def _table(self) -> jax.Array:
        """A paged store's rows' tables `[rows, pages]` as its reads take them: each row's first pages that
        hold the slots the call reaches (`reaching`), every page a row holds where it reaches them all. A
        write indexes the whole table (`_paged`), so a token past the reach is never silently dropped."""
        table, reach = self._get(TABLE), _REACH.get()
        assert self.layout.page_size is not None, "only a paged store keeps a table"
        return table if reach is None else table[:, :-(-reach // self.layout.page_size)]

    def _put(self, name: str, value: jax.Array | Banked) -> None:
        if not self.opening:
            self.module.put_variable("cache", name, value)

    def _unheld(self, positions: jax.Array, rows: jax.Array | None = None) -> jax.Array:
        """`positions` with each token of a row the scope holds (`holding`) at -1, which every write drops:
        `rows` each row of `positions`' (`[R]`, a mixed call's group's) or each token's (`[tokens]`, its
        mixed write's), else `positions`' leading axis the store's rows in order. A hold over other rows
        than the store's is refused."""
        held = _HELD.get()
        if held is None:
            return positions
        if held.shape != (self.rows,):
            raise ValueError(f"a write held for the rows of a cache of {self.rows} rows holds them all, "
                             f"got a hold of shape {held.shape}")
        owners = held if rows is None else held[jnp.clip(rows, 0, self.rows - 1)] & (rows < self.rows)
        return jnp.where(owners.reshape(*owners.shape, *(1,) * (positions.ndim - owners.ndim)), -1, positions)

    def _write(self, name: str, write) -> None:
        """The leaf `name` rewritten by `write(buffer, layer)`: the layer's own buffer with `layer` None,
        or its run's bank and the layer (`Banked`), which `write` writes at the layer in place, so a
        step's tokens move and nothing else of the bank does."""
        held = self.module.get_variable("cache", name)
        if isinstance(held, Banked) and on_host(held.bank):
            # An offloaded bank: the layer's copy written on the device, then back into the host bank.
            self._put(name, held.replace(bank=stored_at(held.bank, write(held.read(), None), held.layer)))
        elif isinstance(held, Banked):
            self._put(name, held.replace(bank=write(held.bank, held.layer)))
        else:
            self._put(name, placed_like(held, write(fetched(held) if on_host(held) else held, None)))

    def write(self, key: jax.Array, value: jax.Array, positions: jax.Array) -> None:
        """Store `key` and `value` at `positions`, `value` once where it is the keys (`payloads`), a held
        row's none (`holding`)."""
        positions = self._unheld(positions)
        encoded = self._encoded(key, value)
        for (name, scale_name), stored, scale in encoded:
            self._write(name, functools.partial(self._written, values=stored, positions=positions))
            if scale is not None:
                self._write(scale_name, functools.partial(self._scales_written, values=scale,
                                                          positions=positions))
        if self.bounded:
            # The last payload serves as the values (`payloads`): its bound beside it.
            self._write(BOUND, functools.partial(self._scales_written, values=value_bound(*encoded[-1][1:]),
                                                 positions=positions))

    def _encoded(self, key: jax.Array, value: jax.Array
                 ) -> list[tuple[tuple[str, str], jax.Array, jax.Array | None]]:
        """Each payload of `key` and `value` (`payloads`: `value` none where it is the keys) as the cache
        stores it, whichever write places it: its leaf's and its scales' names, the keys in the cache's
        rotation, its values in the storage dtype or a quantized cache's codes, and their scales (None
        unquantized)."""
        for name, incoming in zip(("cached_key", "cached_value"), (key, value), strict=True):
            written_as(name, self.dtype, incoming.dtype)
        if self.rotation is not None:
            key = rotated(key, self.rotation)
        encoded = []
        for names, incoming in zip(self.payloads, (key, value), strict=False):
            if self.layout.quantized is None:
                encoded.append((names, incoming.astype(self.layout.storage(self.dtype)), None))
            else:
                encoded.append((names, *quantize(incoming, self.layout.quantized)))
        return encoded

    def _scales_written(self, buffer: jax.Array, layer: jax.Array | int | None, *, values: jax.Array,
                        positions: jax.Array) -> jax.Array:
        """Scales `values` `[rows, tokens, heads]` stored at `positions` in their leaf's layout
        (`scale_shape`); -1 drops: a dense cache's `[rows, heads, capacity]` takes each row's tokens at
        their slots along its last axis, at `layer` of a run's bank (`_written`)."""
        if self.layout.page_size is not None:
            return self._written(buffer, layer, values=values, positions=positions)
        slots = jnp.where(positions >= 0, positions, DROPPED)

        def put(held):
            return jax.vmap(lambda row, incoming, at: row.at[:, at].set(incoming.T, mode="drop"))(
                held, values.astype(held.dtype), slots)

        return put(buffer) if layer is None else buffer.at[layer].set(put(buffer[layer]))

    def _written(self, buffer: jax.Array, layer: jax.Array | int | None, *, values: jax.Array,
                 positions: jax.Array) -> jax.Array:
        """`values` `[rows, tokens, heads, ...]` stored at `positions`; -1 drops. With `layer`, `buffer`
        is the run's bank, written at the layer (`_write`)."""
        if self.layout.page_size is None:
            return write_cache(buffer, values, positions, layer)
        rows = jnp.broadcast_to(jnp.arange(positions.shape[0])[:, None], positions.shape)
        return self._paged(buffer, values, rows, positions, self.layout.page_size, self.layout.groups, layer)

    def _paged(self, pool: jax.Array, values: jax.Array, rows: jax.Array, positions: jax.Array,
               size: int, groups: int, layer: jax.Array | int | None = None, *, per: int = 1) -> jax.Array:
        """The paged `pool` `[heads, pages, page_size, ...]` with each token's `values` `[..., heads,
        ...]` at its row's slot: `rows` and `positions` index the tokens alike, `[rows, tokens]` for a
        rectangular append or `[tokens]` for a mixed one. A slot at -1, past the row's pages
        (`overflowed`), or a row past the table's, drops. The tokens split into `groups` along their
        first axis, each group scattered into its part of the pool; `size` is the layout's page size.
        With `layer`, `pool` is the run's bank `[layers, heads, pages, ...]`, written at the layer in
        place. A slot leaf's entry of `per` slots goes where its run's last slot `positions` names, at its
        run's offset in that page (`_entry_at`, `paged_places`)."""
        page, offset = paged_places(self._get(TABLE), rows, positions, size, per=per)
        heads = positions.ndim

        def stored(pool: jax.Array, page: jax.Array, offset: jax.Array, incoming: jax.Array) -> jax.Array:
            if layer is None:
                # The tokens' heads lead, for the pool's head-major index.
                return pool.at[:, page, offset].set(jnp.moveaxis(incoming, heads, 0), mode="drop")
            # The layer's index, apart from the pages' and offsets' across the heads, places the tokens'
            # axes first, as NumPy places indices a slice parts: the values as they come.
            return pool.at[layer, :, page, offset].set(incoming, mode="drop")

        return in_groups(stored, (pool,), (page, offset, values.astype(pool.dtype)), groups,
                         1 if layer is None else 2)

    def plain(self, keys: jax.Array) -> jax.Array:
        """Return keys read back in the store's rotation `[..., head_dim]` in their own basis: for keys a
        projection expands before any query meets them (a latent attention's latents), or that serve as
        values too (DeepSeek V4's shared head), where no query is rotated into their basis."""
        return keys if self.rotation is None else rotated(keys, self.rotation.T)

    def read(self) -> tuple[jax.Array, jax.Array]:
        keys = self._read(*self.payloads[0])
        return keys, keys if self.keys_as_values else self._read(*self.payloads[-1])

    def write_slots(self, name: str, values: jax.Array, positions: jax.Array) -> None:
        """Keep the tokens' `values` `[rows, tokens]` of the one-head leaf `name` (`PLACES`, `DOCUMENTS`,
        a `GROUPS` field's) at their slots `positions`, where their keys go, a held row's none (`holding`)."""
        self._write(name, functools.partial(self._written, values=values[..., None].astype(jnp.int32),
                                            positions=self._unheld(positions)))

    def read_places(self) -> jax.Array:
        """Every slot's kept place, `[rows, capacity]`."""
        return self.read_slots(PLACES)

    def read_groups(self, name: str) -> jax.Array:
        """Every slot's kept group of field `name`, `[rows, capacity]`."""
        return self.read_slots(GROUPS[name])

    def read_slots(self, name: str) -> jax.Array:
        """Every slot's entry of the one-head leaf `name`, `[rows, capacity]`."""
        held = self._get(name)
        return (held if self.layout.page_size is None else self._gathered(held))[..., 0]

    def read_slots_at(self, name: str, at: jax.Array, rows: jax.Array | None = None) -> jax.Array:
        """The one-head leaf `name`'s entries at each row's slots `at` `[rows, K]` alone (`read_slots`'s), of
        `rows` `[rows]` where given (a mixed call's, `write_tokens`), else of every row in order, read
        through its pages where it is paged."""
        held = self._get(name)
        if self.layout.page_size is None:
            return _at_rows(held, at, rows)[..., 0]
        size = self.layout.page_size
        return held[0, jnp.take_along_axis(self._tables(rows), at // size, axis=1), at % size]

    def put_entries(self, name: str, values: jax.Array, entries: jax.Array, rows: jax.Array | None = None
                    ) -> None:
        """Keep `values` `[rows, tokens, *shape]` of the slot leaf `name` (`SlotLeaf`) at each row's
        `entries` `[rows, tokens]` (a slot's, or its run's: `slot // per`), of `rows` `[rows]` where given (a
        mixed call's, one group of pages), else of every row in order; -1 drops, as does a held row's
        (`holding`). A dense leaf's by the rows' own scatter (`write_cache`), a paged one's in its row's
        pages."""
        entries = self._unheld(entries, rows)
        if self.layout.page_size is None:
            if rows is None:
                self._write(name, lambda buffer, layer: write_cache(buffer, values, entries, layer))
                return
            index = (rows[:, None], jnp.where(entries >= 0, entries, DROPPED))

            def put(buffer, layer):
                at = index if layer is None else (layer, *index)
                return buffer.at[at].set(values.astype(buffer.dtype), mode="drop")

            self._write(name, put)
            return
        ids = jnp.arange(entries.shape[0]) if rows is None else rows
        ids = jnp.broadcast_to(ids[:, None], entries.shape)
        per, size = dict(self.slot_leaves)[name].per, self.layout.page_size
        assert size is not None
        groups = self.layout.groups if rows is None else 1
        owning = jnp.where(entries >= 0, entries * per + per - 1, -1)
        self._write(name, lambda pool, layer: self._paged(pool, values[:, :, None], ids, owning, size, groups,
                                                         layer, per=per))

    def entries(self, name: str, at: jax.Array | None = None, rows: jax.Array | None = None
                ) -> jax.Array:
        """The slot leaf `name`'s entries (`SlotLeaf`), of `rows` `[rows]` where given (a mixed call's), else
        of every row in order: each row's whole, `[rows, capacity // per, *shape]`, or its entries at `at`
        `[rows, K]` alone, `[rows, K, *shape]`, read through its pages where it is paged (no read of its
        other entries)."""
        held = self._get(name)
        per, reach = dict(self.slot_leaves)[name].per, _REACH.get()
        if self.layout.page_size is None:
            if at is None:
                # The runs within the call's reach alone (`reaching`): no entry past it is read.
                held = held if reach is None else held[:, :reach // per]
                return held if rows is None else held[rows]
            return _at_rows(held, at, rows)
        paged = self.paged_entries(name, rows)
        return paged.gathered() if at is None else paged.at(at)

    def paged_entries(self, name: str, rows: jax.Array | None = None) -> PagedEntries:
        """A paged store's slot leaf `name` where it lies (`PagedEntries`), of `rows` `[rows]` where given,
        else of every row in order: its pool and the rows' tables of the pages the call reaches (`_table`),
        for a reader that takes each entry through them (an indexer's scores,
        `dew.nn.sparse_selection.summed_agreements`), none gathered."""
        size = self.layout.page_size
        assert size is not None, "only a paged store keeps a table"
        table, groups = ((self._table(), self.layout.groups) if rows is None else (self._tables(rows), 1))
        return PagedEntries(self._get(name)[0], table, dict(self.slot_leaves)[name].per, size, groups)

    def gather(self, slots: jax.Array, rows: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        """The keys and values at each row's `slots` `[rows, K]`, of `rows` `[rows]` where given, else of
        every row in order, `[rows, K, kv_heads, head_dim]` (and the values' width), as `read` returns them
        (dequantized, the keys in the store's rotation), read where they lie: a dense cache's at their
        slots, a paged pool's through its rows' tables, no other slot read (a sparse decode's keys,
        `dew.nn.qsa.decode_slots`)."""
        read = [self._gathered_slots(name, scale, slots, rows) for name, scale in self.payloads]
        return read[0], read[-1]

    def _tables(self, rows: jax.Array | None) -> jax.Array:
        """The rows' tables `[rows, pages a row]` indexing the whole pool (`_absolute`), of `rows` where
        given."""
        table = self._absolute(self._table())
        return table if rows is None else table[rows]

    def _gathered_slots(self, name: str, scale_name: str, slots: jax.Array, rows: jax.Array | None
                        ) -> jax.Array:
        """Payload `name` at each row's `slots`, `[rows, K, heads, dim]` in the cache's dtype (`gather`)."""
        stored = self._get(name)
        scale = None if self.layout.quantized is None else self._get(scale_name)
        if self.layout.page_size is None:
            stored = _at_rows(stored, slots, rows)
            # Head-major, `[rows, heads, capacity]` (`scale_shape`): each row's heads at the slots, the
            # indexed axes leading (`[rows, K, heads]`).
            scale = None if scale is None else scale[_row_index(slots, rows), :, slots]
        else:
            size = self.layout.page_size
            page = jnp.take_along_axis(self._tables(rows), slots // size, axis=1)
            # The pool's heads lead (`[heads, pages, page_size, dim]`): each row's slots' heads.
            stored = jnp.moveaxis(stored[:, page, slots % size], 0, 2)
            scale = None if scale is None else jnp.moveaxis(scale[:, page, slots % size], 0, 2)
        return stored.astype(self.dtype) if scale is None else dequantize(stored, scale, self.dtype)

    def write_tokens(self, key: jax.Array, value: jax.Array, rows: jax.Array, positions: jax.Array,
                     groups: Mapping[str, jax.Array] | None = None) -> None:
        """Write keys and values `[tokens, kv_heads, head_dim]`, each at its own row and slot, and the
        tokens' `groups` `[tokens]` of each field named (`GROUPS`) beside them.

        This is the write of a serving step's mixed call
        (`dew.nn.inputs.Admitted`). A token whose row is past the cache's rows,
        or whose slot is -1, is dropped. Keys take the cache's rotation and a
        quantized cache's codes and scales, as `write` stores them; a paged
        pool must have one group, as the mixed call requires. A held row's tokens write none (`holding`).
        """
        positions = self._unheld(positions, rows)
        encoded = self._encoded(key, value)
        leaves = [(name, stored) for (name, _), stored, _ in encoded]
        scales = [(scale_name, scale) for (_, scale_name), _, scale in encoded if scale is not None]
        if self.bounded:
            # The last payload serves as the values (`payloads`): its bound laid out as a scale is.
            scales.append((BOUND, value_bound(*encoded[-1][1:])))
        leaves += [(GROUPS[field], held[:, None].astype(jnp.int32)) for field, held in (groups or {}).items()]
        if self.layout.documents:
            # Each token continues its row's last document (`Append.documents`): the document of the slot
            # before its row's first in the call, a row's documents ascending over the slots it fills in
            # order, the row's first 1 (none before slot 0): one read a token, no pass over a row.
            owner, none = jnp.clip(rows, 0, self.rows - 1), jnp.iinfo(jnp.int32).max
            first = jax.ops.segment_min(jnp.where(positions >= 0, positions, none), owner,
                                        num_segments=self.rows)[owner]
            first = jnp.where(first == none, 0, first)
            before = self.read_slots_at(DOCUMENTS, jnp.maximum(first - 1, 0)[:, None], owner)[:, 0]
            leaves.append((DOCUMENTS, jnp.maximum(jnp.where(first > 0, before, 0), 1)[:, None]))
        size = self.layout.page_size
        # A paged pool's scales `[heads, pages, page]` written as its groups are, a dense cache's head-major
        # `[rows, heads, capacity]` at each token's row and slot (`scale_shape`).
        leaves += scales if size is not None else []
        for name, incoming in leaves:
            self._write(name, lambda pool, layer, incoming=incoming: (
                write_tokens(pool, incoming, rows, positions, layer) if size is None
                else self._paged(pool, incoming, rows, positions, size, 1, layer)))
        slots = jnp.where(positions >= 0, positions, DROPPED)
        for name, scale in scales if size is None else []:
            self._write(name, lambda buffer, layer, scale=scale: (
                buffer.at[(*(() if layer is None else (layer,)), rows, slice(None), slots)].set(
                    scale.astype(buffer.dtype), mode="drop")))

    def read_rows(self, rows: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return what `read` returns for only `rows`, `[len(rows), capacity, kv_heads, head_dim]`: a
        quantized cache's dequantized, its keys in the cache's rotation as `read`'s."""
        keys = self._read(*self.payloads[0], rows=rows)
        return keys, keys if self.keys_as_values else self._read(*self.payloads[-1], rows=rows)

    def _read(self, name: str, scale_name: str, rows: jax.Array | None = None) -> jax.Array:
        """Payload leaf `name` read back `[rows, capacity, heads, dim]` in the cache's dtype, a quantized
        cache's codes dequantized by its scales `scale_name`: every row, or `rows` alone (a mixed call's,
        whose pool holds one group of pages, `write_tokens`), a paged pool's through their tables."""
        stored = self._get(name)
        scale = None if self.layout.quantized is None else self._get(scale_name)
        if self.layout.page_size is not None:
            table = self._table()
            table, groups = (table, self.layout.groups) if rows is None else (table[rows], 1)
            stored = _gather_pages(stored, table, groups)
            scale = None if scale is None else _gather_pages(scale, table, groups)
        else:
            stored = stored if rows is None else stored[rows]
            # Head-major, `[rows, heads, capacity]` (`scale_shape`): the codes' `[rows, capacity, heads]`.
            scale = None if scale is None else jnp.swapaxes(scale if rows is None else scale[rows], 1, 2)
        return stored.astype(self.dtype) if scale is None else dequantize(stored, scale, self.dtype)

    def attends_rows(self, query: jax.Array, softcap: float | None) -> bool:
        """Whether the fast mixed work list reads this cache for `query`: its rows' keys of the query's dtype,
        or codes the template converts in its walk (`_converts`, ledger 3624), a paged pool's pages each
        whole tiles or tiles of whole pages (`TEMPLATE_PAGED_SUPPORTS`), on a GPU its Mosaic mainloop is
        qualified on."""
        from dew.nn.kernels.templates import attention as template, attention_mosaic_program

        if not template.on_gpu() or query.dtype not in (jnp.bfloat16, jnp.float16):
            return False
        if not decode_attention.fast_form():
            return False
        pool = self._get(self.payloads[0][0])
        if (pool.dtype != query.dtype if self.layout.quantized is None
                else not _converts(self.layout.quantized)):
            return False
        if self.layout.page_size is None:
            family = attention_mosaic_program.bundle(generation.gpu_target().generation, query.dtype)
            return family is not None
        case = PagedCase(heads=query.shape[2], kv_heads=pool.shape[0], head_dim=query.shape[3],
                         value_dim=self._value_width(), dtype=query.dtype,
                         pool=pool.dtype, page_size=self.layout.page_size, quantized=self.layout.quantized,
                         groups=self.layout.groups, head_shards=1, softcap=softcap, arithmetic=False,
                         named='auto', rows=query.shape[0], queries=query.shape[1], keys=self._slots())
        return PAGED.kernel('template').refused(case) is None

    def attend_rows(self, query: jax.Array, spans, sources: jax.Array, softcap: float | None,
                    sinks: jax.Array | None = None) -> jax.Array:
        """`query` `[B, T, H, D]` through the attention template's decode over this cache's rows
        (`attends_rows`):
        batch row `b` over row `sources[b]`'s keys under `spans` (`attention.KeySpans`), read where they
        lie: a dense cache's rows by `sources`, a paged pool's by those rows' tables, each query head from
        its sink's value-free logit where the layer has `sinks` `[H]`. One call over a serving step's work
        list (ledger 3623)."""
        from dew.nn.kernels.templates import attention as template, attention_decode

        initial = None if sinks is None else template.sinks(sinks, query.shape[0], query.shape[1],
                                                             self._value_width())
        hooks = template.Hooks(score=Hook(None if softcap is None else template.Capped(softcap)),
                               initial=initial)
        interpret = generation.placed_platform() != "gpu"
        pools = [self._get(name) for name, _ in self.payloads]
        # A quantized cache's codes read as they lie, dequantized in the walk by their scales (`scale_shape`):
        # the keys' and the values' (a cache keeping its keys as its values reads the keys' twice).
        held = None
        if self.layout.quantized is not None:
            held = (self._get(self.payloads[0][1]), self._get(self.payloads[-1][1]))
        if self.layout.page_size is None:
            keys, values = (pools[0], pools[-1]) if held is not None else self.read()
            return attention_decode.attend(query, keys, values, spans, hooks, interpret=interpret,
                                           sources=sources, scales=held)
        table = self._absolute(self._table())[sources]
        # `[KV, P, page]` at each call row's pages: `[B, KV, keys]` (`template_quantized`'s).
        scales = None if held is None else (_rows_ordered(held[0], table), _rows_ordered(held[1], table))
        return attention_decode.attend(query, pools[0], pools[-1], spans, hooks, interpret=interpret,
                                       table=table, scales=scales)

    def _absolute(self, table: jax.Array) -> jax.Array:
        """A grouped pool's table `[rows, pages a row]` indexing the whole pool: each group's rows' pages
        past the start of the group's part (`grouped`), as a kernel over one pool reads them; an ungrouped
        pool's as it is."""
        groups = self.layout.groups
        if groups == 1:
            return table
        part = self._get(self.payloads[0][0]).shape[1] // groups
        starts = jnp.arange(table.shape[0], dtype=table.dtype) // (table.shape[0] // groups) * part
        return table + starts[:, None]

    def _gathered(self, pool: jax.Array) -> jax.Array:
        """Every row's slots of `pool` `[heads, pages, page_size, ...]`, as `[rows, capacity, heads, ...]`."""
        return _gather_pages(pool, self._table(), self.layout.groups)

    def case(self, query: jax.Array, *, softcap: float | None, arithmetic: bool, named: str,
             windowed: bool = False, sinks: bool = False) -> PagedCase:
        """The `PagedCase` of a decode step's query `[rows, heads, head_dim]` over this pool, its values as
        wide as the pool stores them (`_value_width`), under the layer's `softcap`, its reference-only
        `arithmetic` (`dew.nn.attention.reference_only`) and its `AttentionImpl`, `named`; a `windowed`
        step reads each row from its window's first key; a layer with `sinks` has attention sinks."""
        return PagedCase(heads=query.shape[-2], kv_heads=self.kv_heads, head_dim=self.head_dim,
                         value_dim=self._value_width(), dtype=jnp.dtype(query.dtype),
                         pool=jnp.dtype(self.dtype),
                         page_size=self.layout.page_size, quantized=self.layout.quantized,
                         groups=self.layout.groups, head_shards=_head_shards(query), softcap=softcap,
                         arithmetic=arithmetic, named=named, rows=query.shape[0], queries=1,
                         keys=self._slots(), windowed=windowed, sinks=sinks)

    def paged_kernel(
        self, query: jax.Array, *, softcap: float | None, arithmetic: bool, named: str,
        windowed: bool = False, sinks: bool = False,
    ) -> PagedKernel | None:
        """The paged kernel the selector gives a decode step's query over this pool (`PAGED`, over its one
        `case`), reported as the step's route, which `decode` runs; None where no paged kernel takes it and
        the layer reads the gathered rows itself."""
        return self.paged_of(published(self.paged_route(query, softcap=softcap, arithmetic=arithmetic,
                                                        named=named, windowed=windowed, sinks=sinks)))

    def paged_route(
        self, query: jax.Array, *, softcap: float | None, arithmetic: bool, named: str,
        windowed: bool = False, sinks: bool = False,
    ) -> Route:
        """`paged_kernel`'s route, reported nowhere (`selection.decided`): a step's decision read ahead of
        it, which the step then runs and reports (`generation.published`)."""
        return decided(PAGED, self.case(query, softcap=softcap, arithmetic=arithmetic, named=named,
                                        windowed=windowed, sinks=sinks))

    @staticmethod
    def paged_of(route: Route) -> PagedKernel | None:
        """The paged kernel `route` names (`paged_route`'s), None where the layer reads the gathered rows."""
        return route.kernel if _is_paged_kernel(route.kernel) else None

    def _value_width(self) -> int:
        """The width the pool stores each value at (the keys' where the values are the keys)."""
        return self._get(self.payloads[-1][0]).shape[-1]

    def _slots(self) -> int:
        """The keys each row reads: its table's slots of pages, or a compact cache's capacity."""
        if self.layout.page_size is not None:
            return self._table().shape[1] * self.layout.page_size
        return self._get(self.payloads[0][0]).shape[1]

    def decode(self, query: jax.Array, lengths: jax.Array, kernel: PagedKernel,
               softcap: float | None, starts: jax.Array | None = None,
               sinks: jax.Array | None = None) -> jax.Array:
        """Attend one query per row `[rows, heads, head_dim]` to the first `lengths` slots of that row,
        from `starts` `[rows]` where given (a window's first slot, which the GPU's kernel reads), with
        `sinks` `[heads]` where the layer has them (the GPU's kernel applies them).

        Decode runs the paged `kernel` the step's selection gave it (`paged_kernel`: the device's, or the
        attention template's decode where the GPU's refuses the pool). The TPU kernel does not scale
        the logits, so the query is multiplied by 1/sqrt(head_dim) first, the
        same scale every other attention path applies. A Mosaic kernel cannot
        be partitioned automatically, and neither can the GPU's Pallas kernel,
        so on a mesh each runs per shard (`manual_map`): each holds its rows'
        queries, lengths and page tables, and the key heads of the pool its
        query heads read, with every page, as the tables index the whole pool.
        """
        def local(query, key, value, lengths, table, *extras):
            # The optional operands as `decode` gave them: the window's starts, the sinks, then the
            # template's values' bound (`BOUND`) and a quantized pool's scales.
            starts = extras[0] if given else None
            sinks = extras[len(given)] if sunk else None
            bounds = extras[len(given) + len(sunk)] if bounded else None
            if kernel == 'template' and dequantizes:
                key_scale, value_scale = extras[-2:]
                return template_quantized(query, key, value, table if paged else None, lengths, key_scale,
                                          value_scale, starts, sinks, bounds, softcap=softcap)
            if kernel == 'template':
                return template_paged(softcap)(query, key, value, table, lengths, starts, sinks, bounds)
            if kernel == 'triton':
                return gpu_paged(softcap)(query, key, value, table, lengths, starts, sinks)
            from jax.experimental.pallas.ops.tpu.paged_attention import paged_attention

            scaled = query * jnp.asarray(1.0 / math.sqrt(self.head_dim), query.dtype)
            return paged_attention(scaled, key, value, lengths, table, attn_logits_soft_cap=softcap,
                                   # A row's pages in blocks the kernel attends at once: the largest
                                   # divisor up to 8, which a block must be (the gcd with 8 gave a row
                                   # of three pages, 384 tokens at 128 a page, one-page blocks).
                                   pages_per_compute_block=max(block for block in range(1, 9)
                                                               if table.shape[1] % block == 0))

        given = () if starts is None else (starts,)
        sunk = () if sinks is None else (sinks,)
        pools = [self._get(name) for name, _ in self.payloads]
        # A quantized pool's codes and their scales (`scale_shape`), which the template reads as they are.
        dequantizes = kernel == 'template' and self.layout.quantized is not None
        scales = (tuple(self._get(scale) for _, scale in self.payloads) * 2)[:2] if dequantizes else ()
        # The template's values' bound as it lies (`BOUND`), which its decode gathers as it reads the values.
        bounded = (self._get(BOUND),) if kernel == 'template' and self.bounded else ()
        paged = self.layout.page_size is not None
        # A dense cache's rows its own, no table: its row indices stand in for one (unread).
        table = self._absolute(self._table()) if paged else jnp.zeros((query.shape[0], 0), jnp.int32)
        arrays = (query, pools[0], pools[-1], lengths, table, *given, *sunk, *bounded, *scales)
        specs, queries = decode_specs(query.shape, paged=paged, starts=bool(given), sinks=bool(sunk),
                                      held=len(bounded) + len(scales))
        return manual_map(local, specs, queries)(*arrays)


def decode_specs(shape: tuple[int, ...], *, paged: bool, starts: bool = False, sinks: bool = False,
                 held: int = 0) -> tuple[tuple, P]:
    """The specs a decode step's per-shard launch (`KVStore.decode`'s `manual_map`) takes its operands in,
    `(query, key, value, lengths, table, starts?, sinks?, *held)`, and its output's: the query `[rows,
    heads, D]` by its logical axes (`DECODE_QUERY`), a pool its key heads (a dense cache `[rows, capacity,
    heads, D]` its rows and heads), lengths, table and starts their rows, the sinks their heads, and the
    `held` arrays laid as a pool's scales (`[KV, P, page]`, a dense cache's `[rows, heads, capacity]`); the
    query's `shape`."""
    queries = logical_spec(DECODE_QUERY, shape)
    # A spec leaves off trailing whole dimensions.
    rows, heads = (*queries, None, None)[:2]
    # A pool's key heads lead, a dense cache's rows (`[rows, capacity, heads, D]`, scales `[rows, heads,
    # capacity]`).
    pooled, scaled = (P(heads), P(heads)) if paged else (P(rows, None, heads), P(rows, heads))
    specs = (queries, pooled, pooled, P(rows), P(rows), *(P(rows),) * starts, *(P(heads),) * sinks,
             *(scaled,) * held)
    return specs, queries


DECODE_QUERY = ("activation_batch", "activation_heads", None)
"""The logical axes of a decode query `[rows, heads, head_dim]`."""


def _rule_owned() -> bool:
    """Whether a quantized model's rule owns the products of the call being traced and quantizes them
    (`attention_quantized.quantizing`), every `PagedCase` built reading it where it is built."""
    from dew.nn.kernels.templates import attention_quantized

    return attention_quantized.quantizing() is not None


@dataclasses.dataclass(frozen=True)
class PagedCase:
    """A decode step over a paged pool as the paged selector reads it (`PAGED`, `KVStore.case`): the
    query's `heads` over the pool's `kv_heads`, `head_dim` wide with values `value_dim` wide; the
    query's `dtype` and the `pool`'s; its `page_size` (None for a compact cache), the format it is
    `quantized` in (None for none), its `groups`; how many ways a mesh splits the query heads
    (`head_shards`); the layer's `softcap`; whether its arithmetic is the reference path's alone
    (`arithmetic`); the `AttentionImpl` it `named`; its `rows`, each one's `queries` and the `keys` each
    reads (its table's slots of pages, or a compact cache's capacity), which a kernel that plans the step
    plans it over (`_template_tiles`); whether it reads each row from its window's first key (`windowed`);
    whether the layer has attention sinks (`sinks`); and whether a quantized model's rule owns the step's
    products and quantizes them (`owned`, read where the case is built, `_rule_owned`), which every paged
    kernel forms inside its launch, past the rule: the gathered rows through the layer's attention, which
    routes by the rule (`dew.nn.attention`'s `AttentionCase.quantized`), take it there."""

    heads: int
    kv_heads: int
    head_dim: int
    value_dim: int
    dtype: jnp.dtype
    pool: jnp.dtype
    page_size: int | None
    quantized: KVDtype | None
    groups: int
    head_shards: int
    softcap: float | None
    arithmetic: bool
    named: str
    rows: int
    queries: int
    keys: int
    windowed: bool = False
    sinks: bool = False
    owned: bool = dataclasses.field(init=False, default_factory=_rule_owned)


_OWNED: Requirement[PagedCase] = Requirement('owned', lambda case: not case.owned,
                                             "a quantized model's rule owns the step's products, which "
                                             "this kernel forms inside its launch, past the rule; the "
                                             "gathered rows through the layer's attention take them",
                                             row=INHERENT)
"""The requirement every paged kernel holds (`PagedCase.owned`): the complexity audit's A1 at a paged step."""


def _paged_layout(device: str) -> tuple[Requirement[PagedCase], ...]:
    """What either device's paged kernel needs of the pool and the step: pages of bf16, unquantized and
    ungrouped, keys and values of one width, a mesh's query-head split within the pool's key heads,
    and arithmetic other than the reference path's."""
    return (
        decode_attention.FAST_FORM,
        _OWNED,
        Requirement('pages', lambda case: case.page_size is not None, "the cache keeps no pages",
                    row=INHERENT),
        Requirement('quantized', lambda case: not case.quantized,
                    f"the {device} kernel reads bf16 pages; a quantized pool is read through the gather, "
                    "which dequantizes it", row='roadmap: paged decode over quantized pools'),
        Requirement('groups', lambda case: case.groups == 1,
                    "a grouped pool keeps each group's pages where they are, which the gather reads",
                    row='roadmap: paged decode over grouped pools'),
        Requirement('dtype', lambda case: case.pool == jnp.bfloat16 and case.dtype == case.pool,
                    lambda case: f"the {device} kernel reads a bf16 query over bf16 pages, not "
                                 f"{case.dtype} over {case.pool}", row=INHERENT),
        Requirement('widths', lambda case: case.value_dim == case.head_dim,
                    "the paged kernels read keys and values of one width; narrower values take the "
                    "gathered rows, which the attention core widens", row=INHERENT),
        Requirement('head_shards', lambda case: case.kv_heads % case.head_shards == 0,
                    "a mesh splits the query heads past the pool's key heads, whose pages the kernel reads "
                    "per shard", row=INHERENT),
        Requirement('arithmetic', lambda case: not case.arithmetic,
                    "the step asks for arithmetic only the reference path computes (`reference_only`)",
                    row=INHERENT),
    )


TRITON_PAGED_SUPPORTS: tuple[Requirement[PagedCase], ...] = (
    decode_attention.CUDA,
    *_paged_layout('GPU'),
    decode_attention.PAGED_GEOMETRY,
)
"""Dew's Pallas paged decode kernel (`decode_attention.attend_paged`). Its derivatives at every order
are the gathered attention's, through the attention dispatch (`gpu_paged`), so neither a backward's
kernel nor forward mode limits it."""

def _template_tiles(case: PagedCase) -> bool:
    """Whether the attention template's decode reads `case`'s pool: its work list derives a launch on the
    GPU for the step itself (`attention_decode.planned`, as `attention_decode.attend` plans it), its rows,
    queries, keys, value width, codes and hooks the case's, a key tile whole in a page or a page's keys
    whole in its tiles where its family copies them in pieces, within its shared memory (a tile of 16-key
    pages an A100's copies join, which no tile of its holds at width 128, dd-q5p4)."""
    from dew.nn.kernels.templates import attention as template, attention_decode

    rows, keys, page = case.rows, case.keys, case.page_size
    query = jax.ShapeDtypeStruct((rows, case.queries, case.heads, case.head_dim), case.dtype)
    stored = case.dtype if case.quantized is None else jnp.dtype(case.quantized)
    if page is None:
        pools = [jax.ShapeDtypeStruct((rows, keys, case.kv_heads, width), stored)
                 for width in (case.head_dim, case.value_dim)]
        table = None
    else:
        pools = [jax.ShapeDtypeStruct((case.kv_heads, rows * keys // page, page, width), stored)
                 for width in (case.head_dim, case.value_dim)]
        table = jax.ShapeDtypeStruct((rows, keys // page), jnp.int32)
    scale = jax.ShapeDtypeStruct((rows, case.kv_heads, keys), jnp.float32)
    scales = None if case.quantized is None else (scale, scale)
    sinks = jax.ShapeDtypeStruct((case.heads,), jnp.float32) if case.sinks else None
    derived = []

    def planned(query, key, value, table, scales, sinks):
        spans = template.spans(case.queries, keys, rows, lengths=jnp.full((rows,), keys, jnp.int32))
        initial = None if sinks is None else template.sinks(sinks, rows, case.queries, case.value_dim)
        capped = None if case.softcap is None else template.Capped(case.softcap)
        hooks = template.Hooks(score=Hook(capped), initial=initial)
        derived.append(attention_decode.planned(query, key, value, spans, hooks, table=table,
                                                scales=scales)[0])
        return query

    jax.eval_shape(planned, query, *pools, table, scales, sinks)
    return derived[0] is not None


def _converts(stored: KVDtype) -> bool:
    """Whether the current GPU's template converts a pool's codes `stored` in its walk (`mosaic.converts`:
    int8 on any, an FP8 on sm_89 on)."""
    from dew.nn.kernels.templates import mosaic

    return mosaic.converts(jnp.dtype(stored))


TEMPLATE_PAGED_SUPPORTS: tuple[Requirement[PagedCase], ...] = (
    decode_attention.FAST_FORM,
    _OWNED,
    Requirement('pages', lambda case: case.page_size is not None or case.quantized is not None,
                "the cache keeps no pages and no codes: the layer's attention reads it", row=INHERENT),
    decode_attention.CUDA,
    Requirement('dtype', lambda case: case.dtype in (jnp.bfloat16, jnp.float16)
                and (case.pool == case.dtype if case.quantized is None
                     else _converts(case.quantized)),
                lambda case: f"the template's decode reads a 16-bit query over pages of its dtype or of "
                             f"codes it dequantizes, not {case.dtype} over {case.pool}", row='ledger 3624'),
    Requirement('head_shards', lambda case: case.kv_heads % case.head_shards == 0,
                "a mesh splits the query heads past the pool's key heads, whose pages the kernel reads "
                "per shard", row=INHERENT),
    Requirement('arithmetic', lambda case: not case.arithmetic,
                "the step asks for arithmetic only the reference path computes (`reference_only`)",
                row=INHERENT),
)
"""The attention template's decode over the pages (`attention_decode.attend`'s `table`): a GPU's paged
step where Dew's Pallas kernel turns the pool down (its values narrower than its keys, a 16-bit query of
fp16, a pool split into groups, read through its table's pages past each group's part's start,
`KVStore._absolute`, a quantized pool's codes dequantized in its walk, `template_quantized`), its derivatives
at every order the gathered attention's (`template_paged`)."""

TPU_PAGED_SUPPORTS: tuple[Requirement[PagedCase], ...] = (
    Requirement('capability', lambda case: generation.backend() == 'tpu',
                "the paged attention kernel runs on a TPU", row=INHERENT),
    *_paged_layout('TPU'),
    Requirement('windowed', lambda case: not case.windowed,
                "the TPU paged kernel reads every slot to a row's length, not a window's span",
                row='roadmap: TPU paged decode over windows'),
    Requirement('sinks', lambda case: not case.sinks,
                "jax's TPU paged attention has no sinks; the gathered rows' attention applies them",
                row=INHERENT),
    Requirement('lanes', lambda case: case.head_dim % 128 == 0,
                lambda case: f"jax's TPU paged attention blocks its outputs in 128-lane tiles, which a "
                             f"{case.head_dim}-wide head does not fill (Pallas TPU's block rule, row 7228)",
                row=INHERENT),
    Requirement('fp32_by_bf16_precise',
                lambda case: (not declares_fp32_products(jax.config.jax_default_matmul_precision)
                              or generation.gpu_target().fp32_by_bf16_precise),
                "the TPU's MXU takes no fp32-precision product of the kernel's fp32 weights with its bf16 "
                "values, which a run declaring fp32 products asks of it (`precision.declares_fp32_products`: "
                "'highest' or F32_F32_F32; a v5e, row 6994)",
                row=INHERENT),
)
"""jax's Pallas TPU paged attention, which applies a logit softcap itself."""


def _paged_preferred(case: PagedCase) -> str:
    """The device's paged kernel where the layer's `AttentionImpl` leaves the choice to it ('auto', or the
    fused kernel the device's own decode would take, 'cudnn' or 'tpu'), else the gathered rows through
    the layer's own kernel. On a GPU the attention template's decode over the pages, Dew's Pallas kernel
    where the template takes no such step: on a GH200 the template's paged step took 0.65 to 0.89 of the
    Pallas kernel's time (B32 x 4096 keys, 16-key pages 176.6 against 269.8 us, 64-key 174.7 against
    215.4; B1 x 32768 64.8 against 85.0 and 64.7 against 72.8; 32 query heads over 8, 128 wide, bf16), 1 to
    2% over its own dense read (M-DD-2, CUPTI step sums, three interleaved rounds, W5-gh200)."""
    device = generation.backend()
    if device == 'gpu' and case.named in ('auto', 'cudnn'):
        return 'template'
    if device == 'tpu' and case.named in ('auto', 'tpu'):
        return 'tpu'
    return 'gathered'


PAGED: Op[PagedCase] = Op(Choice.PAGED_DECODE, (
    Kernel('triton', TRITON_PAGED_SUPPORTS),
    decode_attention.IndexedKernel[PagedCase]('template', TEMPLATE_PAGED_SUPPORTS, tiles=Requirement(
        'tiles', _template_tiles,
        lambda case: f"the attention template's decode derives no launch over pages of {case.page_size} keys "
                     "on this GPU", row='ledger 3648')),
    Kernel('tpu', TPU_PAGED_SUPPORTS),
    Kernel('gathered', (), generic=True),
), _paged_preferred)
"""The paged selector: a decode step over a paged pool reads it on a GPU through the attention template's
decode where its requirements hold (`TEMPLATE_PAGED_SUPPORTS`, `_paged_preferred`'s receipt), else Dew's
Pallas kernel where its requirements hold (`TRITON_PAGED_SUPPORTS`), on a TPU through jax's paged kernel
(`TPU_PAGED_SUPPORTS`), else the gathered rows through the layer's attention
(`CausalSelfAttention._decode_attention`). The direct paged kernels implement only the fast form. An
accurate step gathers the visible rows' full key and value capacities (dequantized for a coded pool)
and applies its lengths, window and sinks in the layer, rather than reading only the live pages."""


def _head_shards(query: jax.Array) -> int:
    """How many ways the mesh splits a decode query's heads."""
    mesh = jax.sharding.get_abstract_mesh()
    heads = (*logical_spec(DECODE_QUERY, query.shape), None, None)[1]
    return math.prod(mesh.shape[axis] for axis in mesh_axes(heads))


def _gather_pages(pool: jax.Array, table: jax.Array, groups: int) -> jax.Array:
    """The existing grouped page read as `[rows, capacity, heads, ...]`."""
    rows = jax.vmap(lambda part, index: part[:, index], in_axes=(1, 0), out_axes=1)(
        grouped(pool, 1, groups), grouped(table, 0, groups))
    return jnp.moveaxis(rows.reshape(pool.shape[0], table.shape[0],
                                     table.shape[1] * pool.shape[2], *pool.shape[3:]), 0, 2)


def _gathered_attention(query, key, value, table, lengths, starts=None, sinks=None, bounds=None, *,
                        softcap=None):
    """The paged kernel's arithmetic over the gathered rows, through the attention dispatch: one query a
    row over the first `lengths` keys of its pages, from its `starts` where a window gives them, its
    scaled logits bounded by `softcap` where given, with the layer's `sinks` `[heads]` where it has them.
    An inactive row reads one slot. Its backward is the paged kernel's (`_paged_backward`). The template's
    `bounds` (`BOUND`) choose its kernel, not what it computes, so this arithmetic reads none."""
    from dew.nn.attention import scaled_dot_product_attention

    keys, values = _gather_pages(key, table, 1), _gather_pages(value, table, 1)
    return scaled_dot_product_attention(query[:, None], keys, values, softcap=softcap, sinks=sinks,
                                        key_value_seq_lengths=jnp.maximum(lengths, 1),
                                        key_value_seq_starts=starts)[:, 0]


def _gathered_tangent(*operands, softcap=None):
    """`_gathered_attention` traced for forward mode (`forward_mode_attention`): a fused kernel the
    dispatch takes keeps its value and takes its tangent from the reference path's, so `jax.jvp`
    differentiates it at every order, which a reverse-only fused kernel would not."""
    from dew.nn.attention import forward_mode_attention

    with forward_mode_attention():
        return _gathered_attention(*operands, softcap=softcap)


def _paged_forward(query, key, value, table, lengths, starts=None, sinks=None, *, softcap=None):
    # Interpreted off a GPU, as splash's kernels are off a TPU (`tpu_attention`): the backend the dispatch
    # routes by (`backend`, its `assumed` included), not the host's.
    return decode_attention.attend_paged(query, key, value, table, jnp.maximum(lengths, 1), starts,
                                         softcap=softcap, sinks=sinks, interpret=backend() != "gpu"), ()


def _paged_backward(saved, operands, cotangent, live, *, softcap=None):
    """The cotangents of the operands' leaves at `live`, those a reverse pass differentiates, from the
    gathered attention's pullback (`_gathered_attention`)."""
    # The query's and pools' cotangents leave only with the sinks' gradient formed (operand 6, the call's
    # parameter: `with_gradients_formed_at`).
    pulled = jax.vjp(functools.partial(_gathered_attention, softcap=softcap), *operands)[1](cotangent)
    formed = jax.tree.leaves(with_gradients_formed_at(tuple(pulled), (6,)))
    return tuple(formed[index] for index in live)


@functools.cache
def gpu_paged(softcap: float | None):
    """Dew's Pallas decode kernel over the pages (`decode_attention.attend_paged`) under the layer's
    `softcap`, over `(query, key, value, table, lengths, starts, sinks)`, the last two None where the
    step has none; its derivatives at every order are the gathered attention's
    (`bind`'s stated reverse), the sinks' among them: reverse mode runs the backward of whichever
    kernel the dispatch takes for it (`_gathered_attention`), a call cuDNN's width and determinism limits
    turn down included, and forward mode takes the forward-mode path's tangent (`_gathered_tangent`),
    with no context of the caller's. An inactive row reads one slot, so its unused output stays
    finite."""
    return _paged(_paged_forward, softcap)


def _paged(forward: Callable, softcap: float | None) -> Callable:
    """A decode `forward` over the pages under `softcap`, its derivatives at every order the gathered
    attention's (`bind`'s stated reverse: reverse mode `_paged_backward`, forward mode and the orders
    above the first `_gathered_tangent`), a kernel's glue."""
    stepped = functools.partial(forward, softcap=softcap)
    meaning = functools.partial(_gathered_tangent, softcap=softcap)
    return bind(Statement("test_the_paged_decode_kernel_holds_every_order", meaning=meaning),
                Realization(lambda *operands: stepped(*operands)[0], kind=KernelGlue(),
                            pulled=functools.partial(_paged_backward, softcap=softcap), forward=stepped))


def _template_forward(query, key, value, table, lengths, starts=None, sinks=None, bounds=None, *,
                      softcap=None, scales=None):
    """The attention template's decode over the pages (`attention_decode.attend`): one query a row over its
    keys from `starts` (a window's first, where given) to `lengths`, under the `softcap` and the `sinks`
    `[heads]` the layer has, its values' `bounds` as they lie (`BOUND`) choosing its kernel. An inactive
    row reads one slot."""
    from dew.nn.kernels.templates import attention as template, attention_decode

    rows = query.shape[0]
    keys = key.shape[1] if table is None else table.shape[1] * key.shape[2]
    spans = template.spans(1, keys, rows, lengths=jnp.maximum(lengths, 1), starts=starts)
    hooks = template.Hooks(score=Hook(None if softcap is None else template.Capped(softcap)),
                           initial=None if sinks is None else template.sinks(sinks, rows, 1, value.shape[-1]))
    # Interpreted where the arrays lie off a GPU (Mosaic GPU compiles on one alone), whatever GPU the step
    # is chosen for (`generation.assumed`).
    out = attention_decode.attend(query[:, None], key, value, spans, hooks, table=table,
                                  interpret=generation.placed_platform() != "gpu", scales=scales,
                                  bounds=bounds)
    return out[:, 0], ()


def template_quantized(query, key, value, table, lengths, key_scale, value_scale, starts=None, sinks=None,
                       bounds=None, *, softcap=None):
    """The attention template's decode over a quantized pool (`_template_forward`'s): its codes `key` and
    `value` read as they are and dequantized in the walk by their scales (`attention_decode.attend`'s
    `scales`, ledger 3624): a paged pool's `[KV, P, page, D]` and `[KV, P, page]`, its scales put in each
    row's key order by its `table`; a dense cache's `[rows, capacity, KV, D]` and head-major `[rows, KV,
    capacity]`, as they lie (`table` None)."""
    if table is None:
        return _template_forward(query, key, value, None, lengths, starts, sinks, bounds, softcap=softcap,
                                 scales=(key_scale, value_scale))[0]
    return _template_forward(query, key, value, table, lengths, starts, sinks, bounds, softcap=softcap,
                             scales=(_rows_ordered(key_scale, table), _rows_ordered(value_scale, table)))[0]


def _rows_ordered(scale: jax.Array, table: jax.Array) -> jax.Array:
    """A paged pool's scales `[KV, P, page]` at each row's pages of `table` `[rows, pages a row]`, in the
    row's key order, heads first: `[rows, KV, keys]`, the paged read's (`_gather_pages`) heads moved."""
    return jnp.swapaxes(_gather_pages(scale, table, 1), 1, 2)


@functools.cache
def template_paged(softcap: float | None):
    """The attention template's decode over the pages (`_template_forward`) under the layer's `softcap`,
    over `(query, key, value, table, lengths, starts, sinks)` as `gpu_paged` takes them, its derivatives at
    every order the gathered attention's (`bind`'s stated reverse), as `gpu_paged`'s."""
    return _paged(_template_forward, softcap)


@dataclasses.dataclass(frozen=True)
class Append:
    """Stores a call's keys and values, then reads the cache; `open_kv_cache` returns one.

    The keys it reads back are in the store's rotation, so the query that
    attends to them must go through `query` first.
    """

    store: KVStore
    positions: jax.Array

    def __call__(self, key: jax.Array, value: jax.Array) -> tuple[jax.Array, jax.Array]:
        self.store.write(key, value, self.positions)
        return self.store.read()

    def query(self, query: jax.Array) -> jax.Array:
        """Return `query` `[..., head_dim]` in the basis that the stored keys are in."""
        rotation = self.store.rotation
        return query if rotation is None else rotated(query, rotation)

    def places(self, places: jax.Array) -> jax.Array:
        """Store the call's token places beside its keys and return every slot's, `[rows, capacity]`.

        `places` are `[rows, tokens]` or one vector the rows share. A chunk
        and ALiBi read a cached key at the place the call that wrote it
        counted its token at (`dew.nn.inputs.counted_places`). A caller may
        place a row's tokens anywhere, so a slot is no place of its own, and a
        paged pool keeps the places in its pages, which a shared prefix's
        pages then carry.
        """
        self.store.write_slots(PLACES, jnp.broadcast_to(places, self.positions.shape), self.positions)
        return self.store.read_places()

    def documents(self, segments: jax.Array | None) -> jax.Array:
        """Store the call's tokens' documents beside their keys and return every slot's, `[rows, capacity]`:
        a call's `segments` `[rows, tokens]` (`dew.layout.Coordinates.segments`, from 1, 0 padding; None,
        one document a row) numbered on from the row's, its first document continuing the row's last as
        its first token continues the row's state (`Coordinates.starts`), the row's first document 1. So a
        later call reads its own document's keys alone (`dew.nn.mixers.attention`), and a call never names
        a document before the row's last: one whose state a recurrent layer no longer holds. A cache of a
        document a row (`KVCache.documents`) keeps none, its every held slot's 1, and takes no packed call."""
        if not self.store.layout.documents:
            if segments is not None:
                raise ValueError("a cache of one document a row (KVCache(documents=False)) takes no packed "
                                 "call: open one that keeps its documents (documents=True)")
            return cached_validity(self.store.module, self.store._slots()).astype(jnp.int32)
        held = self.store.read_slots(DOCUMENTS)
        first = jnp.min(jnp.where(self.positions >= 0, self.positions, held.shape[-1]), axis=-1,
                        keepdims=True)
        # A row's slots fill in order and its documents ascend over them, so its last before the call is its
        # slot's before the call's first (none at slot 0): one read a row, no pass over its slots.
        before = jnp.take_along_axis(held, jnp.clip(first - 1, 0, held.shape[-1] - 1), axis=-1)
        last = jnp.where(first > 0, before, 0)
        own = jnp.asarray(self.positions >= 0 if segments is None else segments, jnp.int32)
        numbered = jnp.where(own > 0, jnp.maximum(last, 1) + own - 1, 0)
        self.store.write_slots(DOCUMENTS, numbered, self.positions)
        return self.store.read_slots(DOCUMENTS)

    def groups(self, name: str, groups: jax.Array | None) -> jax.Array:
        """Store the call's tokens' groups of field `name` `[rows, tokens]` beside their keys, -1 where it
        carries none, and return every slot's, `[rows, capacity]`: a later call's token reads its block's
        earlier keys by them, and a layer sharing these keys reads them too."""
        written = jnp.full(self.positions.shape, -1, jnp.int32) if groups is None else groups
        self.store.write_slots(GROUPS[name], written, self.positions)
        return self.store.read_groups(name)


def unpaged(layout: KVCache) -> KVCache:
    """`layout` unpaged, each row's cache whole in its own slots (`page_size`, `pages` and `groups` dropped),
    its format kept: a server's 'whole' rows (`dew.inference.serving`), and the cache a strategy that
    regroups its rows decodes over where its pool is split among groups (`regrouped_layout`)."""
    return dataclasses.replace(layout, page_size=None, pages=None, groups=1)


def regrouped_layout(layout: KVCache, prompts: int, width: int, prompt: int, new_tokens: int,
                     capacity: int, *, rebuilds: bool = False) -> KVCache:
    """The layout a search that regroups its rows (`dew.sampling.strategies.Regrouping`) decodes over:
    `prompts` rows of `prompt` slots prefilled, then `width` rows each, `new_tokens` more tokens apiece (the
    steps its loop advances them, past its budget too).

    A pool split among groups (`KVCache.groups`) decodes unpaged (`unpaged`), said in the log: a regrouped
    row's parent may lie in another group's part (row 8493); so does a model that rebuilds its cache past a
    position (`rebuilds`, LongRoPE's), whose rebuild opens every row its own block and picks its leaves by
    row (row 8494). An undivided pool keeps its pages, a regrouped row sharing its parent's
    written ones (`gather_cache_rows`), sized for both phases: the prefill's tables give each prompt row
    its whole block (`default_page_table`, `refuse_unassigned`), `prompts * per_row` pages; past the branch,
    a prompt of `f` whole pages, which its rows share, holds at most `f + width * min(own, per_row - f)`,
    each row's own pages past them at most `own = ceil(new_tokens / page_size) + 1` (the prompt's last part
    page and its decoded tokens' pages, the page its next token lands in among them) and no more than its
    table's columns past the shared ones. That count grows with `f` while `own` binds and falls after, so a
    prompt of at most `prompt // page_size` whole pages holds the most at the least of that and
    `per_row - own`; never more than its rows' whole blocks, the dense cache's slots. A layout naming a
    smaller pool is refused, with the least it can be. A dense layout is the layout."""
    if layout.page_size is None:
        return layout
    if layout.groups > 1 or rebuilds:
        row = 8494 if rebuilds else 8493
        _log.info("a search that regroups its rows decodes its paged cache unpaged, each row's cache "
                  "whole: %s (row %d)", "its model rebuilds its cache past a position" if rebuilds
                  else f"its pool is split among {layout.groups} groups", row, extra={"row": row})
        return unpaged(layout)
    size = layout.page_size
    per_row, own = capacity // size, -(-new_tokens // size) + 1
    whole = min(prompt // size, max(0, per_row - own))
    least = max(prompts * per_row, prompts * (whole + width * min(own, per_row - whole)))
    if layout.pages is None:
        return dataclasses.replace(layout, pages=least)
    if layout.pages < least:
        raise ValueError(f"a search of {width} rows a prompt over {prompts} prompts of {prompt} slots, "
                         f"{new_tokens} new tokens each, needs a pool of at least {least} pages of {size} "
                         f"slots; the layout names {layout.pages}")
    return layout


def _banked_page_copies(bank: jax.Array, own: jax.Array, parents: jax.Array) -> jax.Array:
    """An offloaded bank's pool `[layers, heads, pages, ...]` with each layer's pages `parents` `[layers,
    rows]` copied to its pages `own`, a layer at a time and a page at a time where the bank lies
    (`host_memory.fetched_at`, `stored_at` at a layer and a page): each layer's pages read to the device
    before any of them is written (a row's own page may be another's parent's; one layer's pages never
    another's), a page past the pool read as its last and written as none, as `pages_read` and
    `pages_written` take a pool's."""
    layers = own.shape[0]
    last = bank.shape[2] - 1

    def layer_copies(layer, pool: jax.Array) -> jax.Array:
        held = jax.lax.map(lambda page: fetched_at(pool, (layer, page), (0, 2)),
                           jnp.minimum(parents[layer], last))

        def write(row, pool: jax.Array) -> jax.Array:
            target = own[layer, row]
            return stored_at(pool, held[row], (layer, target), (0, 2), kept=target <= last)

        return jax.lax.fori_loop(0, own.shape[1], write, pool)

    return jax.lax.fori_loop(0, layers, layer_copies, bank)


def gather_cache_rows(cache, rows, *, deferred: frozenset[tuple[str, ...]] = frozenset()):
    """A decode cache reindexed on its batch axis, one gather per leaf; the leaves by row of the scanned
    runs `deferred` names (`deferred_runs`) left as they are, which the call after it gathers a layer at a
    time (`RegroupedCall`).

    Every leaf a decode step writes carries its batch on axis zero, or on axis
    one under a scanned run's bank, which a decode over a banked store keeps,
    its layers first (`row_axis`): keys and values with validity and cursor, a
    delta net's states, latent attention's cache, image groups, a multimodal
    model's next position. `rows` is any index array: repeats duplicate a row's
    state, a permutation reparents rows, a different length changes the row
    count; beam branching and speculative rollback are both this. A paged
    store's rows share their parents' pages instead (`_regrouped_pages`), its
    pool (`POOLED`) never gathered by row.
    """
    leaves, structure = jax.tree_util.tree_flatten_with_path(cache)
    # Each paged store, by its path, its leaves by their names and their places among the cache's.
    stores: dict[tuple, dict[str, tuple[int, jax.Array]]] = {
        path[:-1]: {} for path, _ in leaves if leaf_name(path) == TABLE}
    regrouped = []
    for index, (path, leaf) in enumerate(leaves):
        name = leaf_name(path)
        if path[:-1] in stores and name is not None:
            stores[path[:-1]][name] = index, leaf
        if path[:-1] in stores:
            regrouped.append(None)
        elif row_axis(path) and _run_of(path) in deferred:
            regrouped.append(leaf)
        else:
            regrouped.append(on_device(lambda held: jnp.take(held, rows, axis=0), leaf,
                                       banked=bool(row_axis(path))))
    for path, named in stores.items():
        written = _regrouped_pages({name: leaf for name, (_, leaf) in named.items()}, rows,
                                   bool(row_axis((*path, jax.tree_util.DictKey(TABLE)))))
        for name, (index, _) in named.items():
            regrouped[index] = written[name]
    return jax.tree_util.tree_unflatten(structure, regrouped)


def _regrouped_pages(store: Mapping[str, jax.Array], rows: jax.Array, banked: bool) -> dict[str, jax.Array]:
    """One paged store's leaves (`TABLE`'s and its siblings', by name) reindexed on its rows by `rows`,
    as `gather_cache_rows` reindexes a dense one, each new row reading as its parent read: its per-row
    leaves (its table, its cursor) gathered, and the pages its parent wrote whole (before the parent's
    cursor's page) shared, read only; the page its next token lands in its own: its parent's, for the
    first new row of each parent whose page no row reads as written, else a free page of the pool (one no
    new row's table holds below its cursor's page, nor a kept one) with the parent's tokens in it copied.
    A table's columns past a row's cursor's page hold that page again, which a decode's kernels read
    whole tiles of past a row's length and every reader masks: a regrouped row writes into its cursor's
    page alone before it is regrouped again, as a beam's step does. A pool too small for every new row's
    page drops the writes of those past it, as a write past any paged pool does; `generate` sizes the pool
    for its search. Under a bank (`banked`) each layer's store alike; an offloaded pool
    (`KVCache.offloaded`) unbanked moves the pages copied alone, a banked one a layer at a time."""
    cursor_name = next(name for name in store if name in ROW_CURSORS)
    payload = store["cached_key"]
    axis = 2 if banked else 1
    pages, size = payload.shape[axis], payload.shape[axis + 1]
    columns = store[TABLE].shape[-1]

    parents_of = jnp.where(rows < 0, rows + store[TABLE].shape[-2], rows)
    # Each new row is its parent's first where it is the least new row of that parent.
    least = jnp.full(store[TABLE].shape[-2], rows.shape[0]).at[parents_of].min(jnp.arange(rows.shape[0]))
    first = least[parents_of] == jnp.arange(rows.shape[0])

    def placed(table: jax.Array, cursor: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """A layer's new table, and the pages its copies read (`parents`) and write (`own`), the pool's size
        where a row copies nothing."""
        table, cursor = table[parents_of], cursor[parents_of]
        tail = cursor // size
        written = jnp.arange(columns)[None, :] < tail[:, None]
        read = jnp.zeros(pages, bool).at[jnp.where(written, table, pages)].set(True, mode="drop")
        writes = tail < columns
        parent = jnp.where(writes, jnp.take_along_axis(table, jnp.minimum(tail, columns - 1)[:, None],
                                                        axis=1)[:, 0], pages)
        keep = first & (parent < pages) & ~read[jnp.minimum(parent, pages - 1)]
        held = read.at[jnp.where(keep, parent, pages)].set(True, mode="drop")
        fresh = writes & ~keep
        free = jnp.nonzero(~held, size=rows.shape[0], fill_value=pages)[0]
        own = jnp.where(fresh, free[jnp.cumsum(fresh) - 1], pages)
        tail_page = jnp.where(keep, parent, own)
        table = jnp.where(written, table, tail_page[:, None])
        # A parent whose cursor's page holds no token yet (at a page's start, its column the page before
        # again or none) leaves its child's empty.
        copies = fresh & (parent < pages) & (cursor % size > 0)
        return table, jnp.where(copies, parent, pages), jnp.where(copies, own, pages)

    allot = jax.vmap(placed) if banked else placed
    table, parents, own = allot(store[TABLE], store[cursor_name])

    def copied(pool: jax.Array, own: jax.Array, parents: jax.Array) -> jax.Array:
        # Every parent's page read before any is written: a row's own page may be another's parent's.
        return pages_written(pool, own, pages_read(pool, parents, 1), 1)

    regrouped = {}
    for name, leaf in store.items():
        if name == TABLE:
            regrouped[name] = table
        elif name in POOLED:
            # An offloaded pool's pages move a page at a time (`pages_read`, `pages_written`; a bank's,
            # `_banked_page_copies`), a resident bank's layers mapped.
            if not banked:
                regrouped[name] = copied(leaf, own, parents)
            elif on_host(leaf):
                regrouped[name] = _banked_page_copies(leaf, own, parents)
            else:
                regrouped[name] = jax.vmap(copied)(leaf, own, parents)
        else:
            regrouped[name] = on_device(lambda held: jnp.take(held, rows, axis=0), leaf, banked=banked)
    return regrouped


def cache_positions(module: nn.Module, batch: int, length: int, valid) -> jax.Array:
    """Compact cache slots for real tokens, independently per row, `[batch, length]`, -1 for padding; the
    module's cursor (`cursor`) advances by each row's real tokens.

    A row's tokens fill its slots in order, so the cursor alone says which
    hold one (`cached_validity`)."""
    valid = jnp.ones((batch, length), bool) if valid is None else jnp.asarray(valid, bool)
    if valid.shape != (batch, length):
        raise ValueError(f"cache validity must be {(batch, length)}, got {valid.shape}")
    index = cache_variables(module, cursor(batch))[CURSOR]
    positions = appended_slots(index.value, valid)
    kept(index, index.value + jnp.sum(valid, axis=1, dtype=jnp.int32), CURSOR)
    return positions


def appended_slots(index: jax.Array, valid: jax.Array) -> jax.Array:
    """Each real token's (`valid`, `[rows, tokens]`) slot after its row's cursor `index` `[rows]`, its row's
    tokens in order, -1 for padding (`cache_positions`)."""
    return jnp.where(valid, index[:, None] + prefix_sum(valid, dtype=jnp.int32) - 1, -1)


def mixed_positions(index: jax.Array, admitted: Admitted, valid) -> jax.Array:
    """Each token's slot in its row in a serving step's mixed call (`dew.nn.inputs.Admitted`), `[1,
    tokens]`, -1 for padding: a decoding row's token at its row's count `index` `[rows]`, an admitted
    prompt's after its row's start (`Admitted.cursors`)."""
    rows, pieces = index.shape[0], admitted.slots.shape[0]
    valid = jnp.asarray(valid, bool)[0]
    prompt = valid[rows:].reshape(pieces, -1)
    filled = admitted.cursors[:, None] + prefix_sum(prompt, dtype=jnp.int32) - 1
    positions = jnp.concatenate([jnp.where(valid[:rows], index, -1),
                                 jnp.where(prompt, filled, -1).reshape(-1)])
    return positions[None]


def mixed_counts(index: jax.Array, admitted: Admitted, positions: jax.Array) -> jax.Array:
    """Each row's count of real tokens `[rows]` after a mixed call whose tokens sit at `positions` `[1,
    tokens]` (`mixed_positions`): a decoding row's one more where its token is real, an admitted row's its
    start and its prompt's real tokens, a padding piece's (its slot past the rows) dropped."""
    rows, pieces = index.shape[0], admitted.slots.shape[0]
    prompt = positions[0, rows:].reshape(pieces, -1)
    return (index + (positions[0, :rows] >= 0)).at[admitted.slots].set(
        admitted.cursors + jnp.sum(prompt >= 0, axis=1, dtype=jnp.int32), mode="drop")


@dataclasses.dataclass(frozen=True)
class AdmittedRows:
    """A serving step's mixed call (`dew.nn.inputs.Admitted`) as a layer that holds each row's own state
    reads it (a recurrence's memory, a convolution's history, `held`): the call's `[1, rows + A * W]` tokens
    apart (`apart`) into the decoding rows', one token a row continuing that row's state, and the `A`
    admitted pieces', `W` tokens a row continuing its slot's state where it continues the slot (its cursor
    past 0) and the state a fresh row opens with where it starts it (`entered`), each run as the separate
    decode and prefill calls run them; their outputs joined in the call's order (`joined`), and the state
    each leaves written to its row (`written`): a decoding row's where its token is real, an idle row's left
    as it was, an admitted piece's to its slot, a padding piece's (its slot past the rows) nowhere. The one
    policy every such layer's mixed call reads, as attention reads the call's rows by `mixed_positions`."""

    admitted: Admitted
    rows: int
    width: int

    @classmethod
    def of(cls, admitted: Admitted, rows: int, length: int) -> AdmittedRows:
        """The mixed call of `length` tokens over a cache of `rows` rows: `rows` decoding tokens, then the
        admitted pieces' tokens, as many a piece."""
        pieces = admitted.slots.shape[0]
        width, extra = divmod(length - rows, pieces)
        if length < rows or extra:
            raise ValueError(f"a mixed call of {length} tokens over {rows} rows holds its {pieces} pieces' "
                             "tokens, as many a piece, after a token a row")
        return cls(admitted, rows, width)

    @property
    def pieces(self) -> int:
        """The admitted pieces, a row each."""
        return self.admitted.slots.shape[0]

    def token_rows(self) -> jax.Array:
        """Each of the call's tokens' cache row `[rows + A * W]`: a decoding row's own, a piece's its slot
        (`Admitted.slots`), where its writes go (`KVStore.write_tokens`)."""
        return jnp.concatenate([jnp.arange(self.rows), jnp.repeat(self.admitted.slots, self.width)])

    def apart(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """`x` `[1, rows + A * W, ...]`, a token's each, as the decoding rows' `[rows, 1, ...]` and the
        pieces' `[A, W, ...]`."""
        tail = x.shape[2:]
        return x[0, :self.rows, None], x[0, self.rows:].reshape(self.pieces, self.width, *tail)

    def joined(self, decoded: jax.Array, prompted: jax.Array) -> jax.Array:
        """The decoding rows' `[rows, 1, ...]` and the pieces' `[A, W, ...]` as the call's `[1, rows + A *
        W, ...]` (`apart`'s inverse)."""
        tail = decoded.shape[2:]
        return jnp.concatenate([decoded.reshape(self.rows, *tail),
                                prompted.reshape(self.pieces * self.width, *tail)])[None]

    def entered(self, held: jax.Array, opened: Opened | jax.Array) -> jax.Array:
        """Each piece's state as it enters `[A, ...]`: its slot's, of the rows' `held` `[rows, ...]`, where
        it continues its slot, else what a fresh row opens with (a slot's former occupant's state is no new
        request's): `opened`, the leaf as its holder states it for a row, or each piece's own `[A, ...]`
        where a fresh row opens with its request's (its rounding key, `Admitted.keys`)."""
        continues = (self.admitted.cursors > 0) & (self.admitted.slots < self.rows)
        taken = held[jnp.minimum(self.admitted.slots, self.rows - 1)]
        if isinstance(opened, Opened):
            if callable(opened.fill):
                raise ValueError("a row's own state opens at a value, and this leaf opens by a function")
            fresh = jnp.full(taken.shape, opened.fill, opened.dtype)
        else:
            fresh = jnp.asarray(opened, held.dtype)
        return jnp.where(continues.reshape(-1, *(1,) * (held.ndim - 1)), taken.astype(fresh.dtype), fresh)

    def written(self, held: jax.Array, decoded: jax.Array, prompted: jax.Array, fed: jax.Array) -> jax.Array:
        """The rows' state `held` `[rows, ...]` after the call: a decoding row's `decoded` `[rows, ...]` where
        its token is real (`fed` `[rows]`), else its own, then each admitted piece's `prompted` `[A, ...]` at
        its slot, a padding piece's dropped; in `held`'s dtype."""
        kept = jnp.where(fed.reshape(-1, *(1,) * (held.ndim - 1)), decoded.astype(held.dtype), held)
        return kept.at[self.admitted.slots].set(prompted.astype(held.dtype), mode="drop")

    def held(self, run: Callable, operands, valid: jax.Array | None, held, opened, *,
             pieces: Callable | None = None):
        """`run(operands, valid, held) -> (outputs, held')` over the decoding rows and over the pieces apart
        (`apart`), the pieces by `pieces` where given (a side whose separate call rounds otherwise, a
        prefill's conv): `operands` a tree of the call's `[1, rows + A * W, ...]` leaves, `valid` its tokens'
        reality `[1, rows + A * W]` (every token real where None), `held` a tree of the rows' state leaves
        `[rows, ...]` and `opened` the holder's statement of each, a tree of `Opened` leaves alike (a fresh
        row's, `entered`). Returns the outputs joined in the call's order (`joined`) and each state leaf
        written (`written`)."""
        decoding = jax.tree.map(lambda x: self.apart(x)[0], operands)
        prompted = jax.tree.map(lambda x: self.apart(x)[1], operands)
        length = self.rows + self.pieces * self.width
        live, prompt = self.apart(jnp.ones((1, length), bool) if valid is None else jnp.asarray(valid, bool))
        out, kept_rows = run(decoding, live, held)
        entering = jax.tree.map(self.entered, held, opened)
        piece_out, kept_pieces = (run if pieces is None else pieces)(prompted, prompt, entering)
        written = jax.tree.map(lambda leaf, decoded, piece: self.written(leaf, decoded, piece, live[:, 0]),
                               held, kept_rows, kept_pieces)
        return jax.tree.map(self.joined, out, piece_out), written


def admitted_rows(module: nn.Module, metadata, length: int, leaf: str) -> AdmittedRows | None:
    """A serving step's mixed call of `length` tokens as `module` reads it (`AdmittedRows`), the rows its
    cache leaf `leaf` holds, which the server opened; None for any other call (`metadata` sets no
    `admitted`)."""
    admitted = None if metadata is None else metadata.admitted
    if admitted is None:
        return None
    if not module.has_variable("cache", leaf):
        raise ValueError(f"{module.name}'s mixed call continues the rows its server opened, and its cache "
                         f"holds no {leaf!r}")
    return AdmittedRows.of(admitted, module.get_variable("cache", leaf).shape[0], length)


class DecodeCursor(nn.Module):
    """A decoder's own count of each row's real tokens, the logical cursor a model-level reader
    takes a cached call's places from (`cache_positions`), kept whatever mixer a layer runs, a
    recurrent one that keeps no cursor of its own included."""

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The cursor's leaf for `rows` rows (`cursor`)."""
        return cursor(rows)

    @nn.compact
    def __call__(self, valid, admitted: Admitted | None = None) -> jax.Array:
        """Each token's place `[B, S]` continuing its row's count, a padding slot -1; the count
        advances by the call's real tokens (`valid`). A serving step's mixed call (`admitted`) places its
        one row's tokens in their own rows and counts each row's as attention counts them
        (`mixed_positions`, `mixed_counts`)."""
        if admitted is None:
            batch, length = valid.shape
            return cache_positions(self, batch, length, valid)
        # A mixed call continues the rows its server opened, the cursor among them.
        index = self.variable("cache", CURSOR)
        positions = mixed_positions(index.value, admitted, valid)
        kept(index, mixed_counts(index.value, admitted, positions), CURSOR)
        return positions


def cached_validity(module: nn.Module, length: int) -> jax.Array:
    """Which of `module`'s `length` cache slots hold a token, `[rows, length]`:
    those before the row's cursor, which `cache_positions` fills in order.

    Derived where it is read rather than stored beside the cursor, so a
    decode step writes no `[rows, capacity]` copy of it a layer: 28 kernels
    a step on Qwen3-0.6B, 0.6% of a 32-slot serving step on an RTX 4080
    (docs/performance.md)."""
    return filled_slots(module.get_variable("cache", CURSOR), length)



def open_kv_cache(module: nn.Module, spec: KVSpec, key: jax.Array | jax.ShapeDtypeStruct, *,
                  valid=None) -> tuple[jax.Array, Append]:
    """Fixed-size K/V with a cursor and cached validity for each batch row, stored as the module states
    it (`spec`), opened where the cache holds none.

    Returns [B, S] compact slot positions of `key` `[B, S, ...]`'s tokens and a writer. Invalid tokens
    have position -1 and do not advance the cursor; a call that opens the cache writes nothing to it
    (`Opening`). The writer returns full cache arrays, including
    unused slots which the caller excludes with `cached_validity`. `spec.layout` chooses the storage
    behind the slots, dense or paged, full or quantized (`dew.nn.kv_cache`); the slots and the cursor are
    the same for all.
    """
    shards = sequence_shards()
    if shards > 1:
        raise LayoutRefused(
            f"decoding is not supported under a sequence axis of {shards}: the KV "
            "cache holds whole sequences. Generate on a mesh with sequence=1.")
    batch, length = key.shape[:2]
    if valid is None and spec.capacity is not None and length > spec.capacity:
        raise ValueError(f"{length} tokens do not fit a KV cache of {spec.capacity}.")
    store = KVStore.open(module, spec)
    positions = cache_positions(module, batch, length, valid)
    return positions, Append(store, positions)


__all__ = ["Append", "Banked", "CacheSpec", "HoldsCache", "KVCache", "KVSpec", "KVStore", "Opened", "Opening"]
