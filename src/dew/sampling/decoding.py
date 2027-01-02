"""Logit transforms and stopping criteria for the decode loop.

Three concepts extend decoding. A `LogitsTransform` is a pure callable from
the step state and `[rows, vocab]` logits to new logits. A `Stopping` is a
pure callable from the step state and the tokens just drawn to a per-row
finished flag; criteria combine with OR after every committed token. A
`Strategy` in `dew.sampling.strategies` runs the device loop.

Transforms and criteria read `StepState`, which holds the token history and
nothing about the model: no parameters and no cache. Every built-in here is a
pytree, so a configuration holding arrays crosses `jax.jit` as data instead of
entering a compilation cache key, and so do its numbers where they fix no
shape (`as_pytree`): another temperature, penalty or length runs the same
program. A plain function works as well, and `jax.tree_util.Partial` can hold
array configuration for one.

The numerical reference is Transformers 5.16.1
`generation/logits_process.py` and `generation/stopping_criteria.py`, with two
differences that follow from Dew's decode loop. Each row reads its own
unpadded history rather than the batch's padded width, and frequency and
presence penalties follow vLLM's formula
(`model_executor/layers/utils.py`), which Transformers does not implement.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import numbers
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec

from dew._distributions import wellformed
from dew._records import finite
from dew.batch import token_ids
from dew.layout import valid_order
from dew.mesh import explicit_placement, kept_axes, row_axes, spec_axes
from dew.nn import categorical
from dew.nn.scatter import DROPPED, gather_positions
from dew.nn.sharding import spec_partitions, sums_taken, with_partitions
from dew.sampling.vocabulary import (
    Referencing,
    Tokenizing,
    Vocabulary,
    matching_mode,
    vocabulary_of,
    vocabulary_pieces,
)

FILTER = -jnp.inf
"""The score a removed token keeps, as `logits_process.py`'s filter value."""


@struct.dataclass
class StepState:
    """What a transform or a criterion sees at one decode step.

    `tokens` is the fixed-capacity buffer of the prompt followed by the draw
    slots, `[rows, prompt_width + budget]`, and `valid` marks the slots that
    hold a real token. A row's history is therefore its own, whatever padding
    the prompt batch needed. `step` counts the tokens the row has committed,
    `active` marks the rows still generating, and `keys` holds one PRNG key
    per row. `budget` is the tokens each row's request may draw, `[rows]`,
    which can be fewer than the draw slots: a task scans a bucket of trips
    past it so budgets share one compiled loop, and a server's slots hold
    its whole capacity. None leaves it the draw slots.
    """

    tokens: jax.Array
    valid: jax.Array
    step: jax.Array
    active: jax.Array
    keys: jax.Array
    prompt_width: int = struct.field(pytree_node=False, default=0)
    budget: jax.Array | None = None

    @property
    def width(self) -> int:
        """Slots in the buffer, prompt plus budget."""
        return self.tokens.shape[1]

    @property
    def rows(self) -> int:
        return self.tokens.shape[0]

    def budgets(self) -> jax.Array:
        """Return the tokens each row's request may draw (`budget`), `[rows]`."""
        if self.budget is not None:
            return self.budget
        return jnp.full(self.rows, self.width - self.prompt_width, jnp.int32)

    def total(self) -> jax.Array:
        """Return the number of real tokens each row holds, prompt and generated together."""
        return jnp.sum(self.valid, axis=-1, dtype=jnp.int32)

    def history(self) -> tuple[jax.Array, jax.Array]:
        """Return each row's real tokens left-aligned, and how many there are.

        Prompts pad wherever their batch needed it, so a transform that reads
        order (n-grams, biased sequences, stop strings) needs the row's own
        tokens without holes. Padding slots hold -1, which no token id equals.
        """
        return _compact(self.tokens, self.valid)

    def prompt_history(self) -> tuple[jax.Array, jax.Array]:
        """Return the prompt region's real tokens left-aligned, and how many there are."""
        width = self.prompt_width
        return _compact(self.tokens[:, :width], self.valid[:, :width])

    def commit(self, tokens: jax.Array, drawn: jax.Array) -> StepState:
        """Return the state after the `drawn` rows append `tokens` at their next slot, `[rows]`, or each row
        those of its several it drew, in their order, `[rows, T]`."""
        tokens, drawn = tokens.reshape(self.rows, -1), drawn.reshape(self.rows, -1)
        rows, counts = jnp.arange(self.rows)[:, None], jnp.cumsum(drawn, axis=1, dtype=jnp.int32)
        slot = self.prompt_width + self.step[:, None] + counts - 1
        slot = jnp.where(drawn & (slot < self.tokens.shape[1]), slot, DROPPED)
        return dataclasses.replace(
            self,
            tokens=self.tokens.at[rows, slot].set(tokens, mode="drop"),
            valid=self.valid.at[rows, slot].set(True, mode="drop"),
            step=self.step + counts[:, -1])


def _compact(tokens: jax.Array, valid: jax.Array) -> tuple[jax.Array, jax.Array]:
    order, lengths = valid_order(valid)
    kept = jnp.arange(tokens.shape[1])[None, :] < lengths[:, None]
    return jnp.where(kept, gather_positions(tokens, order), -1), lengths


def _suffix(tokens: jax.Array, lengths: jax.Array, width: int) -> jax.Array:
    """The last `width` tokens of each left-aligned row, right aligned.

    Slots before a row's first token hold -1, so a comparison against them
    never matches a token id.
    """
    if width <= 0:
        return jnp.zeros((tokens.shape[0], 0), tokens.dtype)
    index = lengths[:, None] - width + jnp.arange(width)[None, :]
    taken = jnp.take_along_axis(tokens, jnp.clip(index, 0, tokens.shape[1] - 1), axis=-1)
    return jnp.where((index >= 0) & (index < lengths[:, None]), taken, -1)


def _windows(tokens: jax.Array, size: int) -> jax.Array:
    """Every length-`size` window of each row, `[rows, starts, size]`."""
    starts = tokens.shape[1] - size + 1
    index = jnp.arange(starts)[:, None] + jnp.arange(size)[None, :]
    return tokens[:, index]


def _present(tokens: jax.Array, valid: jax.Array, vocab: int) -> jax.Array:
    """Which vocabulary entries each row's valid tokens contain."""
    rows = jnp.arange(tokens.shape[0])[:, None]
    slots = jnp.where(valid & (tokens < vocab), tokens, DROPPED)
    return jnp.zeros((tokens.shape[0], vocab), bool).at[rows, slots].set(True, mode="drop")


def _counts(tokens: jax.Array, valid: jax.Array, vocab: int) -> jax.Array:
    """How often each vocabulary entry appears among a row's valid tokens."""
    rows = jnp.arange(tokens.shape[0])[:, None]
    slots = jnp.where(valid & (tokens < vocab), tokens, DROPPED)
    return jnp.zeros((tokens.shape[0], vocab), jnp.float32).at[rows, slots].add(1.0, mode="drop")


def id_row(name: str, value: int | Sequence[int]) -> tuple[int, ...]:
    """`value`, one token id or a sequence of them (a range, an array's row), as a tuple, read by the
    one law of token ids (`dew.batch.token_id`)."""
    row = (value,) if isinstance(value, int | np.integer) else value
    return tuple(token_ids(row if isinstance(row, np.ndarray) else tuple(row), where=name))


def positive(name: str, value: float) -> float:
    rate = finite(value, name)
    if rate <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return rate


def unit_interval(name: str, value: float) -> float:
    rate = finite(value, name)
    if not 0 <= rate <= 1:
        raise ValueError(f"{name} must be finite and between zero and one")
    return rate


def positive_size(name: str, value: object) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@runtime_checkable
class LogitsTransform(Protocol):
    """A pure rewrite of `[rows, vocab]` scores, applied before the draw."""

    def __call__(self, state: StepState, logits: jax.Array, /) -> jax.Array: ...


@runtime_checkable
class Stopping(Protocol):
    """A pure per-row finish test over the tokens a step just drew.

    A criterion that cuts a row short at a length rather than ending it, as
    `MaxNewTokens` and `MaxLength` do, is a `Truncates`: a row it finishes
    is not terminated (`Finish`)."""

    def __call__(self, state: StepState, tokens: jax.Array, /) -> jax.Array: ...


class Truncates:
    """Marks a stopping criterion that cuts a row short at a length rather than ending it."""


@struct.dataclass
class Greedy:
    """The argmax as a distribution: zero on the best token, `-inf` elsewhere.

    `Sampling(temperature=0)` compiles to this, so the draw stays the
    deterministic argmax with a behaviour log probability of exactly zero; a
    terminal Greedy lets the sampler take the argmax without building the
    point mass. Transforms before it still shape the argmax, as in greedy
    search. A row without a distribution (all removed, or NaN or `+inf`)
    passes through for the draw to refuse, rather than becoming a confident
    token.
    """

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        best = jnp.argmax(logits, axis=-1)[:, None]
        point = jnp.where(jnp.arange(logits.shape[-1])[None, :] == best, 0.0, FILTER)
        return jnp.where(wellformed(logits)[:, None], point, logits)


class _Numerical:
    """A built-in whose numbers fix no shape. `as_pytree` passes it as
    `numerical()`, its `apply` with those numbers bound as data, so another
    value runs the program the first compiled; the built-in applies alike."""

    def numerical(self) -> jax.tree_util.Partial:
        raise NotImplementedError

    def __call__(self, state: StepState, values: jax.Array) -> jax.Array:
        return self.numerical()(state, values)


@struct.dataclass
class Temperature(_Numerical):
    """Divides the logits by `value`, as `TemperatureLogitsWarper`."""

    value: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        positive("temperature", self.value)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(Temperature.apply, self.value)

    @staticmethod
    def apply(value: float, state: StepState, logits: jax.Array) -> jax.Array:
        return logits / value


def top_k_kept(scores: jax.Array, k: int) -> jax.Array:
    """`scores` over their last axis with all but the `k` highest removed (`FILTER`), every score tied at
    the cutoff kept and `k` past the axis's width keeping all, as `TopKLogitsWarper`: the one filter a
    sampler's `TopK` and a masked diffusion's reveal (`dew.diffusion.discrete.Confident`) read."""
    scores = sums_taken(scores)
    cutoff = lax.top_k(scores, min(k, scores.shape[-1]))[0][..., -1:]
    return jnp.where(scores < cutoff, FILTER, scores)


@struct.dataclass
class TopK:
    """Keeps the `k` highest scores, as `TopKLogitsWarper`."""

    k: int = struct.field(pytree_node=False, default=1)

    def __post_init__(self) -> None:
        positive_size("top_k", self.k)

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        return top_k_kept(logits, self.k)


@struct.dataclass
class TopP(_Numerical):
    """Nucleus filtering, as `TopPLogitsWarper`.

    The ascending tail holding cumulative mass at most `1 - p` is removed and
    the best token always survives.
    """

    p: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        unit_interval("top_p", self.p)

    def numerical(self) -> jax.tree_util.Partial:
        # The tail's mass is subtracted on the host, as the reference does, before it is traced.
        return jax.tree_util.Partial(TopP.apply, 1.0 - self.p)

    @staticmethod
    def apply(excluded_mass: float, state: StepState, logits: jax.Array) -> jax.Array:
        logits = sums_taken(logits)
        if _explicitly_split(logits):
            # No row's sort spans an Explicitly split vocabulary (`argsort` refuses it), nor does a scatter of
            # one lie over Explicitly split rows: its tail found where its entries lie (row 17469).
            return nucleus_kept(logits, excluded_mass)
        order = jnp.argsort(logits, axis=-1, stable=True)
        tail = nucleus_tail(jnp.take_along_axis(logits, order, axis=-1), excluded_mass)[0]
        rows = jnp.arange(logits.shape[0])[:, None]
        removed = jnp.zeros_like(tail).at[rows, order].set(tail)
        return jnp.where(removed, FILTER, logits)


def nucleus_tail(ascending: jax.Array, excluded_mass, tied: tuple[jax.Array, jax.Array] | None = None
                 ) -> tuple[jax.Array, jax.Array]:
    """Which of `ascending`'s scores (sorted ascending over the last axis) the nucleus leaves out: the tail of
    cumulative mass at most `excluded_mass`, the best score always kept, as `TopPLogitsWarper` finds it; and,
    below them, how many of `tied`'s scores it leaves out, `(count, score)` each row's `[...]` scores equal
    to one another held as their count alone (their mass that count times one's), their last kept where
    `ascending` holds none above them (every entry -inf): the one arithmetic `TopP` and the fused filter
    (`top_k_top_p_kept`) read, `TopP`'s a softmax and cumulative sum of its row as the reference's."""
    count, score = ((jnp.zeros((), jnp.int32), jnp.full((), -jnp.inf, ascending.dtype)) if tied is None
                    else (tied[0][..., None], tied[1][..., None]))
    top = jnp.maximum(jnp.max(ascending, axis=-1, keepdims=True), score)
    weights = jnp.exp(ascending - top)
    group = count * jnp.exp(score - top)
    total = group + jnp.sum(weights, axis=-1, keepdims=True)
    mass = group / total + jnp.cumsum(weights / total, axis=-1)
    tail = (mass <= excluded_mass).at[..., -1].set(False)
    # The tied scores' tail: those whose cumulative mass, each one's share of the total, is at most the bound;
    # every one where their share rounds to none, whose mass a cumulative sum of them leaves at zero.
    alone = jnp.max(ascending, axis=-1, keepdims=True) == -jnp.inf
    share = jnp.exp(score - top) / total
    shed = jnp.where(share > 0, jnp.floor(excluded_mass / jnp.where(share > 0, share, 1)), count)
    return tail, jnp.clip(shed, 0, count - alone)[..., 0].astype(jnp.int32)


def _explicitly_split(scores: jax.Array) -> bool:
    """Whether a mesh's Explicit axes split `scores` `[rows, vocab]`, by row or by vocabulary
    (`explicit_placement`)."""
    placed = explicit_placement(jax.typeof(scores))
    return placed is not None and any(each is not None for each in spec_partitions(placed.spec, 2))


def top_k_top_p_kept(scores: jax.Array, k: int, excluded_mass) -> jax.Array:
    """`scores` `[rows, vocab]` filtered as `TopK` of `k` and then `TopP` leaving out the ascending tail of
    mass at most `excluded_mass` of what `TopK` kept filter them, in float32, each kept entry its own score:
    the two's filter but where an entry's cumulative mass lies within a rounding of the bound, which the
    nucleus here sums over the kept entries alone, in their order (BIBLE 6:109). No row is sorted, as
    `TopP` sorted every entry (248K a row a decode step): the `k` highest read by `lax.top_k`, each
    vocabulary shard's own then the `k` of theirs where an Explicit axis splits the vocabulary, the scores
    tied at the cutoff counted (`psum`) and weighed as their count (`nucleus_tail`), and each entry
    filtered where it lies, a map over the axes splitting the scores: the shards' `k` candidates and their
    counts the one collective, no temporary a row's vocabulary wide but the entries' own, and rows an Auto
    axis splits (a mixed mesh's data) split over the axes a batch's rows take (`row_axes`), mapped as they
    lie and left split (row 17384: a map that held the Auto axis whole gathered its rows into each group).
    A `TopP` alone over a split vocabulary filters so, every entry a candidate (`k` the vocabulary's
    width)."""
    width = scores.shape[-1]
    return where_they_lie(scores, lambda values, vocab: _kept_rows(values, k, excluded_mass, vocab, width))


def nucleus_kept(scores: jax.Array, excluded_mass) -> jax.Array:
    """`TopP`'s filter of `scores` `[rows, vocab]` leaving out the ascending tail of mass at most
    `excluded_mass`, each entry where it lies (`where_they_lie`), in the scores' own dtype as `TopP` orders,
    weighs and returns them, and no row sorted or gathered: the tail is every entry below the last score
    whose first entry, ties by place, its mass leaves in it, and that score's lowest places as many as its
    share fits (`_nucleus_rows`). `TopP`'s filter but where an entry's cumulative mass lies within a
    rounding of the bound, which this sums by shard and then over them (BIBLE 6:109); a `TopP` alone over an
    Explicitly split vocabulary filters so (row 17469)."""
    return where_they_lie(scores, lambda values, vocab: _nucleus_rows(values, excluded_mass, vocab))


def where_they_lie(scores: jax.Array, filtered, *beside: jax.Array, few: bool = False):
    """`filtered(values, vocab, *beside)` of `scores` `[rows, vocab]` as they lie: a map over the Explicit
    axes splitting them, `vocab` those splitting the vocabulary (None: a shard holds the whole of it), and
    rows an Auto axis splits (a mixed mesh's data) split over the axes a batch's rows take (`row_axes`),
    mapped as they lie and left split (row 17384: a map that held the Auto axis whole gathered its rows into
    each group). `beside` are arrays `[rows, n]` that go with the rows, each row's whole in every shard, as
    what comes back is where `filtered` gives a `few` columns a row, else split as the scores."""
    scores = sums_taken(scores)
    placed = explicit_placement(jax.typeof(scores))
    rows, vocab = spec_partitions(placed.spec, 2)[:2] if placed is not None else (None, None)
    if placed is not None and rows is None:
        automatic = set(placed.mesh.axis_names) - set(placed.mesh.explicit_axes)
        taken = row_axes(scores.shape[0], mesh=placed.mesh)
        kept = [axis for axis in taken if axis in automatic]
        rows = tuple(kept) if kept else None
    if placed is None or (rows is None and vocab is None):
        return filtered(scores, None, *beside)
    split, whole = (with_partitions(placed.spec, (rows, columns)) for columns in (vocab, None))
    axes = frozenset(spec_axes(split)) | split.reduced
    # A map takes an array only where its Explicit axes lie as its spec says.
    along = PartitionSpec(rows, None)
    lies = NamedSharding(placed.mesh, kept_axes(along, set(placed.mesh.explicit_axes).__contains__))
    beside = tuple(jax.sharding.reshard(each, lies) for each in beside)
    return jax.shard_map(lambda values, *beside: filtered(values, vocab, *beside), mesh=placed.mesh,
                         in_specs=(split, *(along for _ in beside)), out_specs=whole if few else split,
                         axis_names=axes, check_vma=False)(scores, *beside)


_PIVOT_BITS = 4
"""The bits of a score's order one pass of `_nucleus_rows` settles: `2 ** 4 - 1` orders weighed at once, in
one read of the vocabulary and one sum over its shards, whose compares an entry stays under that read (row
17592: a halving read the vocabulary and summed over its shards a bit at a time, 33 times a float32 row)."""


def _nucleus_rows(values: jax.Array, excluded_mass, vocab) -> jax.Array:
    """`nucleus_kept` of the rows `values` `[rows, w]`, the vocabulary's entries a shard holds over the axes
    `vocab` names (None: the whole vocabulary). In ascending order, ties by place, an entry's mass is that
    of every score below its own and of its tied entries up to it, each one's share `exp(x - top) / total`:
    the first entry of a score `t` lies in the tail where `below(t) + share(t) <= excluded`, which rises
    with `t`, so the last score present at or below the largest `t` it holds for, found by cutting the
    scores' order (their bits, `_ordered`) at `2 ** _PIVOT_BITS - 1` orders a pass (one sum over the
    vocabulary a pass), bounds the tail: every score below it out, and of its own the lowest places its
    share fits, never the row's last entry (as `nucleus_tail` keeps it). A row whose total is no number (a
    NaN, an infinity) leaves out nothing, as `TopP`'s mass of NaN does."""
    def summed(rows: jax.Array) -> jax.Array:
        return rows if vocab is None else lax.psum(rows, vocab)

    def most(rows: jax.Array) -> jax.Array:
        return rows if vocab is None else lax.pmax(rows, vocab)

    top = most(jnp.max(values, axis=1, keepdims=True))
    weights = jnp.exp(values - top)
    total = summed(jnp.sum(weights, axis=1, keepdims=True))
    shares = weights / total

    def below(scores: jax.Array) -> jax.Array:
        """Each row's mass below each of its `scores` `[rows, n]`, in one read of its entries, each score's
        sum over the entries' own, minor, dimension (`[rows, n, w]`), a reduction a GPU's runs along it."""
        under = values[:, None, :] < scores[:, :, None]
        return summed(jnp.sum(jnp.where(under, shares[:, None, :], 0), axis=-1))

    pivots = 2 ** _PIVOT_BITS

    def cut(_, bounds):
        # The largest order in (low, high] the tail reaches, `low` one it does (or none, below the row's),
        # still where they meet: the span cut at `pivots - 1` orders, the `j`th past `low` by
        # `ceil(span * j / pivots)` (in whole parts, so no product of the span overflows), the tail reaching
        # a prefix of them, between the last it reaches and the first it does not.
        low, high = bounds
        span, parts = high - low, jnp.arange(1, pivots, dtype=low.dtype)
        keys = low + span // pivots * parts + (span % pivots * parts + pivots - 1) // pivots
        scores = _ordered(keys, values.dtype, back=True)
        reached = (below(scores) + jnp.exp(scores - top) / total <= excluded_mass) & (span > 0)
        taken = jnp.sum(reached, axis=1, keepdims=True, dtype=jnp.int32)
        edges = jnp.concatenate([low, keys, high + 1], axis=1)
        return (jnp.take_along_axis(edges, taken, axis=1),
                jnp.where(span > 0, jnp.take_along_axis(edges, taken + 1, axis=1) - 1, high))

    lowest = -most(jnp.max(-values, axis=1, keepdims=True))
    orders = (_ordered(lowest, values.dtype) - 1, _ordered(top, values.dtype))
    # Each pass leaves at most `ceil(span / pivots) - 1` of its span, no more than its `pivots`th, and the
    # span starts below `2 ** bits` (a number's lowest order is past -inf's, past zero), so a pass for each
    # `_PIVOT_BITS` of the order's bits leaves none: 8 a float32 row.
    passes = -(-8 * jnp.dtype(values.dtype).itemsize // _PIVOT_BITS)
    low, _ = lax.fori_loop(0, passes, cut, orders)
    bound = _ordered(low, values.dtype, back=True)
    score = most(jnp.max(jnp.where(values <= bound, values, -jnp.inf), axis=1, keepdims=True))
    tied = values == score
    count = summed(jnp.sum(tied, axis=1, keepdims=True, dtype=jnp.int32))
    share = jnp.exp(score - top) / total
    # How many of them the share fits, taken to their count as integers (a low precision's float of the count
    # would round the last one's place away), the row's last entry kept.
    room = jnp.floor((excluded_mass - below(score)) / jnp.where(share > 0, share, 1)).astype(jnp.float32)
    fits = jnp.where((share > 0) & (room < count), jnp.maximum(room, 0).astype(jnp.int32), count)
    shed = jnp.minimum(fits, count - (score == top))
    present = summed(jnp.sum(values <= bound, axis=1, keepdims=True, dtype=jnp.int32)) > 0
    tail = (values < score) | (tied & (_tied_before(tied, vocab) < shed))
    return jnp.where(tail & present & ~jnp.isnan(total), FILTER, values)


def _ordered(values: jax.Array, dtype, *, back: bool = False) -> jax.Array:
    """Floats of `dtype` as unsigned integers in their order (`-inf` lowest), widened to 32 bits at least,
    or, `back`, such integers as the floats they order: the bits with the sign's flipped where it is clear,
    every bit where it is set."""
    width = 8 * jnp.dtype(dtype).itemsize
    unsigned, held = jnp.dtype(f"uint{width}"), jnp.dtype(f"uint{max(width, 32)}")
    sign = unsigned.type(1 << (width - 1))
    if back:
        bits = values.astype(unsigned)
        return lax.bitcast_convert_type(jnp.where((bits & sign) != 0, bits ^ sign, ~bits), dtype)
    bits = lax.bitcast_convert_type(values, unsigned)
    return jnp.where((bits & sign) != 0, ~bits, bits | sign).astype(held)


def _tied_before(tied: jax.Array, vocab) -> jax.Array:
    """Each of `tied`'s entries' rank among its row's tied, by place: its rank in its shard after the tied the
    shards before it hold, over the axes `vocab` names (one gather of each shard's count)."""
    before = jnp.cumsum(tied, axis=1, dtype=jnp.int32) - tied
    if vocab is not None:
        counts = lax.all_gather(jnp.sum(tied, axis=1, dtype=jnp.int32), vocab, axis=1)
        earlier = jnp.arange(counts.shape[1])[None, :] < lax.axis_index(vocab)
        before = before + jnp.sum(jnp.where(earlier, counts, 0), axis=1, keepdims=True)
    return before


def highest(values: jax.Array, k: int, vocab, width: int) -> tuple[jax.Array, jax.Array]:
    """The `k` highest of each row of a vocabulary of `width` entries, descending, a tied score's lowest place
    first (`lax.top_k`'s order), and their places: of the entries `values` `[rows, w]` a shard holds over the
    axes `vocab` names (None: the whole vocabulary), each shard's own `k` gathered in the shards' order and
    the vocabulary's `k` of them."""
    top, at = lax.top_k(values, min(k, values.shape[-1]))
    if vocab is None:
        return top, at
    at = at + lax.axis_index(vocab) * values.shape[-1]
    top, at = (lax.all_gather(each, vocab, axis=1, tiled=True) for each in (top, at))
    top, chosen = lax.top_k(top, min(k, width))
    return top, jnp.take_along_axis(at, chosen, axis=1)


def in_shard(places: jax.Array, vocab, width: int) -> jax.Array:
    """Where a vocabulary's `places` lie among the `width` entries a shard holds of it over the axes `vocab`
    names (None: the whole vocabulary), `DROPPED` for another shard's."""
    if vocab is not None:
        places = places - lax.axis_index(vocab) * width
    return jnp.where((places >= 0) & (places < width), places, DROPPED)


def _kept_rows(values: jax.Array, k: int, excluded_mass, vocab, width: int) -> jax.Array:
    """`top_k_top_p_kept` of the rows `values` `[rows, w]`, the vocabulary's entries a shard holds over the
    axes `vocab` names (None: the whole vocabulary, `width` entries)."""
    offset = 0 if vocab is None else lax.axis_index(vocab) * values.shape[-1]
    top, at = highest(values, k, vocab, width)

    def over_vocabulary(rows: jax.Array) -> jax.Array:
        # A count a row's shards each hold of their own entries, summed over the vocabulary.
        return rows if vocab is None else lax.psum(rows, vocab)

    # Kept as `TopK` keeps them, every score not below the cutoff in the scores' own dtype, an unordered one
    # (NaN) among them as its comparison keeps it; weighed as `TopP` weighs them in float32, where a score
    # above the cutoff may round to it and lie among the tied by its place.
    kept = ~(values < top[:, -1:])
    wide, cutoff = values.astype(jnp.float32), top[:, -1:].astype(jnp.float32)
    tied = kept & (wide == cutoff)
    ties = over_vocabulary(jnp.sum(tied, axis=1, dtype=jnp.int32))
    # A row keeping a score no order places (NaN, an infinity) is a row whose nucleus `TopP` finds none of,
    # its mass undefined: it leaves out nothing of it, the score kept for a later transform to repair (row
    # 17288's review).
    unordered = over_vocabulary(jnp.sum(kept & ~(wide < jnp.inf), axis=1, dtype=jnp.int32)) > 0
    # Scores the cast rounds onto the cutoff from above, which `lax.top_k` ranked in their own dtype, not by
    # their places: the tied entries' places then rank them (`by_place`, row 17288's review). A score
    # float32 holds exactly (bf16's, fp16's, its own) rounds onto none.
    coalesced = (over_vocabulary(jnp.sum(tied & (values > top[:, -1:]), axis=1, dtype=jnp.int32)) > 0
                 if jnp.dtype(values.dtype).itemsize > 4 else jnp.zeros(values.shape[0], bool))
    lifted = top.astype(jnp.float32)
    keys = jnp.where(lifted > cutoff, lifted, -jnp.inf)
    ascending, order = lax.sort((keys, at), dimension=1, num_keys=2)
    tail, shed = nucleus_tail(ascending, excluded_mass, (ties, cutoff[:, 0]))
    tail, shed = tail & ~unordered[:, None], jnp.where(unordered, 0, shed)
    # Back to the entries, each compared where it lies with the row's last one left out, no mask a shard
    # wide scattered (row 17468): above the cutoff, every entry the candidates' order, by score then place,
    # puts at or before the last the tail leaves out of them; the tied (`ascending`'s first `held`, by place),
    # the `shed` of the lowest places.
    rows, places = jnp.arange(values.shape[0]), offset + jnp.arange(values.shape[-1])[None, :]
    held = jnp.sum(ascending == -jnp.inf, axis=1, dtype=jnp.int32)
    cut = held + jnp.sum(tail & (ascending > -jnp.inf), axis=1, dtype=jnp.int32)
    score, place = (each[rows, jnp.maximum(cut - 1, 0)][:, None] for each in (ascending, order))
    above = (cut > held)[:, None] & (wide > cutoff) & ((wide < score) | ((wide == score) & (places <= place)))

    def among_candidates() -> jax.Array:
        # Every tied score left out is a candidate (`lax.top_k` takes the lowest places first): the first.
        last = order[rows, jnp.maximum(shed - 1, 0)][:, None]
        return tied & (shed > 0)[:, None] & (places <= last)

    def by_place() -> jax.Array:
        # The `shed` tied scores of the lowest places, by each one's rank among the row's tied, in one pass
        # (row 17387: a search halving the places ran a scan of the vocabulary and a collective a step).
        return tied & (_tied_before(tied, vocab) < shed[:, None])

    dropped = lax.cond(jnp.any(shed > held) | jnp.any(coalesced), by_place, among_candidates)
    return jnp.where(~kept | dropped | above, FILTER, wide)


def _by_scores(transform: LogitsTransform) -> bool:
    """Whether `transform` is a built-in that reads a row's scores alone (`BY_SCORES`), as it is or as
    `as_pytree` binds it."""
    if isinstance(transform, jax.tree_util.Partial):
        return any(transform.func is each.apply for each in BY_SCORES)
    return type(transform) in BY_SCORES


def _nucleus(transform) -> float | jax.Array | None:
    """The mass the tail `transform` leaves out holds at most, where it is the built-in `TopP` (as `as_pytree`
    binds one, `TopP.numerical`, or as it is), else None: a subclass filters as its own call does."""
    if type(transform) is TopP:
        transform = transform.numerical()
    if isinstance(transform, jax.tree_util.Partial) and transform.func is TopP.apply:
        return transform.args[0]
    return None


@struct.dataclass
class MinP(_Numerical):
    """Relative filtering at `p` times the top probability, as `MinPLogitsWarper`."""

    p: float = struct.field(pytree_node=False, default=0.0)

    def __post_init__(self) -> None:
        unit_interval("min_p", self.p)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(MinP.apply, self.p)

    @staticmethod
    def apply(p: float, state: StepState, logits: jax.Array) -> jax.Array:
        probabilities = jax.nn.softmax(logits)
        cutoff = jnp.max(probabilities, axis=-1, keepdims=True) * p
        return jnp.where(probabilities < cutoff, FILTER, logits)


@struct.dataclass
class Typical(_Numerical):
    """Locally typical filtering, as `TypicalLogitsWarper`."""

    mass: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        unit_interval("typical_p", self.mass)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(Typical.apply, self.mass)

    @staticmethod
    def apply(mass: float, state: StepState, logits: jax.Array) -> jax.Array:
        def filtered(values: jax.Array, vocab) -> jax.Array:
            if vocab is None:
                return Typical.kept(mass, values)
            # Its order is of each score's distance from its row's entropy: the row whole, then the shard's.
            row = lax.all_gather(values, vocab, axis=1, tiled=True)
            return lax.dynamic_slice_in_dim(Typical.kept(mass, row), lax.axis_index(vocab) * values.shape[-1],
                                            values.shape[-1], axis=1)

        return where_they_lie(logits, filtered)

    @staticmethod
    def kept(mass: float, logits: jax.Array) -> jax.Array:
        """`logits` `[rows, vocab]`, whole rows, filtered."""
        normalized = jax.nn.log_softmax(logits)
        entropy = categorical.entropy(logits)[..., None]
        shifted = jnp.abs(-normalized - entropy)
        order = jnp.argsort(shifted, axis=-1, stable=True)
        sorted_shift = jnp.take_along_axis(shifted, order, axis=-1)
        cumulative = jnp.cumsum(jax.nn.softmax(jnp.take_along_axis(logits, order, axis=-1)), axis=-1)
        last = jnp.clip(jnp.sum(cumulative < mass, axis=-1), 0, logits.shape[-1] - 1)
        removed = sorted_shift > jnp.take_along_axis(sorted_shift, last[:, None], axis=-1)
        removed = removed.at[:, 0].set(False)
        rows = jnp.arange(logits.shape[0])[:, None]
        scattered = jnp.zeros_like(removed).at[rows, order].set(removed)
        return jnp.where(scattered, FILTER, logits)


@struct.dataclass
class EpsilonCutoff(_Numerical):
    """Removes tokens below an absolute probability, as `EpsilonLogitsWarper`."""

    epsilon: float = struct.field(pytree_node=False, default=0.0)

    def __post_init__(self) -> None:
        unit_interval("epsilon_cutoff", self.epsilon)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(EpsilonCutoff.apply, self.epsilon)

    @staticmethod
    def apply(epsilon: float, state: StepState, logits: jax.Array) -> jax.Array:
        best = jnp.max(logits, axis=-1, keepdims=True)
        removed = (jax.nn.softmax(logits) < epsilon) & (logits < best)
        return jnp.where(removed, FILTER, logits)


@struct.dataclass
class EtaCutoff(_Numerical):
    """Entropy-scaled cutoff, as `EtaLogitsWarper`, which takes the square
    root of its float32 epsilon on the device."""

    epsilon: float = struct.field(pytree_node=False, default=0.0)

    def __post_init__(self) -> None:
        unit_interval("eta_cutoff", self.epsilon)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(EtaCutoff.apply, self.epsilon)

    @staticmethod
    def apply(epsilon: float, state: StepState, logits: jax.Array) -> jax.Array:
        probabilities = jnp.exp(jax.nn.log_softmax(logits))
        entropy = categorical.entropy(logits)
        cutoff = jnp.asarray(epsilon, jnp.float32)
        eta = jnp.minimum(cutoff, jnp.sqrt(cutoff) * jnp.exp(-entropy))[:, None]
        best = jnp.max(logits, axis=-1, keepdims=True)
        return jnp.where((probabilities < eta) & (logits < best), FILTER, logits)


@struct.dataclass
class TopH(_Numerical):
    """Entropy-budget filtering, as `TopHLogitsWarper`.

    Tokens enter in probability order while the cumulative entropy of the
    truncated head stays within `fraction` of its total entropy, and the best
    token always enters, out of the reference's fixed head of 100.

    The two entropies are computed the way the reference computes them, and
    they are not the same expression. The budget is
    `torch.distributions.Categorical.entropy`, which clamps the log
    probabilities to the dtype's minimum so a removed token contributes
    nothing. The running sum is the reference's own `-p * log(p)`, whose
    removed tokens are NaN, and a NaN ends the selection because every
    comparison against it is false. Substituting one for the other keeps a
    token the reference drops.
    """

    fraction: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        if unit_interval("top_h", self.fraction) <= 0:
            raise ValueError("top_h must be finite and above zero up to one")

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(TopH.apply, self.fraction)

    @staticmethod
    def apply(fraction: float, state: StepState, logits: jax.Array) -> jax.Array:
        def filtered(values: jax.Array, vocab) -> jax.Array:
            head, index = highest(values, 100, vocab, logits.shape[-1])
            normalized = head - jax.scipy.special.logsumexp(head, axis=-1, keepdims=True)
            probabilities = jax.nn.softmax(normalized)
            budget = -jnp.sum(jnp.maximum(normalized, jnp.finfo(head.dtype).min) * probabilities,
                              axis=-1, keepdims=True) * fraction
            selected = jnp.cumsum(-probabilities * jnp.log(probabilities), axis=-1) <= budget
            selected = selected.at[:, 0].set(True)
            rows, slots = jnp.arange(values.shape[0])[:, None], in_shard(index, vocab, values.shape[-1])
            keep = jnp.zeros(values.shape, bool).at[rows, slots].set(selected, mode="drop")
            return jnp.where(keep, values, FILTER)

        return where_they_lie(logits, filtered)


@struct.dataclass
class Renormalize:
    """Replaces scores by their log softmax, as `LogitNormalization`."""

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        return jax.nn.log_softmax(logits)


@struct.dataclass
class RemoveInvalidValues:
    """Maps NaN to zero and infinities to the float range, as `InfNanRemoveLogitsProcessor`.

    Nothing else in the chain repairs a broken distribution; an undefined
    draw raises instead. Add this transform if you want one sanitized.
    """

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        return jnp.nan_to_num(logits, nan=0.0)


@struct.dataclass
class RepetitionPenalty(_Numerical):
    """Divides the positive scores of seen tokens by the penalty and multiplies negative ones.

    The history is the row's valid prompt and drawn tokens, as
    `RepetitionPenaltyLogitsProcessor` reads the whole `input_ids`.
    """

    penalty: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        positive("repetition_penalty", self.penalty)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(RepetitionPenalty.apply, self.penalty)

    @staticmethod
    def apply(penalty: float, state: StepState, logits: jax.Array) -> jax.Array:
        seen = _present(state.tokens, state.valid, logits.shape[-1])
        return jnp.where(seen, _scaled(logits, penalty), logits)


@struct.dataclass
class PromptRepetitionPenalty(_Numerical):
    """Raises the scores of prompt tokens, as `EncoderRepetitionPenaltyLogitsProcessor`.

    The reference inverts its argument, so a penalty above one rewards
    repeating the prompt. A decoder-only prompt is the encoder input here.
    """

    penalty: float = struct.field(pytree_node=False, default=1.0)

    def __post_init__(self) -> None:
        positive("encoder_repetition_penalty", self.penalty)

    def numerical(self) -> jax.tree_util.Partial:
        # The reference's inversion, on the host.
        return jax.tree_util.Partial(PromptRepetitionPenalty.apply, 1.0 / self.penalty)

    @staticmethod
    def apply(inverted: float, state: StepState, logits: jax.Array) -> jax.Array:
        width = state.prompt_width
        seen = _present(state.tokens[:, :width], state.valid[:, :width], logits.shape[-1])
        return jnp.where(seen, _scaled(logits, inverted), logits)


def _scaled(logits: jax.Array, penalty: float) -> jax.Array:
    # The division the reference takes, rounded once: XLA folds a division by a constant into a product with
    # its rounded reciprocal (JAX 0.12.1's XLA:CPU, / (1/1.5) as x 1.5), so the divisor is held as a value.
    divisor = lax.optimization_barrier(jnp.asarray(penalty, logits.dtype))
    return jnp.where(logits < 0, logits * penalty, logits / divisor)


@struct.dataclass
class FrequencyPenalty(_Numerical):
    """Subtracts `penalty` times each token's count among the drawn tokens.

    This is vLLM's formula, `logits -= frequency_penalties * output_bin_counts`
    (`model_executor/layers/utils.py`), which is also OpenAI's
    `frequency_penalty`. It counts generated tokens only, not the prompt.
    """

    penalty: float = struct.field(pytree_node=False, default=0.0)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(FrequencyPenalty.apply, self.penalty)

    @staticmethod
    def apply(penalty: float, state: StepState, logits: jax.Array) -> jax.Array:
        width = state.prompt_width
        counts = _counts(state.tokens[:, width:], state.valid[:, width:], logits.shape[-1])
        return logits - penalty * counts


@struct.dataclass
class PresencePenalty(_Numerical):
    """Subtracts `penalty` from every token already drawn.

    This is vLLM's `logits -= presence_penalties * output_mask`, which is also
    OpenAI's `presence_penalty`. It reads generated tokens only, not the prompt.
    """

    penalty: float = struct.field(pytree_node=False, default=0.0)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(PresencePenalty.apply, self.penalty)

    @staticmethod
    def apply(penalty: float, state: StepState, logits: jax.Array) -> jax.Array:
        width = state.prompt_width
        seen = _present(state.tokens[:, width:], state.valid[:, width:], logits.shape[-1])
        return logits - penalty * seen.astype(logits.dtype)


@struct.dataclass
class NoRepeatNGram:
    """Bans tokens that would repeat an n-gram of the row's own history.

    This is the tensorised form of `NoRepeatNGramLogitsProcessor`: the current
    suffix is matched against every window, and a matching window bans the
    token that followed it. The window starting at the suffix itself needs one token more
    than the row has, so a suffix never bans its own successor.
    """

    size: int = struct.field(pytree_node=False, default=0)

    def __post_init__(self) -> None:
        positive_size("no_repeat_ngram_size", self.size)

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        tokens, lengths = state.history()
        return _ngram_ban(logits, tokens, lengths, _suffix(tokens, lengths, self.size - 1),
                          lengths, self.size)


@struct.dataclass
class PromptNoRepeatNGram:
    """Bans tokens that would repeat an n-gram of the prompt.

    `EncoderNoRepeatNGramLogitsProcessor` builds its table from the encoder
    input and matches it against the decoder's suffix. The prompt is the
    encoder input of a decoder-only model.
    """

    size: int = struct.field(pytree_node=False, default=0)

    def __post_init__(self) -> None:
        positive_size("encoder_no_repeat_ngram_size", self.size)

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        tokens, lengths = state.history()
        prompt, prompt_lengths = state.prompt_history()
        return _ngram_ban(logits, prompt, prompt_lengths, _suffix(tokens, lengths, self.size - 1),
                          lengths, self.size)


def _ngram_ban(logits: jax.Array, table: jax.Array, table_lengths: jax.Array,
               prefix: jax.Array, lengths: jax.Array, size: int) -> jax.Array:
    """Ban the successor of every `table` window whose start matches `prefix`."""
    windows = _windows(table, size)
    starts = jnp.arange(windows.shape[1])[None, :]
    inside = starts <= (table_lengths[:, None] - size)
    matched = jnp.all(windows[..., :-1] == prefix[:, None, :], axis=-1) & inside
    matched = matched & (lengths >= size - 1)[:, None]
    rows = jnp.arange(logits.shape[0])[:, None]
    slots = jnp.where(matched & (windows[..., -1] < logits.shape[-1]), windows[..., -1], DROPPED)
    banned = jnp.zeros(logits.shape, bool).at[rows, slots].set(True, mode="drop")
    return jnp.where(banned, FILTER, logits)


@struct.dataclass
class SequenceBias:
    """Adds a bias to the token that would complete each biased sequence.

    This is `SequenceBiasLogitsProcessor` as a table: `sequences` is `[count, width]`
    right-aligned token ids, `lengths` their real lengths and `bias` the value
    added to the last id when the row's suffix matches the preceding ones. A
    sequence longer than the row's history is skipped, as the reference skips
    one longer than the context.
    """

    sequences: jax.Array
    lengths: jax.Array
    bias: jax.Array

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        tokens, lengths = state.history()
        width = self.sequences.shape[1]
        prefix = self.sequences[:, :-1]
        needed = self.lengths - 1
        held = jnp.arange(width - 1)[None, :] >= (width - 1 - needed[:, None])
        suffix = _suffix(tokens, lengths, width - 1)
        matched = jnp.all((suffix[:, None, :] == prefix[None, :, :]) | ~held[None, :, :], axis=-1)
        matched = matched & (self.lengths[None, :] <= lengths[:, None])
        added = jnp.where(matched, self.bias[None, :], 0.0)
        rows = jnp.arange(logits.shape[0])[:, None]
        last = jnp.broadcast_to(self.sequences[None, :, -1], added.shape)
        last = jnp.where(last < logits.shape[-1], last, DROPPED)
        return logits + jnp.zeros(logits.shape, jnp.float32).at[rows, last].add(added, mode="drop")


def sequence_bias(entries: Sequence[tuple[Sequence[int], float]]) -> SequenceBias:
    """A `SequenceBias` table from `(token ids, bias)` pairs."""
    pairs = [(tuple(ids), float(value)) for ids, value in entries]
    for ids, _ in pairs:
        id_row("sequence_bias", ids)
    width = max((len(ids) for ids, _ in pairs), default=1)
    table = np.zeros((len(pairs), width), np.int32)
    for row, (ids, _) in enumerate(pairs):
        table[row, width - len(ids):] = ids
    return SequenceBias(jnp.asarray(table),
                        jnp.asarray([len(ids) for ids, _ in pairs], jnp.int32),
                        jnp.asarray([value for _, value in pairs], jnp.float32))


def bad_words(ids: Sequence[Sequence[int]], eos_token_ids: int | Sequence[int] | None = None) -> SequenceBias:
    """A `-inf` `SequenceBias` over forbidden sequences, as `NoBadWordsLogitsProcessor`.

    Single-token sequences that name an EOS id are dropped, as the reference
    drops them, so banning bad words cannot ban termination.
    """
    stops = () if eos_token_ids is None else id_row("eos_token_ids", eos_token_ids)
    kept = [tuple(word) for word in ids if not (len(word) == 1 and word[0] in stops)]
    return sequence_bias([(word, -math.inf) for word in kept])


@struct.dataclass
class SuppressTokens:
    """Removes a fixed set of tokens, as `SuppressTokensLogitsProcessor`."""

    tokens: jax.Array

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        return jnp.where(_membership(self.tokens, logits.shape[-1]), FILTER, logits)


@struct.dataclass
class BeginSuppressTokens(_Numerical):
    """Removes tokens at one generated position, as `SuppressTokensAtBeginLogitsProcessor`.

    The reference suppresses the first drawn token, or the one after it where
    `forced_bos` (`ForcedBOS`) forces the first: transformers moves the begin
    index past the forced token only for a one-token prompt
    (generation/utils.py:1278-1282, 5.16.1), the rows where `ForcedBOS` fires.
    Each row decides by its own prompt, so rows of mixed prompt lengths
    suppress each at its own position.
    """

    tokens: jax.Array
    forced_bos: bool = struct.field(pytree_node=False, default=False)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(BeginSuppressTokens.apply, self.tokens, self.forced_bos)

    @staticmethod
    def apply(tokens: jax.Array, forced_bos: bool, state: StepState, logits: jax.Array) -> jax.Array:
        # A row's prompt is its real tokens less the ones it has drawn.
        offset = (forced_bos & (state.total() - state.step == 1)).astype(state.step.dtype)
        removed = _membership(tokens, logits.shape[-1])[None, :] & (state.step == offset)[:, None]
        return jnp.where(removed, FILTER, logits)


def _membership(tokens: jax.Array, vocab: int) -> jax.Array:
    return jnp.zeros(vocab, bool).at[tokens].set(True, mode="drop")


@struct.dataclass
class ForcedBOS(_Numerical):
    """Forces one token as the first of the whole sequence, as `ForcedBOSTokenLogitsProcessor`."""

    token: int = struct.field(pytree_node=False, default=0)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(ForcedBOS.apply, self.token)

    @staticmethod
    def apply(token: int, state: StepState, logits: jax.Array) -> jax.Array:
        return _forced(logits, token, state.total() == 1)


@struct.dataclass
class ForcedEOS(_Numerical):
    """Forces EOS one step before the end, as `ForcedEOSTokenLogitsProcessor`.

    `eos` may name several ids, all of which the forced step allows, as the
    reference allows every id its tensor holds. `max_length` counts prompt and
    generated tokens together. Left as None, the end is the request's own
    token budget (`StepState.budgets`), so a caller that changes the budget
    per call forces EOS at the new end rather than at a length the task was
    built with, and a loop that scans past the budget forces it inside it.
    """

    eos: jax.Array = struct.field(default_factory=lambda: jnp.zeros((0,), jnp.int32))
    max_length: int | None = struct.field(pytree_node=False, default=None)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(ForcedEOS.apply, self.eos, self.max_length)

    @staticmethod
    def apply(eos: jax.Array, max_length: int | None, state: StepState, logits: jax.Array) -> jax.Array:
        rows = (state.step == state.budgets() - 1 if max_length is None
                else state.total() == max_length - 1)
        only = jnp.where(_membership(eos, logits.shape[-1])[None, :], 0.0, FILTER)
        return jnp.where(rows[:, None], only, logits)


def _forced(logits: jax.Array, token: int, rows: jax.Array) -> jax.Array:
    only = jnp.where(jnp.arange(logits.shape[-1])[None, :] == token, 0.0, FILTER)
    return jnp.where(rows[:, None], only, logits)


@struct.dataclass
class MinLength(_Numerical):
    """Suppresses EOS until the whole sequence reaches `length`, as `MinLengthLogitsProcessor`."""

    length: int = struct.field(pytree_node=False, default=0)
    eos: jax.Array = struct.field(default_factory=lambda: jnp.zeros((0,), jnp.int32))

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(MinLength.apply, self.length, self.eos)

    @staticmethod
    def apply(length: int, eos: jax.Array, state: StepState, logits: jax.Array) -> jax.Array:
        return _suppress_eos(logits, eos, state.total() < length)


@struct.dataclass
class MinNewTokens(_Numerical):
    """Suppresses EOS until `count` tokens are drawn, as `MinNewTokensLengthLogitsProcessor`."""

    count: int = struct.field(pytree_node=False, default=0)
    eos: jax.Array = struct.field(default_factory=lambda: jnp.zeros((0,), jnp.int32))

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(MinNewTokens.apply, self.count, self.eos)

    @staticmethod
    def apply(count: int, eos: jax.Array, state: StepState, logits: jax.Array) -> jax.Array:
        return _suppress_eos(logits, eos, state.step < count)


def _suppress_eos(logits: jax.Array, eos: jax.Array, rows: jax.Array) -> jax.Array:
    return jnp.where(rows[:, None] & _membership(eos, logits.shape[-1])[None, :], FILTER, logits)


@struct.dataclass
class ExponentialDecayLengthPenalty(_Numerical):
    """Raises the EOS score after `start` drawn tokens, as `ExponentialDecayLengthPenalty`.

    The reference measures from `start_index + prompt_width`, which is the
    generated count used here, and adds `|score| * (factor ** index - 1)` so a
    negative score also rises. A removed EOS (-inf, a grammar's mask) stays
    removed.
    """

    start: int = struct.field(pytree_node=False, default=0)
    factor: float = struct.field(pytree_node=False, default=1.0)
    eos: jax.Array = struct.field(default_factory=lambda: jnp.zeros((0,), jnp.int32))

    def __post_init__(self) -> None:
        positive("exponential_decay_length_penalty factor", self.factor)

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(ExponentialDecayLengthPenalty.apply, self.start, self.factor, self.eos)

    @staticmethod
    def apply(start: int, factor: float, eos: jax.Array, state: StepState, logits: jax.Array) -> jax.Array:
        index = jnp.maximum(state.step - start, 0)
        growth = jnp.where(state.step > start, factor ** index.astype(jnp.float32) - 1.0, 0.0)
        selected = _membership(eos, logits.shape[-1])[None, :]
        return logits + jnp.where(selected & jnp.isfinite(logits), jnp.abs(logits) * growth[:, None], 0.0)


@struct.dataclass
class EndOfSequence:
    """Finishes a row that drew one of the EOS ids, as `EosTokenCriteria`."""

    eos: jax.Array

    def __call__(self, state: StepState, tokens: jax.Array) -> jax.Array:
        return jnp.isin(tokens, self.eos)


@struct.dataclass
class MaxNewTokens(_Numerical, Truncates):
    """Finishes a row once it has drawn `count` tokens, which truncates it."""

    count: int = struct.field(pytree_node=False, default=0)

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count < 0:
            raise ValueError("max new tokens must be a non-negative integer")

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(MaxNewTokens.apply, self.count)

    @staticmethod
    def apply(count: int, state: StepState, tokens: jax.Array) -> jax.Array:
        return state.step >= count


@struct.dataclass
class MaxLength(_Numerical, Truncates):
    """Finishes a row once prompt and generated tokens reach `length`, as `MaxLengthCriteria`, which
    truncates it."""

    length: int = struct.field(pytree_node=False, default=0)

    def __post_init__(self) -> None:
        if type(self.length) is not int or self.length < 0:
            raise ValueError("max length must be a non-negative integer")

    def numerical(self) -> jax.tree_util.Partial:
        return jax.tree_util.Partial(MaxLength.apply, self.length)

    @staticmethod
    def apply(length: int, state: StepState, tokens: jax.Array) -> jax.Array:
        return state.total() >= length


@dataclasses.dataclass(frozen=True)
class _StopLayout:
    """A stop-string table's row (`_stop_string_tables`, `StopStrings`): for each of its `strings`, the
    `positions` places a token's piece can sit inside it; then for each, the `ends` lengths of its end the
    piece's start can cover; then the piece's own length. Its writer and its reader both read it."""

    strings: int
    positions: int
    ends: int

    @property
    def width(self) -> int:
        return self.strings * (self.positions + self.ends) + 1

    @property
    def inside(self) -> slice:
        """Every string's places, string by string."""
        return slice(0, self.strings * self.positions)

    @property
    def ending(self) -> slice:
        """Every string's end lengths, string by string."""
        return slice(self.strings * self.positions, self.strings * (self.positions + self.ends))

    LENGTH = -1
    """The piece's own length's column."""

    def inside_of(self, order: int) -> int:
        """Where string `order`'s places start."""
        return self.positions * order

    def ending_of(self, order: int) -> int:
        """Where string `order`'s end lengths start."""
        return self.strings * self.positions + self.ends * order


@struct.dataclass
class StopStrings:
    """Finishes a row whose text ends with one of the compiled stop strings.

    The tables come from `stop_strings`, which reads the tokenizer once. The
    device check is `StopStringCriteria`'s: it goes through the row's tokens
    backwards, requires the last token to overlap the end of a stop string,
    and keeps matching earlier tokens against the positions they can occupy. A match
    counts only when the string touches the final token, so a string produced
    earlier does not stop the row later.
    """

    table: jax.Array
    targets: jax.Array
    positions: int = struct.field(pytree_node=False, default=1)
    ends: int = struct.field(pytree_node=False, default=1)
    span: int = struct.field(pytree_node=False, default=1)

    def __call__(self, state: StepState, tokens: jax.Array) -> jax.Array:
        history, lengths = state.history()
        flipped = jnp.flip(_suffix(history, lengths, self.span), axis=1)
        rows, span = flipped.shape
        strings = self.targets.shape[0]
        layout = _StopLayout(strings, self.positions, self.ends)
        embedded = jnp.take(self.table, jnp.where(flipped < 0, self.table.shape[0] - 1, flipped), axis=0)
        valid_positions = embedded[:, 1:, layout.inside].reshape((rows, span - 1, strings, self.positions))
        end_lengths = embedded[:, :1, layout.ending].reshape((rows, 1, strings, self.ends))
        widths = jnp.broadcast_to(embedded[:, 1:, None, layout.LENGTH:], (rows, span - 1, strings, self.ends))
        cumulative = jnp.cumsum(jnp.concatenate([end_lengths, widths], axis=1), axis=1)
        later = jnp.any(cumulative[:, :-1, :, None, :] == valid_positions[..., None], axis=-2)
        matched = jnp.concatenate([end_lengths > 0, later], axis=1)
        reached = jnp.where(jnp.cumsum((~matched).astype(jnp.int32), axis=1) == 0, cumulative, 0)
        return jnp.any(jnp.max(reached, axis=(1, 3)) >= self.targets[None, :], axis=-1)


def stop_strings(tokenizer: Vocabulary | Referencing | Tokenizing, strings: str | Sequence[str],
                 vocab_size: int | None = None) -> StopStrings:
    """Compile a tokenizer's vocabulary against `strings` into a `StopStrings`.

    The tables record, once on the host, where each token's piece can sit
    inside a stop string and how many of its trailing units the piece's start
    covers, so the criterion never decodes. A byte-level or byte-fallback
    vocabulary matches over UTF-8 bytes, so a code point two tokens split
    still ends a row. `vocab_size` sizes the table for a model's padded head.
    """
    wanted = (strings,) if isinstance(strings, str) else tuple(strings)
    if not wanted or any(not isinstance(value, str) or not value for value in wanted):
        raise ValueError("stop_strings needs non-empty strings")
    source = vocabulary_of(tokenizer, "stop_strings")
    mode = matching_mode(source)
    pieces, ids = vocabulary_pieces(source, mode)
    targets = [value.encode("utf-8") if mode is not None else value for value in wanted]
    width = max(len(ids) + 1, 1 if vocab_size is None else vocab_size + 1)
    return _stop_string_tables(pieces, ids, targets, width)


def _stop_string_tables(pieces: Sequence[str | bytes], ids: Sequence[int],
                        strings: Sequence[str | bytes], rows: int) -> StopStrings:
    """`StopStringCriteria._stop_string_create_embedding_vec` over the pieces."""
    valid: list[dict[int, list[int]]] = []
    overlaps: list[dict[int, list[int]]] = []
    for target in strings:
        backwards = target[::-1]
        inside: dict[int, list[int]] = {}
        ending: dict[int, list[int]] = {}
        for piece, index in zip(pieces, ids, strict=True):
            reversed_piece = piece[::-1]
            for start in range(1 - len(piece), len(target)):
                if start < 0:
                    part, position = reversed_piece[-start:], 0
                else:
                    part, position = reversed_piece, start
                # Pieces and targets are both bytes or both text (`stop_strings`).
                window = backwards[position:position + len(part)]
                if part[:len(window)] == window:
                    if position == 0:
                        ending.setdefault(index, []).append(min(len(part), len(target)))
                    else:
                        inside.setdefault(index, []).append(position)
        valid.append(inside)
        overlaps.append(ending)
    if not any(overlaps):
        raise ValueError("no token in the vocabulary can end any of the stop strings")
    positions = max((len(entry) for row in valid for entry in row.values()), default=1)
    ends = max(len(entry) for row in overlaps for entry in row.values())
    layout = _StopLayout(len(strings), positions, ends)
    table = np.full((max(rows, max(ids) + 2), layout.width), -1, np.int32)
    for order, (inside, ending) in enumerate(zip(valid, overlaps, strict=True)):
        for index, entries in inside.items():
            table[index, layout.inside_of(order):layout.inside_of(order) + len(entries)] = entries
        for index, entries in ending.items():
            table[index, layout.ending_of(order):layout.ending_of(order) + len(entries)] = entries
    for piece, index in zip(pieces, ids, strict=True):
        table[index, layout.LENGTH] = len(piece)
    return StopStrings(jnp.asarray(table), jnp.asarray([len(value) for value in strings], jnp.int32),
                       positions, ends, max(len(value) for value in strings))


def as_pytree(value: LogitsTransform) -> LogitsTransform:
    """`value` in a form `jax.jit` accepts as data.

    A built-in whose numbers fix no shape lowers to its `apply` with them
    bound as dynamic leaves (`_Numerical`): a temperature, a filter's mass, a
    penalty, a length or count. Other built-ins retain their registered
    pytrees, with what fixes a shape (a top-k width, an n-gram size) static.
    A plain function is wrapped in a Partial that keeps the function static
    and its bound arguments as data; strategies use that same callable rule.
    """
    if isinstance(value, _Numerical):
        return value.numerical()
    return jax.tree_util.Partial(value) if jax.tree_util.all_leaves([value]) else value


def components(values: LogitsTransform | Sequence[LogitsTransform]) -> tuple[LogitsTransform, ...]:
    """`values` as a tuple of pytrees `jax.jit` accepts as data.

    Takes one transform or criterion or a sequence of either.
    """
    if callable(values):
        return (as_pytree(values),)
    return tuple(as_pytree(value) for value in values)


class Kept(NamedTuple):
    """A distribution over a few of the vocabulary's tokens, a row's at each (`LogitsChain.kept`)."""

    ids: jax.Array
    """The tokens `[rows, k]`, each once."""
    scores: jax.Array
    """Their unnormalized log probabilities `[rows, k]`, every other token's none."""


BY_SCORES = (Temperature, TopP, MinP, Typical, EpsilonCutoff, EtaCutoff)
"""The transforms that read a row's scores alone, whichever tokens they are of."""


@dataclasses.dataclass(frozen=True, eq=False)
class LogitsChain:
    """The ordered transforms, keeping a terminal Greedy for the sampler.

    An arbitrary transform after Greedy may restore a nondegenerate
    distribution, so only the final built-in Greedy proves an argmax draw.
    Like a function closure, the callable is hashed by identity, not by its
    captured processor arrays, when passed directly to `jax.jit`.
    """

    transforms: tuple[LogitsTransform, ...]
    head: int = 0
    """How many of the drawing distribution's likeliest tokens a draw records at each slot beside the one it
    draws, with their log-probabilities (`strategies.Draws.head_ids`, `head_log_probs`), which score
    centering reads of a sampler (`dew.rl.surrogate.score_centering_terms`); 0 records none."""

    @property
    def greedy(self) -> bool:
        return bool(self.transforms) and type(self.transforms[-1]) is Greedy

    @property
    def likeliest(self) -> bool:
        """Whether the chain is a Greedy alone, whose draw is the argmax of the model's own distribution."""
        return self.greedy and len(self.transforms) == 1

    def kept(self, state: StepState, logits: jax.Array) -> Kept | None:
        """The chain's distribution over `logits` `[rows, vocab]` held as its tokens alone, where the chain
        keeps a few: at most `k` past a `TopK`, the one token a `Greedy` picks. None where it bounds none. A
        distribution for a draft to propose by, which may be any (arXiv 2211.17192, algorithm 1): of scores
        tied at the cutoff, which the chain's own call keeps every one of, the first places' alone are among
        the `k`. Past the `TopK` the transforms that read scores alone run over those `k`, each row's whole
        on its devices wherever a mesh splits the vocabulary (`highest`)."""
        bounds = {at: each.k if type(each) is TopK else 1 for at, each in enumerate(self.transforms)
                  if type(each) is TopK or type(each) is Greedy}
        if not bounds:
            return None
        few, cut = min(*bounds.values(), logits.shape[-1]), min(bounds)
        after = self.transforms[cut + 1:]
        if not all(_by_scores(each) for each in after):
            # A transform past the cut reads which token a score is of: the whole chain's, its best alone.
            cut, after = len(self.transforms), ()
        before = dataclasses.replace(self, transforms=self.transforms[:cut])

        def held(values: jax.Array, vocab) -> Kept:
            scores, ids = highest(values, few, vocab, logits.shape[-1])
            for transform in after:
                scores = transform(state, scores).astype(jnp.float32)
            return Kept(ids, scores)

        return where_they_lie(before(state, logits), held, few=True)

    def __call__(self, state: StepState, logits: jax.Array) -> jax.Array:
        transforms, at = self.transforms, 0
        while at < len(transforms):
            transform = transforms[at]
            # A top-k followed by a top-p filters as one (`top_k_top_p_kept`), no sort of the vocabulary.
            following = transforms[at + 1] if at + 1 < len(transforms) else None
            excluded = _nucleus(following) if type(transform) is TopK else None
            if excluded is not None:
                logits, at = top_k_top_p_kept(logits, transform.k, excluded), at + 2
                continue
            logits, at = transform(state, logits).astype(jnp.float32), at + 1
        return logits


def chain(transforms: Sequence[LogitsTransform], head: int = 0) -> LogitsChain:
    """The transforms as one callable, applied in order, its draws recording `head` of its likeliest tokens
    (`LogitsChain.head`)."""
    return LogitsChain(tuple(transforms), head)


class Finish(NamedTuple):
    """The rows a step's criteria finished, and those of them a criterion ended, as a stop does,
    rather than one cut short at a length (`Stopping`'s `truncates`): the terminated rows."""

    done: jax.Array
    ended: jax.Array


class Finishing(NamedTuple):
    """A request's criteria as pytrees (`components`), those that end a row apart from those that
    cut it short at a length, which is told from each criterion as given (`Truncates`) before it is
    one: a built-in's numbers ride as data (`as_pytree`)."""

    ending: tuple[Stopping, ...]
    truncating: tuple[Stopping, ...]

    @classmethod
    def of(cls, criteria: Sequence[Stopping]) -> Finishing:
        ending = tuple(as_pytree(stop) for stop in criteria if not isinstance(stop, Truncates))
        return cls(ending, tuple(as_pytree(stop) for stop in criteria if isinstance(stop, Truncates)))


@dataclasses.dataclass(frozen=True)
class Finished:
    """A request's criteria (`Finishing`) as one callable (`finish`): which rows any of them finished, and
    which one that ends a row finished, each combined with OR."""

    stopping: Finishing

    def __call__(self, state: StepState, tokens: jax.Array) -> Finish:
        ended = self.ended_by(state, tokens)
        return Finish(ended | self.cut_by(state, tokens), ended)

    def ended_by(self, state: StepState, tokens: jax.Array) -> jax.Array:
        """The rows a criterion that ends a row ended (`Finishing.ending`)."""
        return _finished_by(self.stopping.ending, state, tokens)

    def cut_by(self, state: StepState, tokens: jax.Array) -> jax.Array:
        """The rows a criterion cut short at a length (`Finishing.truncating`, `Truncates`): a row's every
        continuation alike, its length theirs."""
        return _finished_by(self.stopping.truncating, state, tokens)

    @property
    def ending_ids(self) -> int:
        """How many token ids end a row outright: each end-of-sequence criterion's (`EndOfSequence.eos`),
        as Transformers counts a beam search's EOS ids (`beams_to_keep`, `dew.sampling.strategies.Beam`);
        a criterion reading what a row holds (stop strings, a caller's own) counts none."""
        return sum(int(jnp.size(stop.eos)) for stop in self.stopping.ending
                   if isinstance(stop, EndOfSequence))

    @property
    def counted(self) -> bool:
        """Whether every criterion that ends a row ends it on a token id of its own (`ending_ids` counts
        them all): a stop string or a caller's own ends one on what it holds, so no count bounds how many of
        a step's best continuations it ends (`dew.sampling.strategies.Beam`)."""
        return all(isinstance(stop, EndOfSequence) for stop in self.stopping.ending)


def _finished_by(criteria: tuple[Stopping, ...], state: StepState, tokens: jax.Array) -> jax.Array:
    """The rows any of `criteria` finished, each combined with OR."""
    finished = jnp.zeros(tokens.shape, bool)
    for stop in criteria:
        finished = finished | stop(state, tokens)
    return finished


def finish(stopping: Finishing) -> Finished:
    """The criteria as one callable: which rows any of them finished, and which one that ends a row
    finished, each combined with OR (`Finished`)."""
    return Finished(stopping)


def reads_history(transforms: Sequence[LogitsTransform], stopping: Finishing, *, rows: Iterable[int],
                  width: int, vocab: int) -> bool:
    """Whether a policy's `transforms` or criteria read the tokens a row holds (`StepState.tokens`), as a
    penalty, a banned n-gram or a stop string does, and not its scores, its counts (`StepState.valid`'s among
    them) and its last draw alone: told by a trace of them, a caller's own among them, over each count of
    `rows` a step may draw, of `width` slots and `vocab` scores each. A caller's own may take one path for a
    row and another for several, so what one count reads says nothing of the rest (row 21231)."""
    def drawn(state: StepState, logits: jax.Array, token: jax.Array) -> tuple[jax.Array, Finish]:
        return chain(transforms)(state, logits), finish(stopping)(state, token)

    def held(rows: int) -> tuple[StepState, jax.Array, jax.Array]:
        """What a step hands a policy of `rows` rows: their state, their scores and their draws."""
        count = jnp.zeros(rows, jnp.int32)
        state = StepState(jnp.zeros((rows, width), jnp.int32), jnp.zeros((rows, width), bool), count,
                          jnp.zeros(rows, bool), jax.random.split(jax.random.key(0), rows),
                          prompt_width=width // 2, budget=count)
        return state, jnp.zeros((rows, vocab), jnp.float32), count

    def read_by(rows: int) -> bool:
        """Whether a step of `rows` rows reads the first leaf of its state, its rows' tokens."""
        program = jax.make_jaxpr(drawn)(*jax.eval_shape(functools.partial(held, rows))).jaxpr
        return any(operand is program.invars[0] for equation in program.eqns for operand in equation.invars)

    return any(map(read_by, rows))


def criterion(stopping: Finishing | Sequence[Stopping]) -> Callable[[StepState, jax.Array], jax.Array]:
    """The criteria as one callable, combined with OR: which rows any of them finished (`finish`)."""
    finished = finish(stopping if isinstance(stopping, Finishing) else Finishing(tuple(stopping), ()))
    return lambda state, tokens: finished(state, tokens).done


__all__ = [
    "BeginSuppressTokens",
    "EndOfSequence",
    "EpsilonCutoff",
    "EtaCutoff",
    "ExponentialDecayLengthPenalty",
    "Finish",
    "Finishing",
    "ForcedBOS",
    "ForcedEOS",
    "FrequencyPenalty",
    "Greedy",
    "LogitsChain",
    "LogitsTransform",
    "MaxLength",
    "MaxNewTokens",
    "MinLength",
    "MinNewTokens",
    "MinP",
    "NoRepeatNGram",
    "PresencePenalty",
    "PromptNoRepeatNGram",
    "PromptRepetitionPenalty",
    "RemoveInvalidValues",
    "Renormalize",
    "RepetitionPenalty",
    "SequenceBias",
    "StepState",
    "StopStrings",
    "Stopping",
    "SuppressTokens",
    "Temperature",
    "TopH",
    "TopK",
    "TopP",
    "Truncates",
    "Typical",
]
