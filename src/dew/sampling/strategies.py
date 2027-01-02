"""Decoding strategies: the device loop a generation request runs.

A strategy receives the prefilled `DecoderState`, the initial `StepState`, the
typed operations that move the model forward and reparent its cache rows, the
composed transform chain and stopping criterion, the token budget and the
number of continuations. It returns one `Draws` record per output row.

`Sample`, `Beam` and `Speculative` use only those operations, so a user
strategy is a callable with the same signature: no registry, no server object,
no model access.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import operator
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax
from jax.experimental import checkify
from jax.typing import ArrayLike

from dew._cache import donated_state
from dew._distributions import counted, row_draw, wellformed
from dew.batch import Variables
from dew.layout import prefix_sum
from dew.nn import categorical
from dew.nn.backbones.layer_names import Depth, LoopDepth
from dew.nn.block_draft import CheckedPasses
from dew.nn.inputs import PredictionPhase, continuation_keys, prompt_major
from dew.nn.kv_cache import pooled_as
from dew.nn.precision import widened
from dew.nn.scatter import DROPPED, gather_positions
from dew.sampling import decoding
from dew.sampling.decoding import Finish, Finished, Kept, LogitsChain, StepState, in_shard, where_they_lie
from dew.sampling.guided import Grammar
from dew.sampling.trees import DraftTree, TreeBlock, TreeDraft, TreeShape


@struct.dataclass
class DecoderState:
    """The model-owned decode carry.

    `logits` scores the next position of every row. `positions` is the
    logical coordinate the next token of every row sits at, when the prompt
    supplied its coordinates; None leaves the cache to count real tokens.
    Target advancement and draft proposals both read it, and `advance` moves
    it. `hidden` holds the final states of the last step for a strategy that
    drafts from them, and is None otherwise.
    """

    cache: Variables
    logits: jax.Array
    positions: jax.Array | None = None
    hidden: jax.Array | None = None
    drafts: tuple[jax.Array, ...] = ()
    """Each later prediction depth's predecessor state at the last real token:
    entry `d` feeds depth `d + 1`, as `reseed` carries them; `hidden` is
    depth zero's."""
    tokens: jax.Array | None = None
    lengths: jax.Array | None = None
    """Compact token history for a positional table change that invalidates KV."""
    rebuilt: jax.Array | None = None
    """The rows whose last step crossed that change and rebuilt every cache from the history, the
    prediction depths' reseeded as a prefill seeds them (`text.decode_ops`); None where no row can
    cross."""
    adapters: jax.Array | None = None
    """Each row's adapter of an adapter set's model (`dew.lora.AdapterSet`), its place in the set's names,
    -1 for the base model alone, which every forward of the row names as its call's `adapters` field
    (`text.prefill_state`); None for a model of no set."""
    passes: CheckedPasses | None = None
    """Each row's count of a looped model's passes every call of it runs (`text.prefill_state`'s, a request's
    or a server's at the row's admission), checked no fewer than its decode runs (`CheckedPasses`), each pass
    past it leaving the row's cache as it stands; None runs every pass."""
    pending: jax.Array | None = None
    """Each row's token a speculative block emitted last and has not fed, -1 for none: the next block feeds
    it first, beside its candidates, in its one verify (`block_step`), and `logits` and `hidden` are the
    target's before it. None for a decode that drafts nothing, which a drafting decode's prefill owner seeds
    (`drafting_state`)."""
    staged: Variables | None = None
    """The cache leaves a staged verify kept after every token it fed (`dew.nn.kv_cache.STAGED`), until the
    block keeps its accepted tokens (`DecodeOps.commit`); None otherwise."""
    acceptance: jax.Array | None = None
    """What a row's next speculative block drafts by where its plan prices a draft (`Speculative.price`),
    `[rows, 3]`: the candidates its blocks kept and tested so far, each block's counting less as others follow
    (`RECALLED`), and the tokens its next block feeds (`draft_depth`), which a row that holds its depth
    (`HELD`) feeds in every block; None where every block feeds `plan.block`."""
    selection: Variables | None = None
    """What the steps of one block's draft share of the keys its sparse layers read
    (`Speculative.share_selection`, `dew.nn.kv_cache.DRAFT_SELECTION`), held by the drafting state alone,
    which the block discards; None elsewhere."""


@struct.dataclass
class Draws:
    """One strategy's output rows: `[rows, budget]` tokens and likelihoods.

    `valid` marks the slots a row actually emitted, so its length is that
    row's count and the slots above it carry no likelihood. `terminated`
    marks a row a stopping criterion ended, as opposed to one that ran out
    of budget or that a length limit cut short (`decoding.Finish`).
    `boundaries`, `[rows, budget, rankings, 2]`, is each ranking's last
    score kept and first passed over at each step of a search asked to report
    them (`Beam.boundaries`), else None. `head_ids` and `head_log_probs`,
    `[rows, budget, head]`, are the likeliest tokens of the distribution that
    drew each slot and their log-probabilities, as `behavior_log_probs` scores
    the drawn one, -1 and -inf past those it gives any mass and at a slot no
    token filled (`Head`), where its chain records a head (`LogitsChain.head`),
    else None.
    """

    tokens: jax.Array
    valid: jax.Array
    behavior_log_probs: jax.Array
    raw_log_probs: jax.Array
    terminated: jax.Array
    boundaries: jax.Array | None = None
    head_ids: jax.Array | None = None
    head_log_probs: jax.Array | None = None


class Head(NamedTuple):
    """A drawing distribution's likeliest tokens at a slot and their log-probabilities, -1 and -inf past
    the tokens it gives any mass (`Draws.head_ids`, `head_log_probs`)."""

    ids: jax.Array
    log_probs: jax.Array

    @classmethod
    def of(cls, scores: jax.Array, count: int) -> Head:
        """The `count` likeliest tokens of the distribution `scores` draws from (`draw`'s, after the chain),
        in float32 as it draws: every token a vocabulary holds where it holds fewer, and -1 and -inf past
        them (row 17549: a top-k of more entries than the scores hold failed its trace)."""
        taken = min(count, scores.shape[-1])
        values, ids = lax.top_k(categorical.log_probs(scores.astype(jnp.float32)), taken)
        past = [(0, 0)] * (values.ndim - 1) + [(0, count - taken)]
        ids = jnp.where(jnp.isfinite(values), ids, -1).astype(jnp.int32)
        return cls(jnp.pad(ids, past, constant_values=-1), jnp.pad(values, past, constant_values=-jnp.inf))

    @classmethod
    def point(cls, tokens: jax.Array, count: int) -> Head:
        """The head of a distribution all of whose mass is on `tokens` (an argmax's, a search's pick)."""
        first = jnp.arange(count) == 0
        return cls(jnp.where(first, tokens[..., None], -1).astype(jnp.int32),
                   jnp.where(first, 0.0, -jnp.inf) + jnp.zeros((*tokens.shape, count), jnp.float32))

    def kept(self, where: jax.Array) -> Head:
        """This head at the slots `where` marks, none at the others."""
        return Head(jnp.where(where[..., None], self.ids, -1),
                    jnp.where(where[..., None], self.log_probs, -jnp.inf))


def recorded_head(transform) -> int:
    """How many of its likeliest tokens a draw under `transform` records (`LogitsChain.head`): none under a
    transform of the caller's own."""
    return transform.head if isinstance(transform, decoding.LogitsChain) else 0


def _likeliest(transform) -> bool:
    """Whether `transform` draws the argmax of the model's own distribution (`LogitsChain.likeliest`), which
    `categorical.likeliest` draws, scores and checks in two walks of it."""
    return isinstance(transform, decoding.LogitsChain) and transform.likeliest


def headed(draws: Draws, head: Head | None) -> Draws:
    """`draws` carrying `head`, `[rows, budget, count]`, where it records one."""
    return draws if head is None else dataclasses.replace(draws, head_ids=head.ids,
                                                          head_log_probs=head.log_probs)


Advance = Callable[[DecoderState, jax.Array, jax.Array], DecoderState]
Commit = Callable[[DecoderState, DecoderState, jax.Array], DecoderState]
Reindex = Callable[[DecoderState, jax.Array], DecoderState]
Regrouped = Callable[[DecoderState, jax.Array, jax.Array, jax.Array], DecoderState]
Shallow = Callable[[DecoderState, jax.Array, jax.Array, int], tuple[DecoderState, jax.Array]]


class Verify(Protocol):
    """`DecodeOps.verify`: a block of tokens per row behind a validity mask, fed to the model, and the
    state, every position's logits and hidden states it leaves. A row whose tokens cross the model's
    cache rebuild (`DecodeOps.crosses`) rebuilds its caches; without `rebuilds`, a call no row crosses,
    the program carries no rebuild. A `tree` block's tokens are a tree's root and nodes, each reading
    the row's prefix and its ancestors (`dew.sampling.trees.TreeBlock`). A `staging` call keeps every
    state it overwrites after each token it feeds (`dew.nn.kv_cache.staged`), so `DecodeOps.commit` keeps
    any prefix of its tokens."""

    def __call__(self, state: DecoderState, tokens: jax.Array, valid: jax.Array, /, *,
                 rebuilds: bool = True, tree: TreeBlock | None = None, staging: bool = False
                 ) -> tuple[DecoderState, jax.Array, jax.Array | None]: ...


Propose = Callable[[DecoderState, jax.Array, jax.Array | None, jax.Array | None, jax.Array,
                    jax.Array, Depth, PredictionPhase], tuple[DecoderState, jax.Array, jax.Array]]
Record = Callable[[DecoderState, jax.Array, jax.Array], DecoderState]
DraftBlock = Callable[[DecoderState, jax.Array, Callable[[int, jax.Array], jax.Array]], None]


@dataclasses.dataclass(frozen=True)
class DecodeOps:
    """What a strategy may do to the model, and nothing more.

    `advance` feeds one token per row and returns the state scoring the next
    position, leaving inactive rows' caches untouched. `reindex` gathers
    cache rows, so a strategy can duplicate, reorder or drop a row's decode
    state. `verify` feeds a block of tokens per row behind a validity mask and
    returns every position's logits and hidden states. `propose` runs one of
    the model's `depths` prediction depths over a candidate token at an
    explicit target position, in the given prediction phase, and returns its
    logits and hidden state; `selects` says whether those depths choose the keys
    each query reads, which a draft may share (`Speculative.share_selection`), and
    `stacked` whether the weights and the cache hold them stacked, so `propose` runs
    the depth a loop's own counter names: one program for them all.
    `record` and `draft` are a block drafter's:
    `record` appends the states `verify` returned for a stretch's real
    positions to the drafter's windows, and `draft` drafts the next block from
    each row's first token, handing each position's logits to a `choose`.
    `draft_tree` drafts a tree of candidates after each row's root token
    (`dew.sampling.trees.DraftTree`), which `TreeSpeculative` verifies: the
    picks of the model's own chain drafter (`chain_tree`), None where it
    drafts none.
    `crosses` says which rows a call taking them from `lengths` tokens to
    `following` carries past the position where the model's cached keys go
    stale (`text.rebuild_position`), each such row rebuilding every cache in
    `verify`; None where none goes stale. `capacity` is the cache slots a row
    holds, None where unbounded. `regrouped(state, rows, token, active)` is
    `advance(reindex(state, rows), token, active)` in one call, its state and
    logits theirs exactly, a scanned run's bank gathered a layer at a time as
    the layer steps rather than whole beforehand (row 14271); None where the
    ops compose the two (`regrouped_advance`).
    `commit(before, after, kept)` is the state a staging `verify` from `before` to `after` leaves where
    each row keeps its first `kept` `[rows]` tokens: its caches as they were after them, its coordinates
    moved by them (`dew.nn.staged_steps.committed`); `logits`, `hidden` and the drafting states the
    caller's to set.
    `shallow(state, token, active, passes)` is `advance` through a looped model's first `passes` passes
    of its loop, then the layers after it, and its logits `[rows, V]`: a speculative draft of the loop's
    own (`Speculative.draft_passes`), which reads and writes the caches of those passes and the layers
    outside the loop alone; None where the model loops none of its layers.
    """

    advance: Advance
    reindex: Reindex
    verify: Verify | None = None
    propose: Propose | None = None
    embed: Callable[[jax.Array, jax.Array | None], jax.Array] | None = None
    depths: int = 0
    selects: bool = False
    stacked: bool = False
    record: Record | None = None
    draft: DraftBlock | None = None
    draft_tree: DraftTree | None = None
    crosses: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    capacity: int | None = None
    regrouped: Regrouped | None = None
    commit: Commit | None = None
    shallow: Shallow | None = None


def regrouped_advance(ops: DecodeOps, state: DecoderState, rows: jax.Array, token: jax.Array,
                      active: jax.Array) -> DecoderState:
    """`ops.advance(ops.reindex(state, rows), token, active)`: each row's state gathered from row `rows`
    names, then its token fed where `active`, an inactive row holding its gathered parent's; in one call
    where the ops make one (`DecodeOps.regrouped`)."""
    if ops.regrouped is not None:
        return ops.regrouped(state, rows, token, active)
    return ops.advance(ops.reindex(state, rows), token, active)


class Strategy(Protocol):
    """The device loop that runs one generation request.

    A strategy is called with the prefilled `DecoderState`, the initial
    `StepState`, the `DecodeOps` that advance the model and gather its cache
    rows, the composed transform chain, the stopping criterion, the token
    budget and the number of continuations. It returns one `Draws` record
    per output row. `Sample`, `Beam` and `Speculative` use nothing else, so
    your own strategy is a callable with the same signature. Only
    `Speculative` drafts, so only it is given the model's prediction depths
    and block drafter (`DecodeOps.propose`).
    """

    def __call__(self, state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Finished,
                 budget: int, n: int, /) -> Draws: ...


def reseed(ops: DecodeOps, state: DecoderState, carry: Sequence[jax.Array | None],
           states: jax.Array, embeds: jax.Array, valid: jax.Array, positions: jax.Array,
           last: jax.Array, *, prior_tokens: jax.Array,
           chained: Callable[[jax.Array, jax.Array], jax.Array] | None = None
           ) -> tuple[DecoderState, tuple[jax.Array, ...]]:
    """Write the prediction cache a stretch of history leaves behind, and
    return each depth's predecessor at `last`, the target's first.

    The entry for token `t` at depth `d` consumes depth `d - 1`'s hidden
    state at `t - 1` with `t`'s own embedding, at `t`'s target coordinate,
    and depth zero's predecessor is the target model, as `mtp_hidden_states`
    trains the depths and `Qwen3_5MultiTokenPredictor.forward` reads them.

    `carry` holds each depth's predecessor at the position before this
    stretch, so a block continues across the boundary. `prior_tokens` counts
    the real tokens before it: depth `d` needs `d + 1` predecessors, which
    rotary coordinates cannot count, and a newly available predecessor is
    kept even before its next depth can write. `embeds` are the prepared
    embeddings, media included. `last` is each row's final written slot; a
    row that wrote nothing keeps its carry. Where some rows go on from others
    of this stretch, `chained(left, held)` is each row's predecessor at a
    depth, of what every row `left` the depth at `last` and of its own carry.
    """
    propose = ops.propose
    if propose is None:
        return state, tuple(entry for entry in carry if entry is not None)
    ordinal = prior_tokens[:, None] + prefix_sum(valid, dtype=jnp.int32) - 1
    rows = jnp.arange(states.shape[0])

    def written(state: DecoderState, upstream: jax.Array, head: jax.Array, depth: Depth
                ) -> tuple[DecoderState, jax.Array, jax.Array]:
        """`depth`'s entries written, from the states `upstream` the depth before it left and its predecessor
        `head`: the state, the states it leaves the next, and its predecessor at `last`."""
        count = depth.carried if isinstance(depth, LoopDepth) else depth
        tail = upstream[rows, last]
        if chained is not None:
            head = chained(tail, head)
        before = jnp.concatenate([head[:, None], upstream[:, :-1]], axis=1)
        state, _, out = propose(state, before, None, embeds, valid & (ordinal > count), positions, depth,
                                "extend")
        ready = jnp.any(valid & (ordinal >= count), axis=1)
        return state, out, jnp.where(ready.reshape(-1, *(1,) * (tail.ndim - 1)), tail, head)

    def deeper(held: tuple[DecoderState, jax.Array, jax.Array], at: tuple[jax.Array, jax.Array]
               ) -> tuple[tuple[DecoderState, jax.Array, jax.Array], jax.Array]:
        (state, upstream, count), (head, index) = held, at
        state, out, tail = written(state, upstream, head, LoopDepth(count, index))
        return (state, out, count + 1), tail

    heads = [jnp.zeros_like(states[:, 0]) if depth >= len(carry) or (head := carry[depth]) is None else head
             for depth in range(ops.depths)]
    if ops.stacked:
        # The last depth past the loop: nothing reads the states it leaves, which a loop would still compute.
        (state, states, _), tails = lax.scan(deeper, (state, states, jnp.int32(0)),
                                             (jnp.stack(heads[:-1]), jnp.arange(ops.depths - 1)))
        state, _, tail = written(state, states, heads[-1], ops.depths - 1)
        return state, (*tails, tail)
    tails = []
    for depth, head in enumerate(heads):
        state, states, tail = written(state, states, head, depth)
        tails.append(tail)
    return state, tuple(tails)


def as_pytree(value: Strategy) -> Strategy:
    """The strategy as data for `jax.jit`, by `decoding.as_pytree`'s rule."""
    return jax.tree_util.Partial(value) if jax.tree_util.all_leaves([value]) else value


def select(keys: jax.Array, scores: jax.Array, active: jax.Array) -> jax.Array:
    """One categorical draw per row from `scores`, refusing an undefined row."""
    return row_draw(keys, scores, active,
                    "the transform chain left an active row without a distribution to draw from")


def draw(state: StepState, logits: jax.Array,
         transform: Callable[[StepState, jax.Array], jax.Array], head: int = 0
         ) -> tuple[jax.Array, jax.Array, jax.Array, Head | None]:
    """One categorical draw per row, with its behaviour and raw likelihood, and where `head` asks, the
    likeliest `head` tokens of the distribution that drew it (`Head`; an argmax's its one token).

    The raw log probabilities come from the model's own distribution, before
    any transform, at its logits' width (float32 at least, a float64 truth's
    float64); the behaviour ones from the distribution that actually draws,
    after the whole chain, which draws in float32 in every mode, as Dew's
    dropout does (`dew.nn.dropout.kept`), so a wider run draws the tokens a
    float32 run of its logits draws. A model distribution that is itself
    undefined cannot be reported truthfully, so an active row with one raises
    rather than returning a NaN, whatever a later repair does to the scores.
    """
    model = widened(logits)
    raw = logits.astype(jnp.float32)
    undefined = "the model produced an active row without a distribution to score"
    greedy = transform if isinstance(transform, decoding.LogitsChain) and transform.greedy else None
    if _likeliest(transform) and model.dtype == raw.dtype:
        token, selected, sound = categorical.likeliest(model)
        checkify.check(jnp.all(sound | ~state.active), undefined)
        return token, jnp.zeros(token.shape, jnp.float32), selected, Head.point(token, head) if head else None
    checkify.check(jnp.all(wellformed(model) | ~state.active), undefined)
    if greedy is not None:
        scores = decoding.chain(greedy.transforms[:-1])(state, raw)
        checkify.check(jnp.all(wellformed(scores) | ~state.active),
                       "the transform chain left an active row without a distribution to draw from")
        token = jnp.argmax(scores, axis=-1).astype(jnp.int32)
        behavior = jnp.zeros(token.shape, jnp.float32)
        drawn = Head.point(token, head) if head else None
    else:
        scores = transform(state, raw)
        keys = jax.vmap(jax.random.fold_in)(state.keys, state.step)
        token = select(keys, scores, state.active)
        behavior = categorical.token_log_probs(scores, token)
        drawn = Head.of(scores, head) if head else None
    selected = categorical.token_log_probs(model, token)
    return token, behavior, selected, drawn


@struct.dataclass
class RowStep:
    """One draw of every row (`row_step`): the token each drew, its behaviour and raw likelihoods
    (zero where the row did not draw), the state committed with it, how the stopping criteria finish
    it, and the grammar's state after it (None without one)."""

    token: jax.Array
    behavior: jax.Array
    raw: jax.Array
    committed: StepState
    finished: Finish
    automaton: jax.Array | None
    head: Head | None = None
    """The drawing distribution's likeliest tokens where its chain records them (`draw`), none where the
    row did not draw."""


def row_step(state: StepState, logits: jax.Array, transform: Callable[[StepState, jax.Array], jax.Array],
             stopping: Callable[[StepState, jax.Array], Finish],
             guide: tuple[Grammar, jax.Array] | None = None) -> RowStep:
    """Every active row of `state` draws its next token from `logits` (`draw`), under `transform`
    guided by a grammar from each row's automaton state where `guide` gives them, and commits it: the
    step both decoding loops take, `Sample`'s scan and the server's (`dew.inference.serving_kernel`),
    each keeping its own model call and its own rule for which rows go on drawing."""
    active = state.active
    guided = transform if guide is None else guide[0].guiding(transform, guide[1])
    token, behavior, raw, head = draw(state, logits, guided, recorded_head(transform))
    committed = state.commit(token, active)
    return RowStep(token, jnp.where(active, behavior, 0.0), jnp.where(active, raw, 0.0), committed,
                   stopping(committed, token),
                   None if guide is None else guide[0].advanced(guide[1], token, active),
                   None if head is None else head.kept(active))


def continuations(start: StepState, n: int,
                  run: Callable[[StepState], Draws]) -> Draws:
    """`run` over `n` continuations of every prompt, in prompt order.

    One continuation is the request itself, with the prompt's own keys, so
    `n=1` and continuation zero of a larger request are the same draw. The
    rest run as a mapped loop over fresh keys rather than as a wider batch,
    which keeps decode memory and every collective the size of one request.
    """
    if n == 1:
        return run(start)
    return prompt_major(lax.map(
        lambda keys: run(dataclasses.replace(start, keys=keys)),
        continuation_keys(start.keys, n)))


@struct.dataclass
class Sample:
    """Draws every row independently, one token per step.

    This is the loop `generate` runs when a request names no strategy. A
    prompt's continuations share its prefill (`continuations`).

    `grammar` restricts every draw to a regex or JSON schema
    (`dew.sampling.guided`). Each row keeps its own automaton state, and the
    tokens the automaton forbids get the score -inf before the transform
    chain runs. So the chain filters and samples within the language, and
    the raw likelihood is still the model's own.
    """

    grammar: Grammar | None = None

    def __call__(self, state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Callable[[StepState, jax.Array], Finish],
                 budget: int, n: int) -> Draws:
        return continuations(start, n, lambda drawn: _sample_rows(
            state, drawn, ops, transform, stopping, budget, self.grammar))


def written_slots(prompt: int, budget: int, strategy: Strategy | None = None) -> int:
    """The slots a row's cache ever holds, its write footprint, for a `prompt` and `budget` draws under
    `strategy` (None, a token a step): a token a step or a speculative block a step feeds every draw but its
    last, whose scores no draw reads (`_sample_rows`, `block_step`); a tree's or a beam's every draw. What a
    caller's cache capacity is checked by (`dew.sampling.text.check_inputs`) and a server's pool admits, seats
    and grows a row to (`dew.inference.serving_rows.Row.most`)."""
    unfed = budget > 0 and (strategy is None or isinstance(strategy, Sample | Speculative))
    return prompt + budget - unfed


def _sample_rows(state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Callable[[StepState, jax.Array], Finish],
                 budget: int, grammar: Grammar | None = None) -> Draws:
    """The fixed-trip decode scan from one prefilled state, guided when a grammar is given."""

    def step(carry, _):
        state, step_state, terminated, automaton = carry
        active = step_state.active
        drew = row_step(step_state, state.logits, transform, stopping,
                        None if grammar is None else (grammar, automaton))
        stopped = active & drew.finished.done
        # The loop's next state replaces the one it hands the step: each recurrent state steps in place
        # (`donated_state`), where written apart the carry copied it back each step (row 14174).
        # A row feeds the token it drew where it draws again: the budget's last is fed by none
        # (`written_slots`).
        with donated_state():
            following = ops.advance(state, drew.token, active & (drew.committed.step < budget))
        carry = (following, dataclasses.replace(drew.committed, active=active & ~stopped),
                 terminated | (active & drew.finished.ended), drew.automaton)
        return carry, (drew.token, active, drew.behavior, drew.raw, drew.head)

    initial = (state, start, jnp.zeros(start.rows, bool),
               None if grammar is None else grammar.start(start.rows))
    (_, _, terminated, _), columns = lax.scan(step, initial, None, length=budget)
    tokens, valid, behavior, raw, head = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), columns)
    return headed(Draws(tokens, valid, behavior, raw, terminated), head)


DEAD = -1.0e9
"""The score that takes a beam out of a selection, as `utils.py` uses."""


@struct.dataclass
class Completed:
    """A prompt's completed hypotheses, best score first."""

    score: jax.Array
    tokens: jax.Array
    raw: jax.Array
    flag: jax.Array
    length: jax.Array
    terminated: jax.Array


class Regrouping:
    """A strategy whose decode reparents its rows (`DecodeOps.reindex`: a beam's branches), `width` rows
    a prompt, each row writing its next token alone between two regroupings. `generate` decodes it over
    its model's layout as `dew.nn.kv_cache.regrouped_layout` lays it, a paged pool sized for the search,
    where a regrouped row shares its parent's written pages (`dew.nn.kv_cache.gather_cache_rows`). `Beam`
    is such; your own strategy that regroups its rows inherits it. A row's parent is one of its own
    prompt's rows: another prompt's is refused as the draws are read."""

    width: int
    """The rows each prompt's search holds, which a regrouping strategy states (`Beam`'s field)."""


@struct.dataclass
class Beam(Regrouping):
    """Runs deterministic beam search over one shared prefill.

    The bookkeeping follows `_beam_search` in Transformers 5.16.1. Each step
    scores every live beam's continuations and keeps the best `kept` of
    them, `max(2, 1 + stops) * width`, so that `width` live beams always
    remain: `stops` the token ids the request's criteria end a beam on
    (`dew.sampling.decoding.Finished.ending_ids`, its EOS ids). Where a criterion
    ends a beam on what it holds (a stop string, a caller's own), which no count
    bounds, the live beams are the best continuations none ends, found over the
    rest of the ranking a `kept` block at a time (`_live_beyond`). The kept
    continuations that a stopping criterion ended move into the completed
    set, with their score divided by their generated length raised to
    `length_penalty`, and the search continues with the rest.

    `early_stopping` takes the reference's three settings, which decide when
    a prompt is no longer worth extending from an estimate of the best score
    its live beams can still reach. False estimates it from the current
    length. True does the same and also stops recording completed beams once
    every slot of the completed set is full. "never" estimates it from the
    whole budget when the penalty rewards length.

    The prompt is prefilled once and its cache row is copied into `width`
    rows. Every step gathers each beam's parent row through
    `DecodeOps.reindex`, so a branched beam decodes exactly like a
    separately selected prefix. Parameters are never mapped.

    `boundaries` asks the search to report how it chose: at each step, the
    last score each of its rankings kept and the first it passed over (the
    candidates at their keep and at the width, the live beams, the completed
    set; `Draws.boundaries`, `Generation.boundaries`, each prompt's for every
    one of its rows), the passed score -inf where a ranking passes over none
    or only a dead slot (`DEAD`) or the prompt is no longer extended. A gap
    between the two under the rounding of the scores' arithmetic means a run
    at another precision could have chosen otherwise. Without it the
    search's program is unchanged.

    `n` is how many completed beams to return, which is separate from the
    search width, and an `n` larger than `width` raises `ValueError`. A
    selected path is a search result and not a draw, so its behaviour log
    probability is zero. The raw log probabilities are still the model's own
    for the tokens on the path.
    """

    width: int = struct.field(pytree_node=False, default=1)
    length_penalty: float = struct.field(pytree_node=False, default=1.0)
    early_stopping: bool | str = struct.field(pytree_node=False, default=False)
    boundaries: bool = struct.field(pytree_node=False, default=False)

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width < 1:
            raise ValueError("beam width must be a positive integer")
        if self.early_stopping not in (True, False, "never"):
            raise ValueError("early_stopping is True, False or 'never'")

    def kept(self, stops: int) -> int:
        """The number of continuations a step keeps, as `beams_to_keep` upstream, where `stops` token ids
        end a beam."""
        return max(2, 1 + stops) * self.width

    def __call__(self, state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Finished,
                 budget: int, n: int) -> Draws:
        if n > self.width:
            raise ValueError(f"beam search returns at most its width; asked for {n} of {self.width}")
        return _beam_search(state, start, ops, transform, stopping, budget, n, self)


def _ranked(scores: jax.Array, k: int, boundaries: bool, *cutoffs: int):
    """`lax.top_k(scores, k)`'s values and indices, and where `boundaries`, at the k-th score and at each of
    `cutoffs` (a count the search keeps of these too), the last score kept and the next, `[..., cuts, 2]`,
    else None; the next -inf where it is a dead slot's (`DEAD`, an empty completed slot or a beam no longer
    scored), which no live hypothesis is near, or where the ranking keeps every score, passing none over."""
    if not boundaries:
        return (*lax.top_k(scores, k), None)
    ranked = min(max((k, *cutoffs)) + 1, scores.shape[-1])
    values, index = lax.top_k(scores, ranked)
    pairs = []
    for cut in (k, *cutoffs):
        kept = values[..., min(cut, ranked) - 1]
        passed = values[..., cut] if cut < ranked else jnp.full_like(kept, -jnp.inf)
        pairs.append(jnp.stack([kept, jnp.where(passed > DEAD / 2, passed, -jnp.inf)], axis=-1))
    return values[..., :k], index[..., :k], jnp.stack(pairs, axis=-2)


def _beam_rows(parent, prompts: int, width: int):
    """Cache rows of a `[prompts, count]` parent-beam index."""
    return (parent + jnp.arange(prompts)[:, None] * width).reshape(-1)


def _beam_continue(beams: StepState, parents, tokens, real, prompts: int, width: int):
    """The `width` beams the step carries on with, `parents` and `tokens` `[prompts, width]`: each child's
    parent row, which the child's decode state is gathered from as its token is fed (`regrouped_advance`),
    its sampling state gathered from its parent's and its token committed, and the tokens."""
    selected = tokens.reshape(-1)
    rows = _beam_rows(parents, prompts, width)
    beams = jax.tree.map(lambda leaf: jnp.take(leaf, rows, axis=0), beams)
    return rows, beams.commit(selected, real), selected


def _live_beyond(order, scores, raw, beams: StepState, stopping: Finished, asked, first, closed, *,
                 width: int, keep: int, vocab: int, prompts: int, boundaries: bool):
    """The `width` best continuations no criterion ends, over every one of the live beams' `scores`
    `[prompts, width * vocab]` in their `order` (descending), read a `keep` block at a time while a prompt
    holds fewer (a slot none fills keeps the best of the first block at `DEAD`): each's flat index, score
    and raw log probability (`raw`, as `scores`), and where `boundaries` asks, the last live score kept and
    the next passed over (-inf where none). The first block is the step's candidates as it evaluated them
    (`first`, those of them live); no block is read past it for a prompt `closed` (a length cut, or the
    budget's end, which ends each of its continuations alike) or one whose continuations left are dead, the
    rest asking the criteria that end a beam by what it holds (`Finished.ended_by`). For criteria without a
    count of the ids they end a beam on (`Finished.counted`), whose ends no block of fixed size bounds."""
    pool = scores.shape[1]
    blocks = -(-pool // keep)
    order = jnp.pad(order, ((0, 0), (0, blocks * keep - pool)), constant_values=pool)
    held = jnp.pad(scores, ((0, 0), (0, 1)), constant_values=DEAD)

    def placed(carry, taken, score, live):
        # The block's live continuations into the slots left, in order; the first past them noted.
        at, index, count, passed, seeking = carry
        live = live & (score > DEAD / 2) & seeking[:, None]
        place = count[:, None] + jnp.cumsum(live, axis=1, dtype=jnp.int32) - 1
        index = jax.vmap(lambda row, into, put, taken: row.at[jnp.where(put, into, width)].set(
            taken, mode="drop"))(index, place, live & (place < width), taken)
        over = live & (place == width)
        passed = jnp.where(jnp.any(over, axis=1), jnp.max(jnp.where(over, score, -jnp.inf), axis=1), passed)
        count = jnp.minimum(count + jnp.sum(live, axis=1, dtype=jnp.int32), width)
        # Sorted, a block ending dead leaves none live after it.
        wanted = (count < width) | (boundaries & (passed == -jnp.inf))
        return at + 1, index, count, passed, seeking & (score[:, -1] > DEAD / 2) & wanted

    def block(carry):
        taken = lax.dynamic_slice_in_dim(order, carry[0] * keep, keep, axis=1)
        parent, token = taken // vocab, (taken % vocab).astype(jnp.int32)
        rows = jax.tree.map(lambda leaf: jnp.take(leaf, _beam_rows(jnp.minimum(parent, width - 1), prompts,
                                                                    width), axis=0), beams)
        flat = token.reshape(-1)
        ends = stopping.ended_by(rows.commit(flat, asked.reshape(-1)), flat).reshape(prompts, keep)
        return placed(carry, taken, jnp.take_along_axis(held, taken, axis=1), ~(ends & asked))

    def more(carry):
        at, *_, seeking = carry
        return (at < blocks) & jnp.any(seeking)

    opened = (jnp.int32(0), order[:, :width], jnp.zeros((prompts,), jnp.int32),
              jnp.full((prompts,), -jnp.inf, scores.dtype), ~closed)
    candidates = order[:, :keep]
    _, index, count, passed, _ = lax.while_loop(
        more, block, placed(opened, candidates, jnp.take_along_axis(held, candidates, axis=1), first))
    score = jnp.where(jnp.arange(width)[None, :] < count[:, None], jnp.take_along_axis(held, index, axis=1),
                      DEAD)
    bound = jnp.stack([score[:, width - 1], passed], axis=-1)[:, None, :] if boundaries else None
    return index, score, jnp.take_along_axis(raw, index, axis=1), bound


def _completed(done: Completed, search: Beam, top, extending, position: int, *,
               best, hit, ended, tokens, raw) -> tuple[Completed, jax.Array | None]:
    """The `width` best completed hypotheses, after this step's arrivals, and their ranking's boundary scores
    where the search reports them (`_ranked`).

    A candidate joins the set at its length-penalized score, and only the
    ones a criterion ended this step, in the live half of the ranking, can
    join at all. `early_stopping` True stops recording once every slot is
    full, and a prompt that is no longer worth extending records nothing.
    """
    (prompts, keep), width = best.shape, search.width
    normalized = best / jnp.power(position + 1.0, search.length_penalty)
    blocked = jnp.all(done.flag, axis=-1, keepdims=True) & (search.early_stopping is True)
    normalized = normalized + (blocked | ~extending).astype(jnp.float32) * DEAD
    normalized = normalized + (~(hit & top)).astype(jnp.float32) * DEAD
    merged = jnp.concatenate([done.score, normalized], axis=1)
    _, order, boundary = _ranked(merged, width, search.boundaries)
    return Completed(
        score=jnp.take_along_axis(merged, order, axis=1),
        tokens=gather_positions(jnp.concatenate([done.tokens, tokens], axis=1), order),
        raw=gather_positions(jnp.concatenate([done.raw, raw], axis=1), order),
        flag=jnp.take_along_axis(jnp.concatenate([done.flag, hit & top], axis=1), order, axis=1),
        length=jnp.take_along_axis(
            jnp.concatenate([done.length,
                             jnp.full((prompts, keep), position + 1, jnp.int32)], axis=1),
            order, axis=1),
        terminated=jnp.take_along_axis(
            jnp.concatenate([done.terminated, ended & top], axis=1), order, axis=1)), boundary


class _BeamCarry(NamedTuple):
    """The live beams, their model state and scores, and the completed hypotheses."""

    state: DecoderState
    beams: StepState
    live: jax.Array
    drawn: jax.Array
    scored: jax.Array
    extending: jax.Array
    done: Completed


def _beam_search(state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Finished, budget: int, n: int, search: Beam) -> Draws:
    """`Beam`'s scan: one step per position, keeping `width` live beams.

    The carry is the model state, the beams' `StepState`, each beam's running
    score, the tokens and raw log probabilities drawn so far, whether the
    prompt is still worth extending, and the completed set.
    """
    prompts, width, keep = start.rows, search.width, search.kept(stopping.ending_ids)
    penalty, never = search.length_penalty, search.early_stopping == "never"
    real = jnp.repeat(start.active, width)
    # The request's own budget, which the scan's `budget` trips can exceed:
    # a hypothesis ends at it and none longer is recorded.
    limit = start.budgets()[:, None]
    top = (jnp.arange(keep) < width)[None, :]

    def step(carry: _BeamCarry, position):
        best, index, chosen, vocab, ranked, (scores, raw) = _beam_candidates(
            carry.state, carry.beams, transform, carry.live, real, carry.extending, prompts, width, keep,
            search.boundaries)
        order = None
        if not stopping.counted:
            # Every continuation ranked once, its first `keep` the step's candidates, which `_live_beyond`
            # reads on from.
            order = jnp.argsort(-scores, axis=-1, stable=True)
            index = order[:, :keep]
            best, chosen = (jnp.take_along_axis(held, index, axis=1) for held in (scores, raw))
        parent, token = index // vocab, (index % vocab).astype(jnp.int32)

        branch = _beam_rows(parent, prompts, width)
        candidates = jax.tree.map(lambda leaf: jnp.take(leaf, branch, axis=0), carry.beams)
        flat = token.reshape(-1)
        committed = candidates.commit(flat, jnp.repeat(start.active, keep))
        asked = jnp.repeat(start.active, keep).reshape(prompts, keep)
        ended = stopping.ended_by(committed, flat).reshape(prompts, keep) & asked
        cut = stopping.cut_by(committed, flat).reshape(prompts, keep) & asked
        hit = ended | cut | (position + 1 >= limit)

        grown = jnp.take(carry.drawn, branch, axis=0).reshape(prompts, keep, budget)
        grown = grown.at[:, :, position].set(token)
        traced = jnp.take(carry.scored, branch, axis=0).reshape(prompts, keep, budget)
        traced = traced.at[:, :, position].set(chosen)

        if stopping.counted:
            alive = best + hit.astype(jnp.float32) * DEAD
            _, forward, kept = _ranked(alive, width, search.boundaries)
            parents, tokens = gather_positions(parent, forward), gather_positions(token, forward)
            live, raws = gather_positions(alive, forward), gather_positions(chosen, forward)
        else:
            # A length cuts each of a row's continuations alike, as the budget's end does.
            closed = jnp.any(cut, axis=1) | (position + 1 >= limit)[:, 0]
            flat, live, raws, kept = _live_beyond(
                order, scores, raw, carry.beams, stopping, asked, ~hit, closed, width=width, keep=keep,
                vocab=vocab, prompts=prompts, boundaries=search.boundaries)
            parents, tokens = flat // vocab, (flat % vocab).astype(jnp.int32)
        rows, beams, selected = _beam_continue(carry.beams, parents, tokens, real, prompts, width)

        searching = carry.extending & (position < limit)
        done, completed = _completed(carry.done, search, top, searching, position,
                                     best=best, hit=hit, ended=ended, tokens=grown, raw=traced)

        # `never` estimates the best score still reachable from the whole
        # budget where the penalty rewards length; otherwise from here.
        reach = limit.astype(jnp.float32) if never and penalty > 0 else (position + 1.0)
        worst = jnp.where(done.flag, jnp.min(done.score, axis=1, keepdims=True), DEAD)
        extending = carry.extending & jnp.any(live[:, :1] / jnp.power(reach, penalty) > worst,
                                axis=-1, keepdims=True)
        # The reparented rows' state, gathered and stepped in one call: a scanned run's layers each gather
        # their slices of its bank and step them in place (`donated_state`), the loop carrying the bank
        # whole, no copy of it (row 14271); an unrolled stack's layers write their next states apart, into
        # the buffers the loop carries, which their gather made states of their own, where stepped in place
        # on the gathered rows the loop copied each back. A run's bank holds its layers before its rows
        # (`kv_cache.row_axis`), whichever way the stack came to scan.
        from dew.nn.kv_cache import row_axis

        banked = any(row_axis(path) for path, _ in jax.tree_util.tree_leaves_with_path(carry.state.cache))
        with donated_state() if banked else contextlib.nullcontext():
            state = regrouped_advance(ops, carry.state, rows, selected, real)
        drawn = jnp.take(carry.drawn, rows, axis=0).at[:, position].set(selected)
        scored = jnp.take(carry.scored, rows, axis=0).at[:, position].set(raws.reshape(-1))
        # The three are None together, where the search asks for no boundaries.
        boundary = None
        if ranked is not None and kept is not None and completed is not None:
            boundary = jnp.concatenate([ranked, kept, completed], axis=-2)
            boundary = boundary.at[..., 1].set(jnp.where(searching, boundary[..., 1], -jnp.inf))
        return _BeamCarry(state, beams, live, drawn, scored, extending, done), boundary

    initial = _beam_start(state, start, ops, prompts, width, budget)
    finished, boundaries = lax.scan(step, initial, jnp.arange(budget))
    return _beam_draws(finished.done, start, prompts, n, budget,
                       None if boundaries is None else jnp.repeat(jnp.moveaxis(boundaries, 0, 1), n, axis=0),
                       recorded_head(transform))


def _beam_candidates(state: DecoderState, beams: StepState, transform, live, real, extending,
                     prompts: int, width: int, keep: int, boundaries: bool):
    """The best `keep` continuations of the live beams, over all of them.

    Returns each candidate's running score, the flat `beam * vocab` index it
    came from, the model's own log probability of its token, the
    vocabulary that index is read against, and the ranking's boundary scores
    where `boundaries` asks for them (`_ranked`). A beam that is real, still scored
    and worth extending has to hold a distribution; one that is not is
    refused rather than searched.
    """
    genuine = real.reshape(prompts, width) & (live > DEAD / 2) & extending
    checkify.check(jnp.all(wellformed(state.logits.astype(jnp.float32)).reshape(
        prompts, width) | ~genuine),
        "the model produced a live beam without a distribution to score")
    raw = categorical.log_probs(state.logits)
    scores = transform(beams, raw)
    checkify.check(jnp.all(wellformed(scores).reshape(prompts, width) | ~genuine),
                   "the transform chain left a live beam without a distribution to search")
    vocab = scores.shape[-1]
    # The candidates' first `width`, which the completed set admits its arrivals from, a cutoff too.
    every = (scores.reshape(prompts, width, vocab) + live[:, :, None]).reshape(prompts, width * vocab)
    best, index, boundary = _ranked(every, keep, boundaries, width)
    raw = raw.reshape(prompts, width * vocab)
    return best, index, jnp.take_along_axis(raw, index, axis=1), vocab, boundary, (every, raw)


def _beam_start(state: DecoderState, start: StepState, ops: DecodeOps, prompts: int,
                width: int, budget: int) -> _BeamCarry:
    """The carry the search scans from: `width` copies of each prompt.

    Only beam zero starts alive, so the first step's continuations all come
    from the one prefilled row and the search does not begin by scoring
    `width` copies of the same distribution. Scores and log probabilities
    are held as the categorical computes them (`categorical.widened`), a
    float64 model's in float64.
    """
    scored = categorical.widened(state.logits).dtype
    return _BeamCarry(
        ops.reindex(state, jnp.repeat(jnp.arange(prompts), width)),
        jax.tree.map(lambda leaf: jnp.repeat(leaf, width, axis=0), start),
        jnp.broadcast_to(jnp.where(jnp.arange(width) == 0, 0.0, DEAD).astype(scored), (prompts, width)),
        jnp.zeros((prompts * width, budget), jnp.int32),
        jnp.zeros((prompts * width, budget), scored),
        jnp.ones((prompts, 1), bool),
        Completed(jnp.full((prompts, width), DEAD, scored),
                  jnp.zeros((prompts, width, budget), jnp.int32),
                  jnp.zeros((prompts, width, budget), scored),
                  jnp.zeros((prompts, width), bool),
                  jnp.zeros((prompts, width), jnp.int32),
                  jnp.zeros((prompts, width), bool)))


def _beam_draws(done: Completed, start: StepState, prompts: int, n: int, budget: int,
                boundaries: jax.Array | None, head: int) -> Draws:
    """The best `n` completed hypotheses per prompt, as output rows, with the search's `boundaries`; where
    `head` asks, each slot's head that of a search's pick, its one token (`Head.point`)."""
    lengths = jnp.where(start.active[:, None], done.length, 0)[:, :n]
    valid = (jnp.arange(budget)[None, None, :] < lengths[:, :, None]).reshape(prompts * n, budget)
    tokens = done.tokens[:, :n].reshape(prompts * n, budget)
    return headed(Draws(tokens, valid, jnp.zeros((prompts * n, budget), jnp.float32),
                        jnp.where(valid, done.raw[:, :n].reshape(prompts * n, budget), 0.0),
                        (done.terminated[:, :n] & start.active[:, None]).reshape(prompts * n), boundaries),
                  Head.point(tokens, head).kept(valid) if head else None)


class _Speculating:
    """What a speculative strategy's call is, a chain's (`Speculative`) or a tree's (`TreeSpeculative`):
    its drafter refused where the model has none (`refused`), then each continuation's loop of blocks
    (`_speculate`)."""

    def __call__(self, state: DecoderState, start: StepState, ops: DecodeOps,
                 transform: Callable[[StepState, jax.Array], jax.Array],
                 stopping: Callable[[StepState, jax.Array], Finish],
                 budget: int, n: int) -> Draws:
        assert isinstance(self, Speculative | TreeSpeculative)
        self.refused(ops)
        return continuations(start, n, lambda drawn: _speculate(
            state, drawn, ops, transform, stopping, budget, self))


@struct.dataclass
class Speculative(_Speculating):
    """Drafts with the model's prediction depths or block drafter, and verifies with the model itself.

    The acceptance rule is algorithm 1 of arXiv 2211.17192, as
    `_speculative_sampling` in Transformers 5.16.1 applies it. The first
    candidate of a block is an ordinary target draw, so it is always
    accepted. The model's prediction depths chain the remaining candidates
    from the target's last hidden state and each candidate's embedding, as
    vLLM's `Qwen3_5MultiTokenPredictor` does. A block drafter (DeepSeek-V4.1's
    DSpark) instead drafts all the candidates after the first in one pass,
    drawing each from its position's logits as the pass reaches it.

    A proposed token `x` is accepted with probability `min(1, p(x) / q(x))`,
    where `p` is the target's post-transform distribution and `q` is the
    draft's actual one, compared as a log ratio. At the first rejection, the
    replacement is drawn from the normalized positive part of `p - q`, and a
    block with nothing rejected draws a bonus token from `p`. So the emitted
    tokens have exactly the distribution `Sample` would give them, token for
    token, though not the same draws at one seed.

    Every emitted token, including a replacement or a bonus, records the
    target's post-transform log probability as its behaviour log probability
    and the model's own log probability as its raw value. The draft's `q`,
    the acceptance probability and the residual are never recorded, because
    none of them is the distribution the emitted token came from.

    Each iteration feeds `block` tokens (at least 2), so every collective
    keeps the same size: the token the row emitted last and has not fed (its
    last block's replacement or bonus, `DecoderState.pending`), or a row's
    first block its target draw, then the drafted candidates after it, in one
    verify of the target. The verify keeps every recurrent state after each
    token it feeds (`dew.nn.kv_cache.staged`), a running summary no cursor can
    rewind, and the block keeps them after its accepted tokens and sets its
    cursors back (`DecodeOps.commit`), its emitted last token the next block's
    first; the prediction depths' caches are reseeded over the accepted
    tokens from the verify's states. A row's first block emits two tokens or
    more and every later one one or more, unless the budget or a criterion
    ends the row, so `budget - 1` iterations bound the loop.

    `confidence` stops the draft after the first candidate to which the
    draft itself gives a probability below `confidence`, as the reference's
    `ConfidenceCriteria` does. The later candidates are still computed, at
    the same shapes, but cannot be accepted. Calling the strategy on a model
    that has neither prediction depths nor a block drafter raises
    `ValueError`.

    `draft_passes` drafts with a looped model itself (LoopSpec, arXiv
    2609.17184, without its pipeline): each candidate drawn from the model
    run through its loop's first `draft_passes` passes and the layers after
    it (`DecodeOps.shallow`), the distribution an exit after those passes
    reads. A pass computes as it does in the full model, so the draft's
    cached keys of those passes are those the verify writes; the verify runs
    from the state before the draft, whose own state it discards. None drafts
    with the prediction depths or the block drafter.

    `price` is what one more token of a block costs, drafted and verified, as a
    share of a block of one token (`Server.draft_price` reads it off a server's
    compiled steps). Each row then drafts as deep as its own blocks have paid
    for: one candidate further while the chance it is kept, from those the row's
    earlier blocks kept, buys tokens at the rate the block draws them without
    it (`draft_depth`), at most one deeper a block. The depth is the row's own
    history's alone, so a request draws the same tokens whatever rows it is
    served beside, and a server steps blocks as wide as its deepest row
    (`dew.inference.serving_kernel.Dense.width`). 0 drafts `block - 1`
    candidates in every block.

    `schedule` shortens the blocks of many rows, by pairs `(rows, block)`,
    the fewest rows first: from `rows` rows on, a step feeds each at most
    `block` tokens, and below the first pair's, `Speculative.block`. A step of
    a few rows has compute to spare for a longer draft, where in one of many
    each candidate turned down is work another row waits for. A server counts
    the rows it serves as it steps, a lone call those of its batch; a row
    under a `price` too drafts no deeper than either says. A greedy request
    draws the same tokens at any schedule. A sampled one draws from the same
    distribution, and which tokens its key gives depends on how its blocks
    were cut, so on the rows it was served beside.

    `share_selection` has a prediction depth of a sparse layer
    (`dew.nn.qsa`) choose the keys a draft reads once a block: the first step
    it drafts ranks its cache's windows, and each later one it drafts, a
    block being longer than the model has depths, reads what that kept and
    the tokens it was fed since. A draft proposes other candidates by it than
    by a choice of its own at every step, which the verify holds to the
    target's distribution all the same: the target's own queries each choose
    their keys, as in a decode of one token a step. A model none of whose
    prediction depths is sparse is refused it.
    """

    block: int = struct.field(pytree_node=False, default=4)
    confidence: float = struct.field(pytree_node=False, default=0.0)
    draft_passes: int | None = struct.field(pytree_node=False, default=None)
    price: float = struct.field(pytree_node=False, default=0.0)
    schedule: tuple[tuple[int, int], ...] = struct.field(pytree_node=False, default=())
    share_selection: bool = struct.field(pytree_node=False, default=False)

    def __post_init__(self) -> None:
        if type(self.block) is not int or self.block < 2:
            raise ValueError("a speculative block proposes at least two candidates")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence is a probability")
        if not (0.0 <= self.price < math.inf):
            raise ValueError("price is a share of a one-token block's cost, zero or more")
        if self.draft_passes is not None and (type(self.draft_passes) is not int or self.draft_passes < 1):
            raise ValueError("draft_passes counts the loop's passes a draft runs, one at least")
        # A plan is a static argument of its programs, so its pairs hash however they were listed.
        object.__setattr__(self, "schedule", tuple((rows, block) for rows, block in self.schedule))
        counts = [1, *(rows for rows, _ in self.schedule)]
        if sorted(set(counts)) != counts or not all(1 <= block <= self.block for _, block in self.schedule):
            raise ValueError("a schedule is pairs (rows, block), each of more rows than the one before and "
                             f"the first of two at least, their blocks from 1 to {self.block} tokens: "
                             f"{self.schedule}")
        if self.share_selection and self.draft_passes is not None:
            raise ValueError("share_selection is a prediction depth's choice of keys, and a draft of the "
                             "loop's own passes (draft_passes) runs none")

    def scheduled(self, rows: int) -> int:
        """The most tokens a block feeds each of `rows` rows that step together (`schedule`)."""
        return next((block for least, block in reversed(self.schedule) if rows >= least), self.block)

    def fed(self, rows: jax.Array) -> jax.Array:
        """`scheduled` of a count the device holds."""
        least, blocks = zip((0, self.block), *self.schedule, strict=True)
        return jnp.asarray(blocks)[jnp.searchsorted(jnp.asarray(least), rows, side="right") - 1]

    def refused(self, ops: DecodeOps) -> None:
        """Refuse a model with no draft or no verify (`refuse_undrafted`), a draft of a loop's first passes
        (`draft_passes`) of a model that loops none of its layers, or a shared selection
        (`share_selection`) of one whose prediction depths choose no keys, or that drafts with a block
        drafter."""
        if self.draft_passes is None:
            refuse_undrafted(ops)
            if self.share_selection and not ops.selects:
                raise ValueError("share_selection is a sparse prediction depth's choice of keys (a "
                                 "qsa_attention mixer's), and this model drafts with none")
        elif ops.verify is None or ops.shallow is None:
            raise ValueError("a draft of the loop's first passes (draft_passes) drafts with a model that "
                             "loops its layers, and this model loops none: draft with its prediction depths "
                             "or block drafter (draft_passes=None)")

    @property
    def emits(self) -> int:
        """The most tokens a block emits a row: its candidates and the one after them."""
        return self.block + 1

    def blocks(self, ops: DecodeOps, budget: int) -> int:
        """The most blocks a row draws `budget` tokens in: its first emits two, every later one one at least,
        a block it walks across the model's cache rebuild in (`block_step`) among them."""
        del ops
        return max(budget - 1, 1)

    def stepped(self, state: DecoderState, step: StepState, terminated: jax.Array, ops: DecodeOps,
                transform, stopping, budget: int | jax.Array) -> Block:
        """One block (`block_step`), as wide as its batch's rows are scheduled."""
        return block_step(state, step, terminated, self, ops, transform, stopping, budget,
                          width=self.scheduled(step.rows))


def refuse_undrafted(ops: DecodeOps) -> None:
    """Refuse a decode that has nothing to draft with: speculative blocks (`block_step`) draft with the
    model's prediction depths or its block drafter, and verify with the model."""
    depths = ops.propose is not None and ops.embed is not None and ops.depths
    if ops.verify is None or not (depths or ops.draft is not None):
        raise ValueError("speculative decoding drafts with the model's prediction depths or "
                         "its block drafter, and this model has neither; load a checkpoint "
                         "with MTP or DSpark weights or choose another strategy")


def drafting_state(state: DecoderState, strategy: _Speculating | None) -> DecoderState:
    """`state` as a decode under `strategy` carries it from its prefill on: where it drafts speculative
    blocks (`Speculative`, `TreeSpeculative`), its rows holding no token unfed yet (`DecoderState.pending`,
    -1), so every block's carry is one structure; as it is otherwise, an ordinary decode holding no such
    leaf. The one initializer a prefill's owner calls, a server's admission and free slots included (row
    17578: rows a loop's first passes drafted for were seated holding none)."""
    if not isinstance(strategy, _Speculating) or state.pending is not None:
        return state
    rows = state.logits.shape[0]
    opening = opening_acceptance(strategy)
    return dataclasses.replace(
        state, pending=jnp.full((rows,), -1, jnp.int32),
        acceptance=None if opening is None else jnp.broadcast_to(jnp.asarray(opening), (rows, 3)))


RECALLED = 0.9
"""How much of a row's count of kept and tested candidates each block after them leaves (`draft_depth`): the
last ten blocks or so decide its depth, and a row that stopped drafting forgets why and tries again."""


HELD = -1.0
"""The count of tested candidates of a row whose blocks each draft the depth it holds, whatever they keep and
whatever a draft costs, as every block of a step timed at a width does (`Server.draft_price`)."""


def draft_depth(kept: ArrayLike, tested: ArrayLike, plan: Speculative, xp: ModuleType = jnp):
    """The tokens a row's block feeds, from 1 to `plan.block`, whose blocks kept `kept` of the `tested`
    candidates (`[rows]`): its first token, and each candidate after it while that pays. A candidate is kept
    with probability `(kept + 1) / (tested + 2)` where every one before it is (the mean of a uniform prior
    after those trials), so a block of `n` tokens is expected to emit `1 + c + ... + c ** (n - 1)`, at a cost
    of `1 + (n - 1) * price` of a one-token block's: one more token is worth drafting while it emits more for
    its own price than the block does for its. Computed in `xp`, NumPy where a host asks."""
    chance = (xp.asarray(kept, xp.float32) + 1) / (xp.asarray(tested, xp.float32) + 2)
    depth = xp.ones(chance.shape, xp.float32)
    deeper, reached, emitted = xp.ones(chance.shape, bool), chance, xp.ones(chance.shape, xp.float32)
    for tokens in range(1, plan.block):
        deeper = deeper & (reached * (1 + (tokens - 1) * plan.price) >= plan.price * emitted)
        depth, emitted, reached = depth + deeper, emitted + reached, reached * chance
    return depth


def least_draft(plan: Speculative) -> int:
    """The depth after rejecting every offer forever. Each block tests at most one more candidate
    than it keeps (`_learned`), so even their discounted counts differ by at most this geometric sum."""
    return int(draft_depth(0.0, 1 / (1 - RECALLED), plan, np))


def opening_acceptance(strategy: Strategy | None) -> np.ndarray | None:
    """A row's `DecoderState.acceptance` before its first block `[3]`, on the host; None for a plan that
    prices no draft."""
    if not isinstance(strategy, Speculative) or not strategy.price:
        return None
    return np.array([0, 0, draft_depth(0.0, 0.0, strategy, np)], np.float32)


def _learned(acceptance: jax.Array, plan: Speculative, matched: jax.Array, offered: jax.Array,
             active: jax.Array) -> jax.Array:
    """`acceptance` after a block that kept `matched` of the tokens it fed, its first among them, having been
    `offered` as many: it tested the kept candidates and the first it turned down. A row deepens by one token
    a block at most, so a server knows how wide the blocks it has not read yet run. One that holds its depth
    (`HELD`) learns nothing."""
    kept, tested, depth = (acceptance[:, column] for column in range(3))
    kept = RECALLED * kept + (matched - 1)
    tested = RECALLED * tested + jnp.minimum(matched, offered - 1)
    learned = jnp.stack([kept, tested, jnp.minimum(draft_depth(kept, tested, plan), depth + 1)], axis=1)
    return jnp.where((active & (acceptance[:, 1] != HELD))[:, None], learned, acceptance)


def _coordinates(state: DecoderState, step: StepState, slots: jax.Array, held: jax.Array | None = None
                 ) -> jax.Array:
    """The logical coordinate of each slot a block may feed, its first the row's pending token where it
    holds one (`held`, `DecoderState.pending`), which its history counts and its cache does not.

    Without supplied coordinates the count of real tokens is what the cache
    assigns; a drawn token sits at the same coordinate on every axis.
    """
    base = step.total() if state.positions is None else state.positions
    if state.positions is None and held is not None:
        base = base - held.astype(base.dtype)
    return base[:, None] + slots


class _Best(NamedTuple):
    """What a chain of the argmax alone (`LogitsChain.likeliest`) draws of each row's distribution and all a
    block reads of it (`categorical.likeliest`): its likeliest `token`, that one's log probability (`raw`)
    and whether the row holds a distribution (`sound`)."""

    token: jax.Array
    raw: jax.Array
    sound: jax.Array


class _Drafted(NamedTuple):
    """What one drafting pass leaves for the verification that follows it.

    `candidates` is the block's proposed tokens, `opening` the target's
    distribution the first was drawn from, or its `_Best` where the chain
    draws that alone, `drafts` the scores after the chain
    the draft drew each candidate after it from, over the vocabulary or the few tokens the chain keeps
    (`decoding.Kept`), `likelihoods` the log probability
    it drew each with, and `steps` the `StepState` at each slot. `offered`
    marks the candidates the confidence criterion still let the draft make,
    and `ending` whether a stopping criterion fired on each of them. `state`
    is the one the block verifies and reseeds from (`block_step`): the one
    before the draft, over the slots the draft wrote (`pooled_as`). Those lie
    past each row's cursor, where the verify writes its own, and the keys and
    values of a paged server's every row were copied to keep them as they were.
    """

    candidates: list[jax.Array]
    opening: jax.Array | _Best
    drafts: list[jax.Array | Kept]
    likelihoods: list[jax.Array]
    steps: list[StepState]
    offered: list[jax.Array]
    ending: list[jax.Array]
    state: DecoderState


class _Chain(NamedTuple):
    """Where a draft stands before its next candidate: the state it drafts from and the `hidden` state its
    last step left, the last `token` it proposed and the `step` past it, the rows still drafting (`live`)
    and those whose every candidate so far the confidence criterion let stand (`sure`)."""

    drafting: DecoderState
    hidden: jax.Array | None
    token: jax.Array
    step: StepState
    live: jax.Array
    sure: jax.Array


class _Candidate(NamedTuple):
    """One drafted candidate (`_Drafted`, by its fields' names): the `StepState` at its slot, whether the
    criteria `ended` a row at the token before it, the token, what the draft drew it from and with which log
    probability, and the rows whose draft it is."""

    step: StepState
    ended: jax.Array
    token: jax.Array
    draft: jax.Array | Kept
    likelihood: jax.Array
    offered: jax.Array


def _drafted(plan: Speculative, ops: DecodeOps, state: DecoderState, step: StepState,
             keys: jax.Array, base: jax.Array, active: jax.Array, budget: int | jax.Array,
             transform, stopping, pending: jax.Array, block_size: int, most: jax.Array | None) -> _Drafted:
    """One block's `block_size` candidates: the row's pending token (`DecoderState.pending`, -1 for none),
    which its history holds, or an ordinary target draw, then the draft's, chained through the prediction
    depths or drawn as a block drafter's pass reaches each position, the row's `most` at most where given."""
    held = pending >= 0
    origin = step.step - held.astype(jnp.int32)

    def after(at: int | jax.Array, before: StepState, ended: jax.Array | None = None) -> StepState:
        """`before`, the state past `at` candidates, its `active` the rows whose request draws the token
        there, by the budget and the criteria: what the chain reads of a row whoever proposes its token, the
        target drawing where its draft stopped short among them (row 19431)."""
        drawing = before.active & active & (origin + at < budget)
        return dataclasses.replace(before, active=drawing if ended is None else drawing & ~ended)

    opening = after(0, dataclasses.replace(step, active=active))
    logits, best = state.logits.astype(jnp.float32), _likeliest(transform)
    first = _Best(*categorical.likeliest(logits)) if best else transform(opening, logits)
    # A row holding its pending token draws none at the opening: its logits are those before the token, which
    # its history already holds (row 17289's review); it drafts on from it.
    token = jnp.where(held, pending, first.token if isinstance(first, _Best) else
                      select(keys[:, 0], first, opening.active & ~held))
    every = jnp.ones(step.rows, bool)
    # A pending token's history already holds it: the criteria that saw it last block see it again.
    chain = _Chain(dataclasses.replace(state, selection={}) if plan.share_selection else state, state.hidden,
                   token, opening.commit(token, active & ~held), opening.active, every)
    made: list[_Candidate] = []

    def reached(chain: _Chain, depth: jax.Array) -> tuple[_Chain, jax.Array]:
        """`chain` at `depth`, once the criteria saw the candidate before it, and where they ended a row: the
        rows still drafting are those drawing there, no deeper than each one's `most`."""
        ended = stopping(chain.step, chain.token).done
        there = after(depth, chain.step, ended)
        within = True if most is None else depth < most
        return chain._replace(step=there, live=chain.live & there.active & within), ended

    def drawn(chain: _Chain, ended: jax.Array, logits: jax.Array, key: jax.Array
              ) -> tuple[_Chain, _Candidate]:
        """The candidate `chain` comes to, drawn by `key` from the draft's logits for it; a row the chain
        leaves no draft token to draw (a ban of every token the draft offers) offers none from here."""
        wide = logits.astype(jnp.float32)
        if best:
            # The draft's likeliest token, all a block judged by the target's own reads of it (`_Best`).
            token, _, sound = categorical.highest_token(wide)
            drafting = chain.live & sound[:, 0]
            likelihood = jnp.zeros(token.shape, jnp.float32)
            offered = chain.sure & drafting
            candidate = _Candidate(chain.step, ended, token,
                                   Kept(token[:, None], jnp.zeros((token.shape[0], 1), jnp.float32)),
                                   likelihood, offered)
            return chain._replace(token=token, step=chain.step.commit(token, active), sure=offered), candidate
        kept = transform.kept(chain.step, wide) if isinstance(transform, LogitsChain) else None
        scores = transform(chain.step, wide) if kept is None else kept.scores
        drafting = chain.live & wellformed(scores)
        place = select(key, scores, drafting)
        token = place if kept is None else jnp.take_along_axis(
            kept.ids, place[:, None], axis=1)[:, 0].astype(place.dtype)
        likelihood, offered = categorical.token_log_probs(scores, place), chain.sure & drafting
        candidate = _Candidate(chain.step, ended, token, scores if kept is None else kept, likelihood,
                               offered)
        return chain._replace(token=token, step=chain.step.commit(token, active),
                              sure=offered & (jnp.exp(likelihood) >= plan.confidence)), candidate

    if block_size > 1 and plan.draft_passes is None and ops.draft is not None:
        def choose(index: int, logits: jax.Array) -> jax.Array:
            nonlocal chain
            if index + 1 >= block_size:
                return jnp.argmax(logits, axis=-1)
            chain, ended = reached(chain, jnp.asarray(index + 1))
            chain, candidate = drawn(chain, ended, logits, keys[:, index + 1])
            made.append(candidate)
            return candidate.token

        ops.draft(state, token, choose)
        if len(made) + 1 < block_size:
            raise ValueError(f"the model's block drafter proposes {len(made)} tokens a "
                             f"pass, fewer than a block of {block_size} candidates needs")
    elif block_size > 1:
        chain, made = _chained(plan, ops, chain, keys, base, block_size, reached, drawn)
    # Every candidate gets the real criterion, the last one included: a
    # block accepted whole must not draw its bonus behind a stop.
    last = stopping(chain.step, chain.token).done
    return _Drafted(
        [token, *(each.token for each in made)], first, [each.draft for each in made],
        [each.likelihood for each in made],
        [opening, *(each.step for each in made), after(block_size, chain.step, last)],
        [every, *(each.offered for each in made)], [*(each.ended for each in made), last],
        dataclasses.replace(state, cache=pooled_as(state.cache, chain.drafting.cache)))


def _chained(plan: Speculative, ops: DecodeOps, chain: _Chain, keys: jax.Array, base: jax.Array,
             block_size: int, reached: Callable[[_Chain, jax.Array], tuple[_Chain, jax.Array]],
             drawn: Callable[[_Chain, jax.Array, jax.Array, jax.Array], tuple[_Chain, _Candidate]]
             ) -> tuple[_Chain, list[_Candidate]]:
    """`chain` after the candidates of a block past its first, and each of them, one a step of the model: its
    prediction depths in turn, or its loop's own first passes (`Speculative.draft_passes`), from a state of
    which the verify reads the slots past its cursors alone, writing them first. A turn through the depths is
    one loop body, whatever the block, and depths held stacked (`DecodeOps.stacked`) one body a turn:
    unrolled, a program held each depth's block, or the loop's passes, once for every token drafted. Drafts
    that share the first turn's choice of keys (`Speculative.share_selection`) unroll: each adds the token it
    was fed to the keys the next reads, a state no loop carries."""
    period = ops.depths if plan.draft_passes is None else 1
    steps = (jnp.arange(1, block_size), jnp.moveaxis(keys[:, 1:block_size], 1, 0),
             jnp.moveaxis(base[:, :block_size - 1], 1, 0))

    def stepped(chain: _Chain, at: tuple, turn: Depth) -> tuple[_Chain, _Candidate]:
        depth, key, place = at
        chain, ended = reached(chain, depth)
        if plan.draft_passes is not None:
            assert ops.shallow is not None, "a draft of the loop's first passes runs the model through them"
            drafting, logits = ops.shallow(chain.drafting, chain.token, chain.live, plan.draft_passes)
            left = chain._replace(drafting=drafting)
        else:
            assert chain.hidden is not None, "a drafting pass reads the last hidden state"
            drafting, logits, hidden = _proposed(ops, chain.drafting, chain.hidden, chain.token, chain.live,
                                                 place, turn)
            left = chain._replace(drafting=drafting, hidden=hidden)
        return drawn(left, ended, logits, key)

    def cut(first: int, count: int) -> tuple:
        return jax.tree.map(lambda leaf: leaf[first:first + count], steps)

    def cycle(chain: _Chain, at: tuple) -> tuple[_Chain, tuple[_Candidate, ...]]:
        """The candidates at `at`, a turn's or its first few: each of the next depth."""
        count = at[0].shape[0]
        if ops.stacked and count > 1 and plan.draft_passes is None and not plan.share_selection:
            def deeper(held: tuple[_Chain, jax.Array], at: tuple[tuple, jax.Array]
                       ) -> tuple[tuple[_Chain, jax.Array], _Candidate]:
                chain, candidate = stepped(held[0], at[0], LoopDepth(held[1], at[1]))
                return (chain, held[1] + 1), candidate

            (chain, _), found = lax.scan(deeper, (chain, jnp.int32(0)), (at, jnp.arange(count)))
            return chain, tuple(jax.tree.map(operator.itemgetter(turn), found) for turn in range(count))
        made = []
        for turn in range(count):
            chain, candidate = stepped(chain, jax.tree.map(operator.itemgetter(turn), at), turn)
            made.append(candidate)
        return chain, tuple(made)

    made: list[_Candidate] = []
    turns = 0 if plan.share_selection else (block_size - 1) // period
    if turns > 1:
        chain, found = lax.scan(cycle, chain, jax.tree.map(
            lambda leaf: leaf.reshape(turns, period, *leaf.shape[1:]), cut(0, turns * period)))
        made += [jax.tree.map(operator.itemgetter(turn), each) for turn in range(turns) for each in found]
    while (left := block_size - 1 - len(made)) > 0:
        chain, found = cycle(chain, cut(len(made), min(period, left)))
        made += found
    return chain, made


def _proposed(ops: DecodeOps, drafting: DecoderState, hidden: jax.Array, token: jax.Array, live: jax.Array,
              place: jax.Array, depth: Depth) -> tuple[DecoderState, jax.Array, jax.Array]:
    """One candidate drafted through the model's prediction depth `depth` (`DecodeOps.propose`): its logits
    `[rows, V]`, after `token` `[rows]` at its coordinate `place` `[rows]` on the `live` rows, from the state
    `hidden` `[rows, F]` the target or the candidate before it left, with the drafting state and the hidden
    state it leaves the next: the depths in turn, as a chain's block (`_drafted`) and a tree's paths
    (`chain_tree`) both draft."""
    propose = ops.propose
    assert propose is not None, "a model without prediction depths proposes nothing"
    drafting, logits, produced = propose(drafting, hidden[:, None], token[:, None], None, live[:, None],
                                         place[:, None], depth, "draft")
    return drafting, logits[:, 0], produced[:, 0]


def chain_tree(ops: DecodeOps) -> DraftTree | None:
    """The tree drafter of a model that drafts chains (its prediction depths or its block drafter, as
    `refuse_undrafted` reads them), None for a model that drafts none. Every child is a pick: a node's
    `j`-th child is the `j`-th most probable token of the draft's logits after the node's path from the
    root, so a tree of one child a node is the chain a greedy draft proposes, and each child's `q` is
    its point mass (`TreeDraft.log_q` None), which the walk's recursive rejection takes one after another
    (`TreeSpeculative`). Every draft reads the state before the block and leaves it as it was.

    The prediction depths draft each node's children in one step from the state its own path left
    (`_proposed`), a node's children sharing their parent's step. A block drafter drafts a pass a chain,
    each candidate drawn as the pass reaches it, so each leaf's path is a pass of its own, picking its
    nodes' ranks; a node several leaves share is drafted alike on each, a pass reading nothing but its
    own picks."""
    depths = ops.propose is not None and ops.embed is not None and ops.depths
    if not (depths or ops.draft is not None):
        return None
    passes = ops.draft

    def draft(state: DecoderState, root: jax.Array, shape: TreeShape, keys: jax.Array,
              base: jax.Array) -> TreeDraft:
        # Every child is a pick, which draws nothing.
        del keys
        every = jnp.ones(root.shape[0], bool)
        tokens: dict[int, jax.Array] = {}

        def picked(logits: jax.Array, kids: Sequence[int]) -> None:
            """`kids`, a fed token's children in their order, each the pick of its rank in `logits`."""
            ranked = lax.top_k(logits, len(kids))[1].astype(jnp.int32)
            for rank, kid in enumerate(kids):
                tokens.setdefault(kid, ranked[:, rank])

        if passes is not None:
            for leaf in (node for node in range(shape.nodes) if not shape.children[node + 1]):
                path = shape.ancestry(leaf)

                def choose(index: int, logits: jax.Array, path: tuple[int, ...] = path) -> jax.Array:
                    if index >= len(path):
                        return jnp.argmax(logits, axis=-1)
                    # The fed token whose children these logits rank: the root's, then each path node's.
                    picked(logits, shape.children[0 if index == 0 else path[index - 1] + 1])
                    return tokens[path[index]]

                passes(state, root, choose)
                if path[-1] not in tokens:
                    raise ValueError(f"the model's block drafter proposes fewer tokens a pass than a tree "
                                     f"{len(path)} deep needs")
        else:
            assert state.hidden is not None, "a drafting pass reads the last hidden state"

            def descend(fed: int, drafting: DecoderState, hidden: jax.Array, token: jax.Array) -> None:
                """Draft fed token `fed`'s children (the root's 0, node `j`'s `1 + j`) after `token`, from
                the drafting state and hidden state its path left, then theirs."""
                kids = shape.children[fed]
                if not kids:
                    return
                depth = 1 if fed == 0 else int(shape.depths[fed - 1]) + 1
                drafting, logits, hidden = _proposed(ops, drafting, hidden, token, every,
                                                     base + (depth - 1), (depth - 1) % ops.depths)
                picked(logits, kids)
                for kid in kids:
                    descend(kid + 1, drafting, hidden, tokens[kid])

            descend(0, state, state.hidden, root)
        return TreeDraft(jnp.stack([tokens[node] for node in range(shape.nodes)], axis=1), None)

    return draft


def _taken(key: jax.Array, log_ratio: jax.Array) -> jax.Array:
    """Whether each row accepts a candidate whose target-over-draft log ratio is `log_ratio` `[rows]`: with
    probability `min(1, exp(log_ratio))`, each row its own key's uniform `key` `[rows]` whatever rows it is
    drawn beside (`counted`). The uniform is below one and may be zero, so one the target gives no chance, a
    ratio of -inf, is taken by none."""
    uniform = jax.vmap(jax.random.uniform)(counted(key))
    return jnp.log(uniform) < log_ratio


def _positive_part(p: jax.Array, q: jax.Array) -> jax.Array:
    """The normalized positive part of `p - q` over the last axis, the distribution a rejection draws from
    (arXiv 2211.17192, algorithm 1); a row with none left, the two alike to a rounding, keeps `p`."""
    residual = jnp.maximum(p - q, 0.0)
    weight = jnp.sum(residual, axis=-1, keepdims=True)
    return jnp.where(weight > 0, residual / jnp.where(weight > 0, weight, 1.0), p)


def less(target: jax.Array, draft: Kept, rows: jax.Array) -> jax.Array:
    """The scores of the positive part of `target`'s distribution `[rows, vocab]` less `draft`'s, which a
    rejected candidate is replaced by (arXiv 2211.17192, algorithm 1), on the `rows` that rejected one, up to
    a constant a row: `target`'s own at every token but the draft's few. A row that part leaves nothing of,
    the two alike to a rounding, keeps the target's. Where a mesh splits the vocabulary each shard corrects
    the draft's tokens it holds, where they lie."""
    def corrected(target: jax.Array, vocab, ids: jax.Array, scores: jax.Array, rows: jax.Array) -> jax.Array:
        def summed(counts: jax.Array) -> jax.Array:
            return counts if vocab is None else lax.psum(counts, vocab)

        peak, total, shifted = categorical.partition(target, vocab)
        each, slots = jnp.arange(target.shape[0])[:, None], in_shard(ids, vocab, target.shape[-1])
        own = slots != DROPPED
        at = each, jnp.where(own, slots, 0)
        held = summed(jnp.where(own, shifted[at], 0))
        left = jnp.maximum(held / total[:, None] - categorical.probabilities(scores), 0.0)
        # Left at a token of the draft's, or at one the target gives a chance beside them.
        given = summed(jnp.sum(shifted > 0, axis=-1))
        remains = jnp.any(left > 0, axis=-1) | (given > jnp.sum(held > 0, axis=-1))
        scale = (peak + jnp.log(total))[:, None]
        put = jnp.where(rows & remains[:, None], jnp.log(left) + scale, target[at])
        return target.at[each, slots].set(put, mode="drop")

    return where_they_lie(target, corrected, draft.ids, draft.scores, rows[:, None])


class _Scored(NamedTuple):
    """A token's likelihoods at one slot of a block: all the block keeps of the slot's two distributions but
    where a row ends (`_ended`), whatever support a chain leaves them (a top-k keeps every score tied at its
    cutoff, so no fixed count of tokens holds it)."""

    behavior: jax.Array
    """Its log probability `[rows]` under the target's distribution after the chain, which draws it."""
    raw: jax.Array
    """Its log probability `[rows]` under the model's own."""
    sound: jax.Array
    """Whether the model's own is a distribution `[rows]`."""

    @classmethod
    def of(cls, target: jax.Array, raw: jax.Array, token: jax.Array) -> _Scored:
        return cls(categorical.token_log_probs(target, token), categorical.token_log_probs(raw, token),
                   wellformed(raw))


def _slot_of[T](slots: Sequence[T], at: jax.Array) -> T:
    """Each row's entry `at` `[rows]` of a block's `slots`, one a slot, every leaf rows first."""
    def one(*leaves: jax.Array) -> jax.Array:
        return functools.reduce(
            lambda held, each: jnp.where((at == each[0])[(slice(None), *(None,) * (held.ndim - 1))],
                                         each[1], held),
            enumerate(leaves[1:], 1), leaves[0])

    return jax.tree.map(one, *slots)


def _matched(plan: Speculative, keys: jax.Array, scored: Sequence[_Scored], drafted: _Drafted,
             walking: jax.Array) -> tuple[jax.Array, jax.Array]:
    """How many of its candidates each row keeps, its first among them, and how many it was offered.

    A candidate the draft never offered was not rejected, so the block ends
    on an ordinary target draw there; only a rejected offer draws from the
    positive part of `p - q`, the distinction algorithm 1 rests on. A
    `walking` row keeps its first slot alone, offered none, and ends on the
    target's own draw after it, the walk's token (`block_step`).
    """
    rows = walking.shape[0]
    offered = 1 + sum((offer.astype(jnp.int32) for offer in drafted.offered[1:]), jnp.zeros(rows, jnp.int32))
    running, matched = ~walking, jnp.ones(rows, jnp.int32)
    for at, likelihood in enumerate(drafted.likelihoods, 1):
        ratio = scored[at].behavior - likelihood
        running = running & drafted.offered[at] & _taken(keys[:, plan.block + at], ratio)
        matched = matched + running
    return matched, jnp.where(walking, 1, offered)


def _ended(drafted: _Drafted, verified: jax.Array, matched: jax.Array, rejected: jax.Array, transform
           ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The distributions of the token that ends each row's block, formed at its last slot alone: the target's
    after its `matched` kept tokens, the model's own there, and the one the token is drawn from, the target's
    or, in a row that `rejected` a candidate, the logarithm of the positive part of the target's less the
    draft's, read of the draft's scores as it drew by them (`_Drafted.drafts`), no chain run over them again:
    where the draft kept a few tokens, the target's own but at those (`less`; row 19437). A block no row
    rejects in forms none."""
    names = ("tokens", "valid", "step", "active")
    held = dataclasses.replace(drafted.steps[0], **dict(zip(names, _slot_of(
        [tuple(getattr(each, name) for name in names) for each in drafted.steps], matched), strict=True)))
    raw = jnp.take_along_axis(verified, (matched - 1)[:, None, None], axis=1)[:, 0].astype(jnp.float32)
    target = transform(held, raw)
    if not drafted.drafts:
        return target, raw, target

    def residual(target: jax.Array) -> jax.Array:
        # A row that kept every candidate turned none down, and reads no draft here.
        draft = _slot_of(drafted.drafts, matched - 1)
        if isinstance(draft, Kept):
            return less(target, draft, rejected)
        part = _positive_part(categorical.probabilities(target), categorical.probabilities(draft))
        return jnp.where(rejected[:, None], jnp.log(part), target)

    return target, raw, lax.cond(jnp.any(rejected), residual, lambda target: target, target)


def _emission(matched: jax.Array, replacement: jax.Array, proposed: jax.Array, scored: Sequence[_Scored],
              last: _Scored, heads: Sequence[Head]) -> tuple[jax.Array, _Scored, Head | None]:
    """The block's tokens, `[rows, width + 1]`: each row's `matched` kept ones of `proposed` and the
    `replacement` after them; the likelihoods recorded for each, the target's post-transform and the model's
    own (`Speculative`), those of the kept (`scored`) and of the replacement (`last`); and where the chain
    records them, the target's likeliest tokens at each slot (`heads`), the distribution each token is drawn
    from as the walk draws it."""
    width = proposed.shape[1]
    kept = jnp.arange(width + 1)[None, :] < matched[:, None]
    emitted = jnp.where(kept, jnp.pad(proposed, ((0, 0), (0, 1))), replacement[:, None])
    recorded = jax.tree.map(
        lambda end, *slots: jnp.where(kept, jnp.stack([*slots, end], axis=1), end[:, None]), last, *scored)
    return emitted, recorded, jax.tree.map(lambda *slot: jnp.stack(slot, axis=1), *heads) if heads else None


class _Judged(NamedTuple):
    """What the target makes of a block's candidates: how many of them each row keeps, its first among them
    (`matched`), and how many it was `offered`; the token drawn after those it keeps (`replacement`); and at
    each of the block's `width + 1` slots the token `emitted`, the likelihoods `recorded` for it and, where
    the chain records them, its distribution's likeliest tokens (`head`)."""

    matched: jax.Array
    offered: jax.Array
    replacement: jax.Array
    emitted: jax.Array
    recorded: _Scored
    head: Head | None


def _judged(plan: Speculative, drafted: _Drafted, logits: jax.Array, verified: jax.Array,
            proposed: jax.Array, keys: jax.Array, transform, walking: jax.Array,
            draws: Callable[[jax.Array], jax.Array]) -> _Judged:
    """The block's `proposed` tokens tested against the target's distributions, that of its first slot by the
    state's `logits` and the rest by the `verified` ones (arXiv 2211.17192, algorithm 1), and the token after
    those kept drawn in the rows that `draws` says, by how many each keeps, draw one."""
    count_head = recorded_head(transform)
    if isinstance(drafted.opening, _Best):
        return _judged_by_best(drafted, drafted.opening, verified, proposed, walking, count_head)
    scored, heads = [], []
    for at, token in enumerate(drafted.candidates):
        raw = (logits if at == 0 else verified[:, at - 1]).astype(jnp.float32)
        target = drafted.opening if at == 0 else transform(drafted.steps[at], raw)
        scored.append(_Scored.of(target, raw, token))
        if count_head:
            heads.append(Head.of(target, count_head))
    matched, offered = _matched(plan, keys, scored, drafted, walking)
    target, raw, last = _ended(drafted, verified, matched, matched < offered, transform)
    replacement = select(keys[:, 2 * plan.block], last, draws(matched))
    return _Judged(matched, offered, replacement, *_emission(
        matched, replacement, proposed, scored, _Scored.of(target, raw, replacement),
        [*heads, Head.of(target, count_head)] if count_head else []))


def _judged_by_best(drafted: _Drafted, opening: _Best, verified: jax.Array, proposed: jax.Array,
                    walking: jax.Array, count_head: int) -> _Judged:
    """`_judged` where the chain draws the argmax of the model's own distribution: a candidate is kept while
    it is the target's likeliest token, `opening`'s at the first slot, and the token after those kept is the
    target's there. All the slots are drawn, scored and checked in the two walks `categorical.likeliest`
    takes of the verified logits, where a point mass a slot, two scores of it and a check each walked the
    vocabulary."""
    best = _Best(*(jnp.concatenate([first[:, None], rest], axis=1) for first, rest in zip(
        opening, categorical.likeliest(verified.astype(jnp.float32)), strict=True)))
    offers = jnp.stack(drafted.offered, axis=1)
    # The first slot is the target's own draw, or a pending token it drew a block ago.
    agreed = (offers & (proposed == best.token[:, :-1])).at[:, 0].set(True)
    matched = jnp.where(walking, 1, jnp.argmin(jnp.pad(agreed, ((0, 0), (0, 1))), axis=1).astype(jnp.int32))
    kept = jnp.arange(proposed.shape[1] + 1)[None, :] < matched[:, None]
    return _Judged(matched, jnp.where(walking, 1, jnp.sum(offers, axis=1, dtype=jnp.int32)),
                   jnp.take_along_axis(best.token, matched[:, None], axis=1)[:, 0],
                   jnp.where(kept, jnp.pad(proposed, ((0, 0), (0, 1))), best.token),
                   _Scored(jnp.zeros_like(best.raw), best.raw, best.sound),
                   Head.point(best.token, count_head) if count_head else None)


def _committed(block_size: int, step: StepState, emitted: jax.Array, terminated: jax.Array,
               budget: int | jax.Array, stopping, matched: jax.Array, held: jax.Array
               ) -> tuple[StepState, jax.Array, jax.Array, jax.Array]:
    """The `StepState` the block's kept slots leave, how many each row keeps,
    which rows ended, and which a criterion finished in this block.

    A row keeps its accepted prefix and the token after it, within its
    budget, but the first slot of a row whose pending token it holds (`held`),
    which the row emitted and committed last block. The criteria see the slots
    one at a time, each over the history it would have seen in an ordinary
    loop, and the row stops at the first slot one fires on. A row that ended or
    ran out of budget stops being active. The slots a row keeps are committed at
    once: no history between them is written where no criterion reads one.
    """
    active = step.active
    limit = jnp.where(active, jnp.minimum(matched + 1, budget - step.step + held.astype(jnp.int32)), 0)
    walked, live, ended, keeping = step, active, terminated, []
    for at in range(block_size + 1):
        keeping.append(live & (at < limit) & ((at > 0) | ~held))
        walked = walked.commit(emitted[:, at], keeping[at])
        fired = stopping(walked, emitted[:, at])
        ended, live = ended | (fired.ended & keeping[at]), live & ~(fired.done & keeping[at])
    walked = step.commit(emitted, jnp.stack(keeping, axis=1))
    walked = dataclasses.replace(walked, active=live & ~ended & (walked.step < budget))
    return walked, walked.step - step.step, ended, active & ~live


def _written(out: Draws, emitted: jax.Array, behavior: jax.Array, original: jax.Array, keep: jax.Array,
             step: StepState, index: jax.Array, terminated: jax.Array, head: Head | None = None) -> Draws:
    """`out` with each kept slot at its own response position, the row's next ones in order, so a block
    that emitted two tokens writes two columns and the rest of the block writes none, and the rows that
    ended so far."""
    landing = jnp.where(keep, step.step[:, None] + jnp.cumsum(keep, axis=1) - 1, DROPPED)

    def put(held, value):
        return held.at[index, landing].set(value, mode="drop")

    written = Draws(put(out.tokens, emitted), put(out.valid, value=True),
                    put(out.behavior_log_probs, behavior), put(out.raw_log_probs, original), terminated)
    return headed(written, None if head is None else Head(put(out.head_ids, head.ids),
                                                          put(out.head_log_probs, head.log_probs)))


class _SpeculativeCarry(NamedTuple):
    """The target state and accepted history, and the rows emitted so far, which rows ended included."""

    state: DecoderState
    step: StepState
    out: Draws


class Block(NamedTuple):
    """What one speculative block leaves (`block_step`): the target state after its emitted tokens, the
    `StepState` they leave, its `plan.block + 1` slots of tokens per row with both log probabilities
    each records, the slots each row keeps, which rows ended so far, which a criterion finished in
    this block, and how many candidates each row was `offered` and how many it `matched`, its first among
    both, none for a row that drew no block, and whether it took a `bonus` past them (`Survival`)."""

    state: DecoderState
    step: StepState
    tokens: jax.Array
    behavior: jax.Array
    raw: jax.Array
    kept: jax.Array
    terminated: jax.Array
    stopped: jax.Array
    head: Head | None = None
    """Each slot's target's likeliest tokens where its chain records them (`_emission`)."""
    offered: jax.Array | None = None
    matched: jax.Array | None = None
    bonus: jax.Array | None = None
    """All three None for a tree's block, whose candidates at a place are several."""


@dataclasses.dataclass(frozen=True)
class Survival:
    """What became of the speculative blocks some rows drew, on the host: how many (`blocks`), and at each
    place of a block, `[plan.block]`, how many were `offered` a candidate there, how many `tested` it
    against the target, `kept` it and `rejected` it. The first place holds the target's own token, kept
    untested; a place after a rejected one is offered and never tested, and `kept / tested` is a place's
    acceptance given the places before it. `bonus` counts the blocks whose row took a token the target drew
    after every candidate it was offered, which one a budget or a criterion ended among them did not, and
    `emitted` the tokens the rows took, fewer than the kept ones where a row ended so."""

    blocks: int
    offered: np.ndarray
    tested: np.ndarray
    kept: np.ndarray
    rejected: np.ndarray
    bonus: int
    emitted: int

    @classmethod
    def none(cls, block: int) -> Survival:
        """Of no blocks yet, each at most `block` wide."""
        return cls.of(block, np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, bool), 0)

    @classmethod
    def of(cls, block: int, offered: np.ndarray, matched: np.ndarray, bonus: np.ndarray, emitted: int
           ) -> Survival:
        """Of blocks at most `block` wide, by each one's `offered` and `matched` counts and `bonus` (`Block`),
        zero where no block was drawn."""
        offered, matched = np.ravel(offered), np.ravel(matched)
        places = np.arange(block)
        reached = np.sum(offered[:, None] > places, axis=0)
        kept = np.sum(matched[:, None] > places, axis=0)
        rejected = np.bincount(matched[matched < offered], minlength=block)
        return cls(int(kept[0]), reached, np.where(places > 0, kept + rejected, 0), kept, rejected,
                   int(np.sum(bonus)), emitted)

    def __add__(self, other: Survival) -> Survival:
        return Survival(*(getattr(self, field.name) + getattr(other, field.name)
                          for field in dataclasses.fields(self)))


def _block(carry: _SpeculativeCarry, plan: Speculative | TreeSpeculative, ops: DecodeOps, transform, stopping,
           budget: int, index: jax.Array):
    """A plan's block (`Speculative.stepped`, `TreeSpeculative.stepped`) over `_speculate`'s carry, its kept
    slots written at their response positions."""
    block = plan.stepped(carry.state, carry.step, carry.out.terminated, ops, transform, stopping, budget)
    out = _written(carry.out, block.tokens, block.behavior, block.raw, block.kept, carry.step, index,
                   block.terminated, block.head)
    return _SpeculativeCarry(block.state, block.step, out), None


def block_step(state: DecoderState, step: StepState, terminated: jax.Array, plan: Speculative,
               ops: DecodeOps, transform, stopping, budget: int | jax.Array, *,
               width: int | None = None) -> Block:
    """One speculative block: feed each row's pending token (`DecoderState.pending`), or else an ordinary
    target draw, and `plan.block - 1` candidates drafted after it in one staged verify, accept the longest
    prefix the test allows, emit what follows it, and keep the verify's caches after the accepted tokens
    (`DecodeOps.commit`), the token that follows them the row's next pending one: the step both speculative
    loops take, `Speculative`'s scan and the server's (`dew.inference.serving_kernel`). `budget` caps each
    row's draws, one for every row or a row's own (`[rows]`). A decode with nothing to draft with is
    refused (`refuse_undrafted`).

    A row whose candidates would cross the model's cache rebuild (`DecodeOps.crosses`) feeds its first
    token alone, which it keeps, and draws the one after it as the walk does, so the verify's rebuild is
    the block's one (ledger 3703: two rebuilds a block, each a whole prefill, compiled 27 s of DSpark's
    program): the row walks a token a block until its candidates are past it.

    `width` is the most tokens the step feeds a row, `plan.block` where None: as few as its deepest row drafts
    by (`DecoderState.acceptance`), which draws the same tokens at any width that holds it, each slot's keys
    its place's in the plan's own block; or fewer, where the plan's `schedule` cuts every row's block to it.
    A step wider than the schedule gives the rows that draw in it feeds each no more than that."""
    plan.refused(ops)
    verify, block_size = ops.verify, plan.block if width is None else width
    assert verify is not None
    slots = jnp.arange(block_size + 1)[None, :]
    active, rows = step.active, step.rows
    state = drafting_state(state, plan)
    pending = state.pending
    assert pending is not None
    held = pending >= 0
    # The response place of the block's first slot: a pending token's, the row's last emitted.
    origin = step.step - held.astype(jnp.int32)
    base = _coordinates(state, step, slots, held)
    keys = jax.vmap(lambda key, count: jax.random.split(
        jax.random.fold_in(key, count), 2 * plan.block + 1))(step.keys, step.step)
    # The plan's block takes a row to `lengths + plan.block` tokens at most, however wide this step is.
    walking = (jnp.zeros(rows, bool) if ops.crosses is None or state.lengths is None else
               ops.crosses(state.lengths, state.lengths + plan.block))

    # The tokens each row's block takes at most, None where the step's width alone bounds it.
    most = None if state.acceptance is None else state.acceptance[:, 2]
    if most is not None and not plan.schedule:
        checkify.check(jnp.all(~active | (most <= block_size)), "a row drafts deeper than its step is wide")
    if any(least <= rows and block < block_size for least, block in plan.schedule):
        fed = jnp.broadcast_to(plan.fed(jnp.sum(active)), rows)
        most = fed if most is None else jnp.minimum(most, fed)
    drafted = _drafted(plan, ops, state, step, keys, base, active, budget, transform, stopping, pending,
                       block_size, most)
    state, proposed = drafted.state, jnp.stack(drafted.candidates, axis=1)
    # A slot is fed where a token past it is drawn: its scores are the next token's, so the budget's last
    # token, which ends the row, is fed by none, and a row writes no slot past its footprint
    # (`dew.inference.serving_rows.written_slots`), nor feeds one past its own depth.
    fed = jnp.stack([active & (origin + at + 1 < budget) & ((at == 0) | ~walking)
                     & (most is None or at < most)
                     for at in range(block_size)], axis=1)
    after, verified, seen = verify(state, proposed, fed, staging=True)

    def draws(matched: jax.Array) -> jax.Array:
        """The rows that draw a token after the `matched` they keep: none a criterion or its budget ends."""
        done = jnp.any(jnp.stack(drafted.ending, axis=1)
                       & (jnp.arange(block_size)[None, :] < matched[:, None]), axis=1)
        return active & ~done & (origin + matched < budget)

    matched, offered, replacement, emitted, recorded, head = _judged(
        plan, drafted, state.logits, verified, proposed, keys, transform, walking, draws)
    walked, count, terminated, stopped = _committed(block_size, step, emitted, terminated, budget,
                                                    stopping, matched, held)
    first = held.astype(jnp.int32)[:, None]
    keep = (slots >= first) & (slots < first + count[:, None])
    checkify.check(jnp.all(recorded.sound | ~keep),
                   "the model produced an emitted position without a distribution to score")
    # The fed tokens each row keeps: every one it emitted but the last, a pending token among them. The last
    # is the next block's to feed, or a finished row's, whose cache holds its history without it as a sampled
    # row's does, whether the block drew it after its candidates or a stop accepted it among them.
    kept = jnp.where(active, count + first[:, 0] - 1, 0)
    following = _drafting_after(ops, state, _committed_state(ops, state, after, kept), proposed, verified,
                                seen, kept, base[:, :block_size], prior=step.total() - first[:, 0])
    # The block's last emitted token, the replacement or bonus after the kept ones, is the next block's first.
    emitted_last = count + first[:, 0] > matched
    following = dataclasses.replace(
        following, pending=jnp.where(emitted_last, replacement, -1),
        acceptance=None if state.acceptance is None else _learned(state.acceptance, plan, matched, offered,
                                                                  active))
    return Block(following, walked, emitted, recorded.behavior, recorded.raw, keep, terminated, stopped, head,
                 offered=jnp.where(active, offered, 0), matched=jnp.where(active, matched, 0),
                 bonus=active & emitted_last & (matched == offered))


def _committed_state(ops: DecodeOps, state: DecoderState, after: DecoderState,
                     kept: jax.Array) -> DecoderState:
    """The state a staged verify from `state` to `after` leaves where each row keeps its first `kept`
    tokens (`DecodeOps.commit`)."""
    assert ops.commit is not None, "a speculative block keeps its accepted tokens of its one verify"
    return ops.commit(state, after, kept)


def _drafting_after(ops: DecodeOps, state: DecoderState, following: DecoderState, fed: jax.Array,
                    logits: jax.Array, seen: jax.Array | None, kept: jax.Array, positions: jax.Array, *,
                    prior: jax.Array) -> DecoderState:
    """`following`, a forward from `state` over the tokens `fed` `[rows, width]` at `positions`, of which
    each row keeps its first `kept`, scoring its next as the forward's `logits` `[rows, width, V]` there, with
    the drafter's state after the kept ones: a block drafter's windows record the forward's states `seen`
    over them, the prediction depths' caches are reseeded over them (`reseed`, `prior` the real tokens
    before), and the target's last state (`hidden`) is the forward's at the last kept. A row that keeps none
    keeps what it had. A row whose forward made its caches anew (`DecoderState.rebuilt`), across a positional
    table change or for a prompt a server admits beside the block, was seeded over its whole history, any kept
    tokens among it: its stretch is not written again, its predecessors are the ones the forward left, and
    where it keeps none so are its scores and last state."""
    width = fed.shape[1]
    last = jnp.maximum(kept - 1, 0)
    rebuilt = jnp.zeros(kept.shape[0], bool) if following.rebuilt is None else following.rebuilt
    stretch = (jnp.arange(width)[None, :] < kept[:, None]) & ~rebuilt[:, None]
    if ops.record is not None:
        assert seen is not None, "a block drafter records the states the forward returns"
        following = ops.record(following, seen, stretch)
    elif ops.embed is not None:
        assert seen is not None, "prediction depths reseed from the states the forward returns"
        # The tails reseed hands back are every depth's predecessor at the
        # last kept slot, the target's own state first; a row that kept
        # nothing keeps what it had.
        replayed, carried = reseed(ops, following, (state.hidden, *state.drafts), seen,
                                   ops.embed(fed, following.adapters), stretch, positions, last,
                                   prior_tokens=prior)

        def held(fresh, before):
            return jnp.where(rebuilt.reshape(-1, *(1,) * (fresh.ndim - 1)), before, fresh)

        drafts = tuple(held(fresh, before)
                       for fresh, before in zip(carried[1:], following.drafts, strict=True))
        following = dataclasses.replace(replayed, hidden=held(carried[0], following.hidden), drafts=drafts)
    elif seen is not None:
        # The target's own state at each row's last kept token; a row that kept nothing keeps what it had, a
        # forward that returns states holding one (`run`).
        assert state.hidden is not None and following.hidden is not None, (
            "a model that returns its states holds its last one")
        at_last = jnp.take_along_axis(seen, last[:, None, None], axis=1)[:, 0]
        left = jnp.where(rebuilt[:, None], following.hidden, state.hidden)
        following = dataclasses.replace(following, hidden=jnp.where((kept > 0)[:, None], at_last, left))
    scored = jnp.take_along_axis(logits, last[:, None, None], axis=1)[:, 0]
    left = jnp.where(rebuilt[:, None], following.logits, state.logits)
    return dataclasses.replace(following, logits=jnp.where((kept > 0)[:, None], scored, left))


def _settled(state: DecoderState, step: StepState, terminated: jax.Array, ops: DecodeOps, stopping,
             budget: int | jax.Array, matched: jax.Array, replacement: jax.Array, proposed: jax.Array,
             targets: list[jax.Array], raw: list[jax.Array], head: int) -> Block:
    """A verified tree block's end (`tree_step`): its `matched` kept candidates of `proposed`
    `[rows, width]` (the first the target's own draw) and the `replacement` after them emitted, with the
    distributions each slot was drawn from (`targets`, `raw`: `width + 1` of them), committed under the
    criteria, and replayed into the cache saved before the block, `state`'s: a tree's verify reads each
    node after its ancestors alone, so no state it leaves is a path's (`dew.nn.linear.forked_scan`)."""
    verify, block_size, rows = ops.verify, proposed.shape[1], step.rows
    assert verify is not None
    slots = jnp.arange(block_size + 1)[None, :]
    base = _coordinates(state, step, slots)
    scored = [_Scored.of(targets[at], raw[at], proposed[:, at]) for at in range(block_size)]
    last = _Scored.of(_slot_of(targets, matched), _slot_of(raw, matched), replacement)
    emitted, recorded, heads = _emission(matched, replacement, proposed, scored, last,
                                         [Head.of(target, head) for target in targets] if head else [])
    committed, count, terminated, stopped = _committed(block_size, step, emitted, terminated, budget,
                                                       stopping, matched, jnp.zeros(rows, bool))
    keep = slots < count[:, None]
    checkify.check(jnp.all(recorded.sound | ~keep),
                   "the model produced an emitted position without a distribution to score")
    following, again, seen = verify(state, emitted, keep)
    following = _drafting_after(ops, state, following, emitted, again, seen, count, base,
                                prior=step.total())
    return Block(following, committed, emitted, recorded.behavior, recorded.raw, keep, terminated, stopped,
                 heads)


@struct.dataclass
class TreeSpeculative(_Speculating):
    """Drafts a tree of candidates with the model's tree drafter (`DecodeOps.draft_tree`: its prediction
    depths' or its block drafter's picks, `chain_tree`) and verifies the whole tree with the model itself
    in one pass (`dew.sampling.trees.TreeBlock`), keeping the longest path the target accepts (ledger
    4527).

    The root, the block's first token, is an ordinary target draw. From it the walk descends: at each node
    its children are tested in their order by recursive rejection, each accepted with probability
    `min(1, p(x) / q(x))`, `p` the target's post-transform distribution after the node and `q` the one the
    child was drawn from (one-hot at a picked child's token), and on a rejection `p` becomes the normalized
    positive part of `p - q` for the next child. The first child accepted is the next node; where every
    child is rejected, or a leaf is reached, the block's last token is drawn from `p` as it then stands. So
    each emitted token has exactly the distribution `Sample` would give it (SpecInfer, arXiv:2305.09781,
    algorithm 2; a picked child's `q` its point mass), and at zero temperature the walk is the greedy one.
    Each emitted token records the target's post-transform log probability and the model's own, as
    `Speculative` records them, and the accepted path is replayed into the cache saved before the block.
    """

    shape: TreeShape = struct.field(pytree_node=False)

    def refused(self, ops: DecodeOps) -> None:
        """Refuse a model with no tree drafter or no verify (`refuse_untreed`)."""
        refuse_untreed(ops)

    @property
    def emits(self) -> int:
        """The most tokens a block emits a row: the root, a path to the deepest node and the one after it."""
        return int(self.shape.depths.max()) + 2

    def blocks(self, ops: DecodeOps, budget: int) -> int:
        """The most blocks a row draws `budget` tokens in: two a block, but one in a block it walks
        (`tree_step`): across the model's cache rebuild until its tree is past it, a block for each of the
        tree's fed tokens, and through the last slots of its cache, where the whole tree has no room, a
        block for each of the tree's nodes; no further, as a prompt and its draws fit a row's cache
        (`text.check_inputs`)."""
        crossing = 0 if ops.crosses is None else self.shape.nodes + 1
        filling = 0 if ops.capacity is None else self.shape.nodes
        return -(-(budget + min(crossing + filling, budget)) // 2)

    def stepped(self, state: DecoderState, step: StepState, terminated: jax.Array, ops: DecodeOps,
                transform, stopping, budget: int | jax.Array) -> Block:
        """One block (`tree_step`)."""
        return tree_step(state, step, terminated, self, ops, transform, stopping, budget)


def refuse_untreed(ops: DecodeOps) -> None:
    """Refuse a tree decode that has no tree drafter or no verify (`TreeSpeculative`)."""
    if ops.verify is None or ops.draft_tree is None:
        raise ValueError("tree speculative decoding drafts its tree with the model's prediction depths or "
                         "its block drafter, and this model has neither; load a checkpoint with MTP or "
                         "DSpark weights or choose another strategy")


def tree_step(state: DecoderState, step: StepState, terminated: jax.Array, plan: TreeSpeculative,
              ops: DecodeOps, transform, stopping, budget: int | jax.Array) -> Block:
    """One tree block: draw the root, draft the tree after it, verify the root and every node in one pass,
    walk the longest accepted path (`TreeSpeculative`), and emit and replay it as a chain's block is
    (`_settled`). A row whose tree would cross the model's cache rebuild keeps none and draws its one token
    as the walk does (`block_step`)."""
    refuse_untreed(ops)
    verify, draft_tree, shape = ops.verify, ops.draft_tree, plan.shape
    assert verify is not None and draft_tree is not None
    deepest = int(shape.depths.max())
    width = max(len(children) for children in shape.children)
    active, rows = step.active, step.rows
    keys = jax.vmap(lambda key, count: jax.random.split(
        jax.random.fold_in(key, count), 3 + deepest * width))(step.keys, step.step)
    walking = (jnp.zeros(rows, bool) if ops.crosses is None or state.lengths is None else
               ops.crosses(state.lengths, state.lengths + shape.nodes + 1))
    cursor = step.total()
    if ops.capacity is not None:
        # A row whose cache cannot hold the whole tree walks too: a node past it would score without its key.
        walking = walking | (cursor + shape.nodes + 1 > ops.capacity)

    opening = dataclasses.replace(step, active=active & (step.step < budget))
    first = transform(opening, state.logits.astype(jnp.float32))
    root = select(keys[:, 0], first, opening.active)
    base = _coordinates(state, step, jnp.zeros((1, 1), jnp.int32))[:, 0]
    drafted = draft_tree(state, root, shape, keys[:, 1], base)
    fed = jnp.concatenate([root[:, None], drafted.tokens], axis=1)
    block = TreeBlock(shape, cursor, base)
    _, verified, _ = verify(state, fed, jnp.broadcast_to((active & ~walking)[:, None], fed.shape),
                            rebuilds=False, tree=block)
    raw = verified.astype(jnp.float32)
    # Each fed token's history (its path committed) and the target's distribution after it.
    states = [opening.commit(root, active)]
    for node, parent in enumerate(shape.parents):
        states.append(states[parent + 1].commit(drafted.tokens[:, node], active))
    targets = jnp.stack([transform(held, raw[:, at]) for at, held in enumerate(states)], axis=1)
    ending = jnp.stack([stopping(held, fed[:, at]).done for at, held in enumerate(states)], axis=1)

    children = np.full((shape.nodes + 1, width), -1, np.int32)
    for at, kids in enumerate(shape.children):
        children[at, :len(kids)] = 1 + np.asarray(kids, np.int32)
    vocab = targets.shape[-1]

    def row_of(table: jax.Array, at: jax.Array) -> jax.Array:
        """Each row's entry `at` `[rows]` of `table` `[rows, 1 + N, ...]`."""
        return jnp.take_along_axis(table, at.reshape(rows, 1, *(1,) * (table.ndim - 2)), axis=1)[:, 0]

    at = jnp.zeros(rows, jnp.int32)
    live = active & ~walking & ~ending[:, 0] & (step.step + 1 < budget)
    p = categorical.probabilities(jnp.where(walking[:, None], first, targets[:, 0]))
    path = []
    for depth in range(1, deepest + 1):
        kids = jnp.asarray(children)[at]
        found, chosen = jnp.zeros(rows, bool), at
        for index in range(width):
            kid = kids[:, index]
            tested = live & (kid >= 0) & ~found
            held = jnp.maximum(kid, 1)
            token = row_of(fed, held)
            q = (jax.nn.one_hot(token, vocab, dtype=p.dtype) if drafted.log_q is None
                 else jnp.exp(row_of(drafted.log_q, held - 1)))
            seen = jnp.take_along_axis(p, token[:, None], axis=1)[:, 0]
            offered = jnp.take_along_axis(q, token[:, None], axis=1)[:, 0]
            ratio = jnp.log(seen) - jnp.log(offered)
            accepted = tested & _taken(keys[:, 3 + (depth - 1) * width + index], ratio)
            p = jnp.where((tested & ~accepted)[:, None], _positive_part(p, q), p)
            found, chosen = found | accepted, jnp.where(accepted, kid, chosen)
        path.append(jnp.where(found, chosen, -1))
        at = chosen
        p = jnp.where(found[:, None], categorical.probabilities(row_of(targets, at)), p)
        live = live & found & ~row_of(ending, at) & (step.step + depth + 1 < budget)

    # The fed token each emitted slot holds, the root's first, -1 past the accepted path.
    held = jnp.stack([jnp.zeros(rows, jnp.int32), *path], axis=1)
    accepted_count = jnp.sum((held[:, 1:] >= 0).astype(jnp.int32), axis=1)
    matched = jnp.where(walking | ~active, 0, 1 + accepted_count).astype(jnp.int32)
    stopped = jnp.any(jnp.take_along_axis(ending, jnp.maximum(held, 0), axis=1)
                      & (jnp.arange(deepest + 1)[None, :] < matched[:, None]), axis=1)
    replacement = select(keys[:, 2], jnp.log(p), active & ~stopped & (step.step + matched < budget))
    proposed = jnp.where(held >= 0, jnp.take_along_axis(fed, jnp.maximum(held, 0), axis=1), 0)
    # The distributions each slot was drawn from: the opening's, then each kept token's after it.
    behind = [jnp.maximum(held[:, at], 0) for at in range(deepest + 1)]
    return _settled(state, step, terminated, ops, stopping, budget, matched, replacement, proposed,
                    [first] + [row_of(targets, at) for at in behind],
                    [state.logits.astype(jnp.float32)] + [row_of(raw, at) for at in behind],
                    recorded_head(transform))

def _speculate(state: DecoderState, start: StepState, ops: DecodeOps,
               transform: Callable[[StepState, jax.Array], jax.Array],
               stopping: Callable[[StepState, jax.Array], Finish],
               budget: int, plan: Speculative | TreeSpeculative) -> Draws:
    """A speculative plan's loop of `_block`s, a chain's (`Speculative`) or a tree's (`TreeSpeculative`).
    The carry is the model state, the `StepState` the accepted tokens leave behind, and the rows emitted
    so far, which rows ended included."""
    rows = start.rows
    index = jnp.arange(rows)[:, None]

    def outer(carry: _SpeculativeCarry, _):
        # Every rank reduces the same global mask, so the pool skips the same
        # blocks. A skipped block runs no model call at all, which is where
        # the saved target forwards come from.
        return lax.cond(jnp.any(carry.step.active),
                        lambda held: _block(held, plan, ops, transform, stopping, budget, index),
                        lambda held: (held, None), carry)

    count = recorded_head(transform)
    empty = headed(Draws(jnp.zeros((rows, budget), jnp.int32), jnp.zeros((rows, budget), bool),
                         jnp.zeros((rows, budget), jnp.float32), jnp.zeros((rows, budget), jnp.float32),
                         jnp.zeros(rows, bool)),
                   Head.point(jnp.full((rows, budget), -1), count).kept(jnp.zeros((rows, budget), bool))
                   if count else None)
    carry = _SpeculativeCarry(drafting_state(state, plan), start, empty)
    out = lax.scan(outer, carry, None, length=plan.blocks(ops, budget))[0].out
    return dataclasses.replace(out, behavior_log_probs=jnp.where(out.valid, out.behavior_log_probs, 0.0),
                               raw_log_probs=jnp.where(out.valid, out.raw_log_probs, 0.0))
