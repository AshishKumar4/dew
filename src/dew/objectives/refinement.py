"""A residual-read loop's refinement term (`RefinementLoss`): the loop's field asked, at a point of the walk
the objective's own forward ran, where the walk ends.

A residual-read loop by time (`dew.nn.pass_rules.ResidualReads`, `TimeReads`) sows its walk's ends once a
forward where its caller opens `REFINEMENT`: `anchor`, the block's input, and `first` and `last`, the first
pass's sub-block offsets and the last estimate's (`[blocks, B, S, D]`, at least float32, each cut from the
gradient). The term draws a time τ for each document, forms the point Z_τ = (1 - τ) X + τ Y between the first
offsets X and the last Y, and evaluates the field there once (trainable): G, which a forward asked the query
at the documents' times (`query_at`) sows beside the walk's ends as `estimate`, under the block's copy its
passes read, and the model's `refined` query answers for a forward that sowed none. A
document's term is, over its blocks, ‖G - Y‖² over ‖Y - X‖², each over its own tokens and features, a block it
did not travel (‖Y - X‖² = 0) left out. The walk's ends are the teacher, and only the query trains: no rollout
is replayed.

The term joins the objective's prediction (`pooled`): each document's term weighed by the mass its task scores
it with, so the loss reads the task's mean plus `weight` times the documents' mass-weighted mean term, every
part a sum, which a step split into microbatches pools as the whole.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, overload, runtime_checkable

import jax
import jax.numpy as jnp

from dew._records import ADDED
from dew.batch import LOOP_PASSES, Variables
from dew.layout import Coordinates
from dew.nn.backbones.looping import refined_point, slot_values
from dew.nn.pass_rules import MemoryBank, TimedStep, bank_point, later_times, residual_reads
from dew.nn.precision import at_least_fp32, widened
from dew.nn.protocols import REFINEMENT
from dew.objectives.base import Ratio, Step, stream, training_rngs

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_stack import Loop


@runtime_checkable
class _LoopSite(Protocol):
    @property
    def loop(self) -> Loop | None: ...


REFINEMENT_TIME = "refinement time"
"""The draw a document's time τ is (`dew.objectives.base.Step.sample`)."""

SHORTCUT_MODE = "refinement shortcut mode"

REFINEMENT_RNG = stream("refinement query")
"""What a step's key folds with for the query's own streams (its dropout), apart from the forward's."""


@dataclasses.dataclass(frozen=True)
class RefinementLoss:
    """An objective's refinement term (the module's), at `weight` beside its task's prediction: one query of
    the loop's field at a drawn point of the walk its forward ran, in training alone. `target_passes`
    continues its detached endpoint to that pass count, `extra_target_passes` that many passes past the
    count the walk ran, drawn or stated: each continued pass reads the time it would in a longer walk
    (`later_times`). With `target="best"`, regress each document toward its earliest least-loss pass (the
    continued endpoint if the last won), still normalizing by travel to the endpoint. "endpoints" compares
    only the first and final scores and needs no intermediate estimates, including when the forward draws
    its pass count; a walk of one pass, whose first is its last, halts at neither and regresses toward its
    continued endpoint."""

    weight: float
    target_passes: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    target: Literal["last", "best", "endpoints"] = dataclasses.field(default="last", repr=False,
                                                                   metadata={ADDED: True})
    extra_target_passes: int = dataclasses.field(default=0, repr=False, metadata={ADDED: True})

    def __post_init__(self):
        if self.target not in ("last", "best", "endpoints"):
            raise ValueError(f"unknown refinement target: {self.target!r}")
        if self.target_passes is not None and (type(self.target_passes) is not int or self.target_passes < 2):
            raise ValueError("a refinement target needs at least two passes")
        if type(self.extra_target_passes) is not int or self.extra_target_passes < 0:
            raise ValueError("a refinement target's extra passes are a count, not "
                             f"{self.extra_target_passes!r}")
        if self.target_passes is not None and self.extra_target_passes:
            raise ValueError("a refinement target continues to target_passes or by extra_target_passes, "
                             "not both")
        if not (math.isfinite(self.weight) and self.weight > 0):
            raise ValueError(f"a refinement term's weight is a positive finite number, not {self.weight!r}; "
                             "leave the term out (refinement=None) for none")

    @property
    def targeted(self) -> bool:
        return self.target_passes is not None or self.extra_target_passes > 0 or self.target != "last"

    @property
    def reads_every_pass(self) -> bool:
        """Whether its target reads each pass's scores (`target="best"`, the earliest least-loss pass), so a
        loss beside it runs every pass's exit, whatever weight it gives one (`passes.exiting`)."""
        return self.target == "best"

    @property
    def needs_fixed_count(self) -> bool:
        return self.target_passes is not None or self.target == "best"

    def separate_query(self, model) -> bool:
        reads = residual_reads(model.loop) if isinstance(model, _LoopSite) else None
        return self.targeted or (reads is not None and reads.shortcut)

    def continued(self, model) -> int:
        """How many forward-only evaluations follow this site's last pass."""
        if self.target_passes is None:
            return self.extra_target_passes
        steps = model.loop.steps
        if self.target_passes < steps:
            raise ValueError(f"target_passes={self.target_passes} is shorter than the walk of {steps} passes")
        return self.target_passes - steps

    def require_scores(self, every_pass: bool = False, loop=None) -> RefinementLoss:
        if self.target == "last":
            return self
        from dew.nn.pass_rules import answers_refined

        if (not every_pass or loop is None or not answers_refined(loop) or loop.steps < 2
                or (self.target == "best" and not loop.walk.latest)):
            raise ValueError(f"the {self.target} refinement target needs scores from its candidate passes; "
                             "use pass_weights on a decision or language model")
        return self

    def check_count(self, batch) -> None:
        if self.needs_fixed_count and LOOP_PASSES in batch:
            raise ValueError("a refinement teacher with a chosen endpoint needs a fixed pass count; "
                             "do not sample its forward's pass count")

    def work(self, model, lengths) -> float:
        """Its queries' work (`refined`): its trained query's, forward and backward, each row or packed
        document at its own drawn time (`times`), and each forward-only evaluation continuing its teacher
        (`continued`) at the one later pass's time the call shares (`later_times`), none where it continues
        none."""
        counts, continued = query_flops(model), self.continued(model)
        trained = 3 * counts.refined_flops(lengths, own_time=True)
        return trained + continued * counts.refined_flops(lengths, own_time=False) if continued else trained

    def best(self, losses: Sequence[jax.Array] | None, weights: jax.Array, owned: jax.Array,
             masses: jax.Array, *, pass_weights: Sequence[jax.Array] | None = None) -> jax.Array | None:
        """Each scored document's earliest minimum task loss; the last pass for an unscored document.
        When `pass_weights` is given (e.g. under `ProbabilityWeights(normalized=True)`, row 18769), each
        candidate pass ranks by its own effective per-token weights and document denominator rather than
        the shared mixture weights."""
        if self.target == "last":
            return None
        if losses is None or len(losses) < 2:
            raise ValueError("the best refinement target needs task scores from every pass")
        if pass_weights is not None:
            def normalized_cost(loss, weight):
                weighted_sum = owned_masses(jnp.where(weight > 0, loss, 0) * weight, owned, masses.size)
                den = owned_masses(weight, owned, masses.size)
                return weighted_sum / jnp.where(den > 0, den, 1.0)

            if self.target == "endpoints":
                first = normalized_cost(losses[0], pass_weights[0])
                last = normalized_cost(losses[-1], pass_weights[-1])
                return jnp.where((masses > 0) & (first <= last), 0, 1)
            costs = jax.vmap(normalized_cost)(jnp.stack(losses), jnp.stack(pass_weights))
            return jnp.where(masses > 0, jnp.argmin(costs, axis=0), len(losses) - 1)

        def cost(loss):
            return owned_masses(jnp.where(weights > 0, loss, 0) * weights, owned, masses.size)

        if self.target == "endpoints":
            return jnp.where((masses > 0) & (cost(losses[0]) <= cost(losses[-1])), 0, 1)
        costs = jax.vmap(cost)(jnp.stack(losses))
        return jnp.where(masses > 0, jnp.argmin(costs, axis=0), len(losses) - 1)


type FieldPoint = jax.Array | MemoryBank
"""A walk's point: its offsets `[blocks, B, S, D]`, under memory lanes a `MemoryBank` of them with the lanes
and the total pending beside them."""


class Ends(NamedTuple):
    """A walk's ends as a forward sows them (`REFINEMENT`), each point whole (`FieldPoint`): the block's input
    `anchor` (`[B, S, D]`), the first pass's point `first` (X) and the last estimate's `last` (Y); the query's
    estimate G at the walk's point (`[blocks, B, S, D]`, trainable) where the forward asked it at the
    documents' times (`query_at`), else None; each exit's estimate stacked (`estimates`), and the midpoint
    `mid` with its step and time, where the walk keeps them; the publications its block's later passes read
    (`store`: the prelude's and its first pass's, a query reading them as they do), where its layers read
    any."""

    anchor: jax.Array
    first: FieldPoint
    last: FieldPoint
    estimate: jax.Array | None = None
    estimates: FieldPoint | None = None
    mid: FieldPoint | None = None
    mid_step: jax.Array | None = None
    total_passes: jax.Array | None = None
    mid_time: jax.Array | None = None
    store: Mapping | None = None


@runtime_checkable
class CountsRefinedQuery(Protocol):
    """A model that counts one refinement query's forward work over rows of `lengths` (its `refined`), its
    time a row's or a token's own where `own_time` (a term's drawn times), else one the call shares."""

    def refined_flops(self, lengths, *, own_time: bool = False) -> float: ...


@runtime_checkable
class QueriesSites(Protocol):
    """A model whose looped sites each answer a refinement query of their own, by path (a spatial U-Net's
    `refined_sites`), each counted at the sample's shape (`refined_flops`)."""

    def refined_sites(self) -> Mapping[str, object]: ...

    def refined_flops(self, sample_shape: tuple[int, ...], rows: int, context_lengths=None,
                      text_features: int | None = None, target_passes: int | None = None) -> float: ...


def query_flops(model) -> CountsRefinedQuery:
    """`model`, which counts one refinement query's work (`CountsRefinedQuery`); refused, counted by none."""
    from dew.nn.flops import MissingFlopsCount

    if not isinstance(model, CountsRefinedQuery):
        raise MissingFlopsCount(f"{type(model).__name__} counts no refinement query (refined_flops)")
    return model


type Query = Callable[[str, jax.Array, FieldPoint, jax.Array | TimedStep, Mapping | None], FieldPoint]
"""The model's `refined` query at a site, by its path (`walks`): the site's `anchor`, the `point` of its walk
(`[blocks, B, S, D]`), the time `tau` the model reads (`times`) and the publications its walk's later passes
read (`Ends.store`, None where its layers read none), to the estimate G at it."""


def walks(sown: Variables) -> dict[str, Ends]:
    """The walks' ends a forward sowed (`sown`, its `REFINEMENT` collection, or the collections it opened), by
    the path of the module that ran each (`/`-joined, `""` for the model's own), each cut from the gradient
    as the model sows it, and the estimate its query sowed beside them, trainable, where it asked one.
    Raises `ValueError` where the forward sowed none: its model runs no residual-read loop by time, or its
    call ran a single pass."""
    tree = sown.get(REFINEMENT, sown)
    found: dict[str, Ends] = {}

    def visit(node: Variables, path: tuple[str, ...]) -> None:
        if {"anchor", "first", "last"} <= set(node):
            # Flax keeps a sown value in a tuple, one an application.
            def detached(name):
                return jax.tree.map(jax.lax.stop_gradient, node[name][0])

            def held(name):
                return detached(name) if name in node else None

            found["/".join(path)] = Ends(
                detached("anchor"), detached("first"), detached("last"),
                estimate=node["estimate"][0] if "estimate" in node else None,
                estimates=held("estimates"), mid=held("mid"), mid_step=held("mid_step"),
                total_passes=held("total_passes"), mid_time=held("mid_time"), store=held("store"))
            return
        for name, child in node.items():
            if isinstance(child, Mapping):
                visit(child, (*path, str(name)))

    if isinstance(tree, Mapping):
        visit(tree, ())
    if not found:
        raise ValueError("a refinement term reads the walk its forward ran, and the forward sowed none: its "
                         "model runs a residual-read loop by time (Loop(rule=ResidualReads("
                         "read_at=TimeReads()))) over more than one pass")
    return found


def times(step: Step, rows: int, documents: jax.Array | None) -> tuple[jax.Array, jax.Array]:
    """Each document's time τ, uniform in [0, 1), drawn once (`REFINEMENT_TIME`): a numbered pack's by
    document (`documents`, `Step.sample`'s), a row a document's else (`Step.sample`). The times the
    query reads, `[rows, slots + 1]` (slot 0 a token of no segment's, a token's slot its segment id) or
    `[rows]`, and the documents' own, `[rows, slots]` or `[rows]`."""
    def uniform(key):
        return jax.random.uniform(key, (), jnp.float32)

    if documents is None:
        drawn = step.sample(REFINEMENT_TIME, uniform, rows=rows)
        return drawn, drawn
    drawn = step.sample(REFINEMENT_TIME, uniform, rows=rows, documents=documents)
    return jnp.pad(drawn, ((0, 0), (1, 0))), drawn


def query_at(query_times: jax.Array, rows: int, tokens: tuple[int, ...], documents: jax.Array | None = None,
             segments: jax.Array | None = None) -> jax.Array:
    """Each token's time τ of the documents' `query_times` (`times`), `[rows, *tokens]`: its row's, or a
    numbered pack's token's document's (`documents`, `segments` each token's, from 1, 0 at none), what a
    forward asks its query at (`dew.nn.backbones.looping.run_loop`'s `refining`) and the walk's point is
    formed at (`dew.nn.backbones.looping.refined_point`)."""
    if documents is None:
        return jnp.broadcast_to(query_times.reshape(rows, *(1,) * len(tokens)), (rows, *tokens))
    assert segments is not None, "a numbered pack's documents come with each token's segment"
    return slot_values(query_times.reshape(rows, -1), segments)


def token_documents(documents: jax.Array | None, laid: Coordinates | None
                    ) -> tuple[jax.Array | None, jax.Array | None]:
    """The documents a batch's token rows hold, by id (`documents`, its `DOCUMENTS_FIELD`), and each token's
    segment, from its layout `laid`; none of either for rows each one document. Rows that pack several
    documents and name none are refused: their documents would share a time."""
    if documents is None and laid is not None and laid.max_segments > 1:
        raise ValueError("a refinement term draws a time a document, and these rows pack several documents "
                         "without naming them: pack them numbered (presets.lm(..., numbered=True), "
                         "Pack(numbered=True))")
    if documents is None:
        return None, None
    assert laid is not None and laid.segments is not None, "a numbered pack's rows carry their segments"
    return documents, laid.segments


def owners(rows: int, documents: jax.Array | None, places: jax.Array) -> jax.Array:
    """Each place's document among a batch's (`refinement_terms`' numbering): a numbered pack's row's slot
    k - 1 its segment k (`places`, each place's segment, from 1, 0 at none, -1 its document then), or its
    row where `documents` is None (`places` then any array of the places' shape, `[rows, ...]`)."""
    row = jnp.arange(rows, dtype=jnp.int32).reshape(rows, *(1,) * (places.ndim - 1))
    if documents is None:
        return jnp.broadcast_to(row, places.shape)
    return jnp.where(places > 0, row * documents.shape[1] + places.astype(jnp.int32) - 1, -1)


def owned_masses(weights: jax.Array, owned: jax.Array, count: int) -> jax.Array:
    """The mass each of `count` documents' task scores it with: `weights` summed over the places it owns
    (`owners`, -1 none's), at least float32."""
    weights = widened(weights)
    return jax.ops.segment_sum(jnp.where(owned >= 0, weights, 0).reshape(-1),
                               jnp.where(owned >= 0, owned, count).reshape(-1), num_segments=count + 1)[:-1]


def mass_weighted(terms: jax.Array, masses: jax.Array) -> Ratio:
    """The documents' `terms` each weighed by the mass its task scores it with (`masses`, cut from the
    gradient), as one `Ratio`: the term the loss adds the numerator of at its weight (`with_term`), and its
    report. A document its task scores with no mass adds nothing."""
    held = jax.lax.stop_gradient(masses).astype(terms.dtype)
    return Ratio(jnp.sum(jnp.where(held > 0, terms * held, 0)), jnp.sum(held))


def with_term(prediction: Ratio, term: Ratio, weight: float) -> Ratio:
    """`prediction` with the refinement `term` (`mass_weighted`) joined at `weight`: its numerator added to
    the prediction's over the prediction's own mass, so the loss reads the task's mean plus `weight` times the
    documents' mass-weighted mean term, where their masses are the task's (each consumer's own)."""
    total = prediction.total + (weight * term.total).astype(at_least_fp32(prediction.total.dtype))
    return dataclasses.replace(prediction, total=total)


def rows_refined(prediction: Ratio, query: Query | None, ends: Mapping[str, Ends], step: Step,
                 masses: jax.Array, term: RefinementLoss, model) -> tuple[Ratio, Ratio, jax.Array]:
    """`prediction` with each row's refinement term (`refinement_terms`, a row each document) joined at
    `weight` (`with_term`), each weighed by its row's share of the prediction's mass (`masses`, one a row:
    its losses' or elements' count, a filled row's none; `mass_weighted`), and that term, the step's
    report, and each row's term before its weight and mass are applied. A task of packed
    documents weighs each by its own (`owned_masses`)."""
    terms = refinement_terms(query, ends, step, rows=masses.shape[0], term=term, model=model)
    refined = mass_weighted(terms, masses)
    return with_term(prediction, refined, term.weight), refined, terms


class Sums(NamedTuple):
    """A refinement term's sums over every site's walk (`refinement_sums`): each document's errors ‖G - Y‖²
    and travel ‖Y - X‖² over its blocks and tokens (`document_sums`), and over the real tokens the stream
    the loop leaves, ‖a + Σ_blocks Y‖² (`stream`)."""

    errors: jax.Array
    travels: jax.Array
    stream: jax.Array


def refinement_terms(query: Query | None, ends: Mapping[str, Ends], step: Step, *, rows: int,
                     documents: jax.Array | None = None, segments: jax.Array | None = None,
                     real: jax.Array | None = None, query_times: jax.Array | None = None,
                     term: RefinementLoss | None = None, model=None,
                     best: jax.Array | None = None) -> jax.Array:
    """Each document's term (`terms_of` its `refinement_sums`): a numbered pack's `[rows * slots]`, a row's
    slot k - 1 its segment k (`documents` `[rows, slots, 2]`, `segments` `[rows, S]` each token's, from 1, 0
    at none), or one a row, `[rows]`, over the places the primary forward read as real alone (`real`,
    `[rows, *tokens]`; every place where None)."""
    return terms_of(refinement_sums(query, ends, step, rows=rows, documents=documents, segments=segments,
                                    real=real, query_times=query_times, term=term, model=model, best=best))


def terms_of(sums: Sums) -> jax.Array:
    """Each document's term, its errors over its travel summed over every site's blocks and its tokens (a
    ratio of sums, as a pooled `Ratio` reads it); a document that travelled nowhere adds nothing."""
    return _ratios(sums.errors, sums.travels)


def _ratios(errors: jax.Array, travels: jax.Array) -> jax.Array:
    """Each document's errors over its travel, nothing where it travelled nowhere."""
    moved = travels > 0
    return jnp.where(moved, errors / jnp.where(moved, travels, 1), 0)


def _over(mask: jax.Array, like: jax.Array) -> jax.Array:
    """`mask`, an entry each row's token (`[rows, *tokens]`), laid over `like`, a walk's values there
    (`[blocks, rows, *tokens, ..., D]`: past the tokens, a hyper-connected decoder's streams a token, a
    memory's lanes): one for the blocks, and one for each axis past the tokens."""
    return mask.reshape(1, *mask.shape, *(1,) * (like.ndim - mask.ndim - 1))


def _chosen_endpoint(chosen: jax.Array, owned: jax.Array, walk: Ends, first: FieldPoint, end: FieldPoint,
                     *, endpoints: bool) -> tuple[FieldPoint, jax.Array]:
    """Select a document's complete state; the last exit takes the continued teacher, as does filler, and so
    does a walk of one pass, whose first pass is its last."""
    assert walk.total_passes is not None
    halted = (owned >= 0) & (chosen == 0) & (walk.total_passes > 1)
    goal = jax.tree.map(lambda x, y: jnp.where(_over(halted, x), x, y), first, end)
    if endpoints:
        return goal, halted
    if walk.estimates is None:
        raise ValueError("the best refinement target needs each pass's estimate")
    history, exits = walk.estimates, len(bank_point(walk.estimates))
    index = jnp.where(owned >= 0, chosen, exits)

    def select(i, current):
        return jax.tree.map(lambda h, c: jnp.where(_over(index, c) == i, h[i - 1], c), history, current)

    return jax.lax.fori_loop(1, exits, select, goal), halted


def _shortcut(walk: Ends, first: FieldPoint, target: FieldPoint, at: jax.Array, active: jax.Array
              ) -> tuple[FieldPoint, TimedStep, jax.Array]:
    """A document follows the full chord, its first-to-midpoint step, or its midpoint-to-target step."""
    mid, k, count, tau_mid = walk.mid, walk.mid_step, walk.total_passes, walk.mid_time
    if mid is None or k is None or count is None or tau_mid is None:
        raise ValueError("a shortcut walk needs its midpoint, sampler time, update index and pass count")
    # Only the selected query input/target widens. The detached carried midpoint stays in stream dtype.
    middle = bank_point(mid).astype(bank_point(walk.first).dtype)
    half = active & (count >= 3)
    before, after = half & (at < 0.5), half & (at >= 0.5)
    span = jnp.maximum(count - 1, 1).astype(jnp.float32)
    when = TimedStep(jnp.where(before, 0., jnp.where(after, tau_mid, at)),
                     jnp.where(before, k / span, jnp.where(after, (count - 1 - k) / span, 1.)))

    def select(start, midpoint, end):
        chord = refined_point(start, end, at)
        return jnp.where(_over(before, start), start, jnp.where(_over(after, start), midpoint, chord))

    # The query reads the whole point each half selects, a memory's lanes and pending total with its offsets.
    carried = mid._replace(point=middle) if isinstance(mid, MemoryBank) else middle
    query_input: FieldPoint = jax.tree.map(select, first, carried, target)
    return query_input, when, jnp.where(_over(before, middle), middle, bank_point(target))


def refinement_sums(query: Query | None, ends: Mapping[str, Ends], step: Step, *, rows: int,
                    documents: jax.Array | None = None, segments: jax.Array | None = None,
                    real: jax.Array | None = None, query_times: jax.Array | None = None,
                    term: RefinementLoss | None = None, model=None, best: jax.Array | None = None) -> Sums:
    """`Sums` over every site's walk (`walks`), a padding place in none (`refinement_terms`' places). One
    query a site, at one time a document (`times`: drawn here, or `query_times` its caller drew before the
    forward that asked its query at them, `query_at`), its point between the site's first and last offsets
    (`dew.nn.backbones.looping.refined_point`): the estimate its forward sowed (`Ends.estimate`), else
    `query`'s; a site with neither is refused."""
    query_times = times(step, rows, documents)[0] if query_times is None else query_times
    count = rows if documents is None else rows * documents.shape[1]
    targeted = term is not None and term.targeted
    shortcut = any(walk.mid is not None for walk in ends.values())
    modes = None
    if shortcut:
        drawn = step.sample(SHORTCUT_MODE, jax.random.bernoulli, rows=rows, documents=documents)
        modes = drawn if documents is None else jnp.pad(drawn, ((0, 0), (1, 0)))
    sites = model.refined_sites() if (targeted or shortcut) and isinstance(model, QueriesSites) else {}
    sums: list[Sums] = []
    for site, walk in ends.items():
        # A token's geometry, which the forward's real places or a numbered pack's segments state, else the
        # stream's (`[rows, *tokens, D]`).
        tokens = (real.shape[1:] if real is not None else segments.shape[1:] if segments is not None
                  else walk.anchor.shape[1:-1])
        at = query_at(query_times, rows, tokens, documents, segments)
        if documents is None:
            owned = owners(rows, None, at)
        else:
            assert segments is not None, "a numbered pack's documents come with each token's segment"
            owned = owners(rows, documents, segments)
        if real is not None:
            owned = jnp.where(real, owned, -1)
        # A token's streams past its tokens (a hyper-connected decoder's `[rows, S, M, D]`) are its own,
        # summed with its width.
        offsets = bank_point(walk.first)
        flat = (offsets.shape[0], rows, math.prod(tokens), -1)
        site_model = sites.get(site, model)
        first, end = walk.first, walk.last
        if term is not None and (continued := term.continued(site_model)):
            loop = site_model.loop if isinstance(site_model, _LoopSite) else None
            assert query is not None and loop is not None and walk.total_passes is not None
            # Each later pass's time, past the walk's own count to its continuation's last: the passes the
            # walk ran (drawn or stated, `total_passes`) are the first its continuation follows.
            later = jnp.asarray(later_times(loop, range(1, loop.steps + continued)), jnp.float32)

            # Continue both offsets and memory, detaching each teacher update.
            def onward(index, held, anchor=walk.anchor, site=site, ran=walk.total_passes, later=later,
                       store=walk.store):
                return jax.tree.map(jax.lax.stop_gradient,
                                    query(site, anchor, held, later[ran - 1 + index], store))

            end = jax.lax.fori_loop(0, continued, onward, end)
        reach = bank_point(end)
        goal, halted = end, None
        if best is not None:
            choices = best if documents is None else jnp.pad(best.reshape(rows, -1), ((0, 0), (1, 0)))
            chosen = query_at(choices, rows, tokens, documents, segments)
            goal, halted = _chosen_endpoint(chosen, owned, walk, first, end,
                                            endpoints=term is not None and term.target == "endpoints")
        target = bank_point(goal)
        if walk.estimate is not None and not targeted and walk.mid is None:
            estimate = walk.estimate
        elif query is not None:
            if walk.mid is None:
                point = jax.tree.map(lambda x, y, at=at: refined_point(x, y, at), first, goal)
                when = query_times
            else:
                assert modes is not None
                active = query_at(modes, rows, tokens, documents, segments).astype(bool)
                if halted is not None:
                    active &= ~halted
                point, when, target = _shortcut(walk, first, goal, at, active)
            estimate = bank_point(query(site, walk.anchor, point, when, walk.store))
        else:
            raise ValueError(f"a refinement term needs its field query at {site or 'the model'}")
        last = reach.reshape(flat)
        wide = at_least_fp32(last.dtype)
        errors, travels = document_sums(estimate.reshape(flat), offsets.reshape(flat),
                                        target.reshape(flat), owned.reshape(rows, -1), count, reach=last)
        stream = jnp.sum(jnp.where(owned.reshape(rows, -1) >= 0, jnp.sum(jnp.square(
            walk.anchor.reshape(flat[1:]).astype(wide) + jnp.sum(last.astype(wide), axis=0)), axis=-1), 0))
        sums.append(Sums(errors, travels, stream))
    assert sums, "a refinement term reads at least one site's walk"

    def summed(field: str) -> jax.Array:
        return functools.reduce(jnp.add, (getattr(each, field) for each in sums))

    return Sums(summed("errors"), summed("travels"), summed("stream"))


def refinement_metrics(sums: Sums, terms: jax.Array, masses: jax.Array, drawn: jax.Array) -> dict[str, Ratio]:
    """What a refinement term reports beside itself, each a `Ratio` its microbatches pool: the term over the
    documents whose drawn time (`drawn`, each document's) falls in the low, middle and high third of [0, 1]
    (`refinement/low`, `/mid`, `/high`); the documents' travel over the stream the loop leaves (`/travel`);
    and the share of the real documents (a mass its task scores) that travelled nowhere (`/still`)."""
    real = jax.lax.stop_gradient(masses) > 0
    bands = {"low": drawn < 1 / 3, "mid": (drawn >= 1 / 3) & (drawn < 2 / 3), "high": drawn >= 2 / 3}
    report = {f"refinement/{name}": mass_weighted(terms, jnp.where(within, masses, 0))
              for name, within in bands.items()}
    report["refinement/travel"] = Ratio(jnp.sum(sums.travels), sums.stream)
    still = (sums.travels == 0) & real
    report["refinement/still"] = Ratio(jnp.sum(still.astype(jnp.float32)), jnp.sum(real.astype(jnp.float32)))
    return report


@overload
def estimate(applied: jax.Array | tuple, at: jax.Array) -> jax.Array: ...
@overload
def estimate(applied: jax.Array | tuple, at: MemoryBank) -> MemoryBank: ...
def estimate(applied: jax.Array | tuple, at: FieldPoint) -> FieldPoint:
    """Keep a query's complete state for teacher continuation, and validate its offset and lane geometry."""
    if isinstance(applied, MemoryBank) and isinstance(at, MemoryBank):
        if (jax.tree.structure(applied) == jax.tree.structure(at)
                and all(jnp.shape(made) == jnp.shape(given)
                        for made, given in zip(jax.tree.leaves(applied), jax.tree.leaves(at), strict=True))):
            return applied
    elif isinstance(applied, jax.Array) and isinstance(at, jax.Array) and applied.shape == at.shape:
        return applied
    raise ValueError("a refinement query must return its input's offset and memory shapes")


def query_rngs(key: jax.Array) -> dict[str, jax.Array]:
    """The refinement query's streams from a training step's `key`: the forward's own (`training_rngs`) under
    `REFINEMENT_RNG`, so its dropout never repeats the forward's."""
    return training_rngs(jax.random.fold_in(key, REFINEMENT_RNG))


def document_sums(estimate: jax.Array, first: jax.Array, last: jax.Array, documents: jax.Array,
                  count: int, *, reach: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Each of `count` documents' errors ‖G - Y‖² and travel ‖Y - X‖², each summed over the blocks and the
    document's own tokens and features, of the query's `estimate` (G), the first offsets `first` (X) and the
    last `last` (Y), each `[blocks, B, S, D]`. `documents` (`[B, S]` int32) gives each token's document, from
    0, and -1 a token of none (a window's filler). The travel is cut from the gradient: only G trains. Each
    `[count]`, at least float32."""
    wide = at_least_fp32(estimate.dtype)
    teacher = jax.lax.stop_gradient(last).astype(wide)
    error = jnp.sum(jnp.square(estimate.astype(wide) - teacher), axis=(0, -1))
    end = teacher if reach is None else reach.astype(wide)
    travel = jax.lax.stop_gradient(jnp.sum(jnp.square(end - first.astype(wide)), axis=(0, -1)))
    # A token of no document is summed into a bucket past the documents', which no sum reads.
    ids = jnp.where(documents >= 0, documents, count).reshape(-1)

    def per_document(values: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(values.reshape(-1), ids, num_segments=count + 1)[:count]

    return per_document(error), per_document(travel)
