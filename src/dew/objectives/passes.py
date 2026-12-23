"""How a loss weighs a looped model's passes (`PassWeights`), and what a validation reports of each
(`PassReports`).

A looped decoder (`dew.nn.backbones.decoder_stack.Loop`) runs a block of its layers several times; each pass
can leave the stack as the last one does, through the coda and the final norm (`Loop.exits`), and a loss
can score each pass's exit as it scores the last pass's. Weighing those terms trains every pass count at
once: a model trained so answers at one pass as well as at its last, where a loss of the last pass alone
leaves its earlier passes untrained. Any objective that scores a looped model's exits takes them: a
language model's (`LMObjective`) and a decision model's (`DecisionObjective`) alike.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from flax import struct

from dew._records import JSON
from dew.artifacts import Artifacts
from dew.batch import LOOP_PASSES, Batch
from dew.nn.backbones.looping import exit_objective
from dew.nn.categorical import TokenGate, token_gate
from dew.nn.protocols import Looped, Looping
from dew.objectives.base import Ratio, Weighted
from dew.objectives.refinement import RefinementLoss

PassWeighting = Literal["mean"] | Sequence[float] | Mapping[str, float]
"""Equal shares, a fixed vector, or {"first": w}: pass one at w and the actual output at 1-w."""


@dataclass(frozen=True)
class PassWeights:
    """How a loss weighs a looped model's passes (`PassWeighting`), each pass's term the loss of its exit.

    The loss is `Σ_k w_k loss_k`, `loss_k` the loss of pass k's exit of the one loop, one forward. With no
    cut (`Loop.backprop_steps` None) `loss_k` and its gradient are those of the model with its block run k
    times (`Looping.with_passes(k)`) on the same variables and batch. Under a cut, term k is the cut
    loop's exit k, as its exits are without weights: a pass the cut holds back exits without passing its
    gradient back, so its term trains what the cut leaves open (its coda and the head). It is not the
    separately truncated `with_passes(k)` model's, whose window ends at its own exit.
    "mean" weighs each of the passes the step runs alike (one weight `1/T` over `T` passes); stated weights
    are one a pass, nonnegative, summing to one within their own rounding (each a decimal rounded to the
    nearest double below one, so `n` of them sum to one within `n · 2^-53`). Weights that put everything on
    the last pass are the loss of the last pass alone, the model's own output, which the loss then scores as
    it scores any model's (`over`).
    """

    stated: Literal["mean"] | tuple[float, ...] | float
    score_first: bool = False

    @classmethod
    def of(cls, stated: PassWeighting | None, *, score_first: bool = False) -> PassWeights | None:
        """`stated` checked (`PassWeighting`), None where it is None: the last pass alone."""
        if stated is None:
            return None
        if isinstance(stated, Mapping):
            first = stated.get("first")
            if (set(stated) != {"first"} or isinstance(first, bool) or not isinstance(first, (float, int))
                    or not 0 <= first < 1):
                raise ValueError("pass_weights={'first': w} requires one finite share 0 <= w < 1")
            return cls(float(first), score_first)
        if isinstance(stated, str):
            if stated != "mean":
                raise ValueError(f"pass_weights is 'mean' or one weight a pass, got {stated!r}")
            return cls("mean", score_first)
        weights = tuple(float(weight) for weight in stated)
        if not weights or not all(0.0 <= weight <= 1.0 for weight in weights):
            raise ValueError(f"pass_weights weighs each pass by a share in [0, 1], got {list(weights)}")
        if abs(math.fsum(weights) - 1.0) > len(weights) * 2.0 ** -53:
            raise ValueError(f"pass_weights' shares sum to one, got {list(weights)} "
                             f"(summing to {math.fsum(weights)!r})")
        return cls(weights, score_first)

    def over(self, steps: int) -> tuple[float, ...] | None:
        """Each of `steps` passes' weight in order, None where every weight is the last pass's: the loss of
        the last pass alone, which no pass's exit needs. Stated weights are refused for another count."""
        if self.stated == "mean":
            weights = (1.0 / steps,) * steps
        elif isinstance(self.stated, (int, float)):
            if steps == 1:
                return None
            weights = (self.stated, *(0.0,) * (steps - 2), 1.0 - self.stated)
        elif len(self.stated) != steps:
            raise ValueError(f"pass_weights weighs {len(self.stated)} passes, and the loop runs {steps}")
        else:
            weights = self.stated
        if len(weights) > 1 and self.score_first:
            return weights
        return None if all(weight == 0.0 for weight in weights[:-1]) else weights

    def ran(self, ran: Sequence[jax.Array | bool], dtype: jax.typing.DTypeLike = jax.numpy.float32
            ) -> tuple[jax.Array, ...]:
        """Each pass's weight where a count given per call ran some of a loop's passes (`ran`, whether each
        pass before the last ran, `dew.nn.protocols.ExitPasses.ran`; the last always runs): "mean" weighs
        the passes that ran alike, `1/c` over the `c` of them, and a skipped pass none, as a loop of `c`
        passes weighs its own, each in `dtype`, the terms' (a float64 loss's shares its own); stated weights,
        one a pass of one count, are refused, as `over` refuses them for another."""
        if isinstance(self.stated, (int, float)):
            one = jax.numpy.ones((), dtype)
            if not ran:
                return (one,)
            first = jax.numpy.where(ran[0], jax.numpy.asarray(self.stated, dtype), 0)
            last = jax.numpy.where(ran[0], jax.numpy.asarray(1.0 - self.stated, dtype), one)
            return (first, *(jax.numpy.zeros((), dtype),) * (len(ran) - 1), last)
        if self.stated != "mean":
            raise ValueError("a sampled pass count takes pass_weights='mean' or {'first': w}, "
                             "not a fixed vector of shares")
        held = [jax.numpy.asarray(each, dtype) for each in ran]
        count = 1.0 + functools.reduce(lambda total, each: total + each, held, jax.numpy.zeros((), dtype))
        return (*(each / count for each in held), 1.0 / count)

    def setting_record(self) -> dict[str, JSON]:
        """How it weighs the passes as an objective's training record states it (`Objective.training_record`),
        so a direct resume under other shares is refused (row 16521)."""
        if isinstance(self.stated, tuple):
            shares: list[JSON] = [*self.stated]
            return {"stated": shares, "score_first": self.score_first}
        return {"stated": self.stated, "score_first": self.score_first}

    def exits(self, steps: int) -> tuple[int, ...]:
        """The passes before the last (from 0) whose exits the loss weighs over `steps` passes, at any count
        a run samples: "mean" every one, `{"first": w}` the first, stated shares each of a nonzero share or,
        under `score_first`, the first too. A pass of weight zero runs no exit (`Loop.exits`)."""
        if self.stated == "mean":
            return tuple(range(steps - 1))
        if isinstance(self.stated, (int, float)):
            return (0,) if steps > 1 and (self.stated or self.score_first) else ()
        weights = self.over(steps)
        if weights is None:
            return ()
        return tuple(at for at, weight in enumerate(weights[:-1]) if weight or (at == 0 and self.score_first))

    def scored(self, steps: int, count: int) -> tuple[float, ...]:
        """The weights of `count` exits' terms over `steps` passes (`over`): every pass's where each exits,
        else those of the passes the loss weighs (`exits`) and the last."""
        weights = self.over(steps)
        assert weights is not None, "the loss weighs a pass before the last"
        if count == steps:
            return weights
        return (*(weights[at] for at in self.exits(steps)), weights[-1])

    def of_model(self, model: object) -> tuple[float, ...] | None:
        """Each pass's weight over the passes `model`'s loop runs (`over`), refused for a model that runs
        no loop (it has one pass, whose exit is its output), or for weights on an earlier pass of a loop that
        exits no pass but its last (a tier-3 source's, `exiting`)."""
        loop = model.loop if isinstance(model, Looped) else None
        if loop is None or not isinstance(model, Looping):
            raise ValueError(f"pass_weights weighs a looped model's passes, and a {type(model).__name__} "
                             "runs no loop (dew.nn.protocols.Looped)")
        weights = self.over(loop.steps)
        if weights is not None and not loop.exiting and model.with_passes(exits=True) is None:
            raise ValueError(f"pass_weights scores each earlier pass's exit, and a {type(model).__name__}'s "
                             "loop gives its passes none (`Looping.with_passes(exits=True)`)")
        return weights


def exits_weighed(weights: PassWeights | None, *, every: bool, exit_entropy: float | None,
                  refinement: RefinementLoss | None) -> PassWeights | None:
    """The weights whose passes a loss's exits run (`exiting`): a training step's passes of a nonzero weight
    (`PassWeights.exits`); every pass (None) under the exit objective (`exit_entropy`), beside a refinement
    reading each pass's scores (`RefinementLoss.reads_every_pass`), and where `every` (a validation, which
    reports each pass). The one policy of the LM and decision objectives."""
    if every or exit_entropy is not None or (refinement is not None and refinement.reads_every_pass):
        return None
    return weights


def exiting[M](model: M, weights: PassWeights | None = None) -> M:
    """`model` with each pass of its loop a loss scores leaving as the last does (`Loop.exits`), the same
    parameters: every pass where `weights` is None (an exit objective's, a validation's report of each
    pass), else the passes `weights` weighs (`PassWeights.exits`), so a pass of weight zero runs no coda, a
    loop stating every pass's exit (`Loop(exits=True)`) among them: its zero-weight exits move no loss and
    no gradient. The model as it stands under an exit gate, which weighs every pass (`Loop.exit_gate`), or
    where every pass it is asked for exits already (`Loop.exiting_passes`)."""
    assert isinstance(model, Looped) and isinstance(model, Looping) and model.loop is not None
    steps = model.loop.steps
    named = None if weights is None else weights.exits(steps)
    every = named is None or len(named) == steps - 1
    if model.loop.exit_gate or (every and model.loop.exiting_passes == steps - 1):
        return model
    passing = model.with_passes(exits=True if every else named)
    assert passing is not None, "a model whose loop exits no pass is refused first (`PassWeights.of_model`)"
    return passing


def weighed(weights: Sequence[float | jax.Array], terms: Sequence[jax.Array]) -> jax.Array:
    """`Σ_k weights[k] · terms[k]` in pass order, each term in its own dtype: the passes' terms of one loss,
    each a pass's per-token or per-question loss, combined before the loss's mean, whose mass every pass
    shares."""
    return functools.reduce(lambda total, term: total + term,
                            (weight * term for weight, term in zip(weights, terms, strict=True)))


@struct.dataclass
class PassReports:
    """What a validation scored of each pass of a looped model, its passes in order, beside the run's own
    report of its last pass (`Objective._validation_scores`, `Objective.evaluate`): each pass's loss
    statistics, the run's loss had it weighed that pass alone (None where no loss was asked), and the
    artifacts its metrics read. `depths` names each reported pass count explicitly when non-contiguous
    (e.g. `(1, 2, 4, 8)`), defaulting to `1..len(passes)`."""

    passes: tuple[tuple[Ratio | Weighted | None, Artifacts | None], ...]
    depths: tuple[int, ...] | None = struct.field(pytree_node=False, default=None)

    @property
    def labels(self) -> tuple[int, ...]:
        """The pass count each entry reports: `depths`, else `1..len(passes)`."""
        return self.depths if self.depths is not None else tuple(range(1, len(self.passes) + 1))

    @property
    def by_depth(self) -> dict[int, tuple[Ratio | Weighted | None, Artifacts | None]]:
        """Each entry by the pass count it reports (`labels`): what a batch's report holds of a depth, which
        another batch's may not report (row 19814)."""
        return dict(zip(self.labels, self.passes, strict=True))

    def beside(self, produced: Artifacts | None) -> tuple:
        """`produced`, an objective's own artifacts (its model's output, and its passes' where it reports
        them, a `PassReports`), with these passes' loss statistics beside its own passes' artifacts, by pass
        count, over every count either reports, in order: its model's output as it is, a pass it reports no
        artifacts of holding its loss alone, and one it reports no loss of its artifacts alone (a mixed
        distillation's losses a depth beside its student's own scores, rows 19760, 19767)."""
        artifacts = () if produced is None else produced if isinstance(produced, tuple) else (produced,)
        own = next((artifact for artifact in artifacts if isinstance(artifact, PassReports)), None)
        scored = {} if own is None else {label: read for label, (_, read) in own.by_depth.items()}
        losses = {label: statistics for label, (statistics, _) in self.by_depth.items()}
        labels = tuple(sorted({*losses, *scored}))
        output = tuple(artifact for artifact in artifacts if not isinstance(artifact, PassReports))
        merged = tuple((losses.get(label), scored.get(label)) for label in labels)
        return (*output, PassReports(merged, labels))


def validate_val_passes(
    model: object, val_passes: tuple[int, ...], val_primary_pass: int | None, *,
    has_layer_adaptation: bool,
) -> None:
    """Validate explicit validation pass depths against `model`'s loop configuration and count support."""
    if not val_passes and val_primary_pass is None:
        return
    from dew.nn.backbones.looping import model_count_refusal

    loop = model.loop if isinstance(model, Looped) else None
    if loop is None:
        raise ValueError("val_passes and val_primary_pass require a looped model")
    if (refused := model_count_refusal(model)) is not None:
        raise ValueError(refused)
    if has_layer_adaptation:
        raise ValueError("val_passes and val_primary_pass cannot be combined with "
                         "ChunkAdaptation(layers=...)")
    if val_passes and (
        len(set(val_passes)) != len(val_passes)
        or any(isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= loop.steps
               for k in val_passes)
    ):
        raise ValueError(f"val_passes must be unique ints in [1, {loop.steps}], got {val_passes}")
    if val_primary_pass is not None and (
        isinstance(val_primary_pass, bool) or not isinstance(val_primary_pass, int)
        or not 1 <= val_primary_pass <= loop.steps
    ):
        raise ValueError(
            f"val_primary_pass must be an int in [1, {loop.steps}], got {val_primary_pass}")


def primary_val_depth(val_passes: tuple[int, ...], val_primary_pass: int | None) -> int | None:
    """Primary validation pass depth from `val_primary_pass` or the last entry of `val_passes`."""
    return val_primary_pass if val_primary_pass is not None else (val_passes[-1] if val_passes else None)


def with_primary_pass(batch: Batch, val_passes: tuple[int, ...], val_primary_pass: int | None) -> Batch:
    """Attach `LOOP_PASSES` for the primary validation pass depth when not already present in `batch`."""
    primary = primary_val_depth(val_passes, val_primary_pass)
    return {**batch, LOOP_PASSES: jnp.asarray(primary, jnp.int32)} if (
        primary is not None and LOOP_PASSES not in batch) else batch


def map_val_passes(
    val_passes: tuple[int, ...], val_primary_pass: int | None, score_depth: Callable,
):
    """Evaluate `score_depth` once per requested validation depth via a single `lax.map`."""
    primary = primary_val_depth(val_passes, val_primary_pass)
    scored = val_passes if primary is None or primary in val_passes else (*val_passes, primary)
    stacked = jax.lax.map(score_depth, jnp.asarray(scored, jnp.int32))
    by_depth = {d: jax.tree.map(lambda leaf, i=i: leaf[i], stacked) for i, d in enumerate(scored)}
    return by_depth[val_passes[-1] if primary is None else primary], by_depth, val_passes


def reported_exit_passes(scores, batch: Batch, *, pass_weights, row_mean: Callable,
                         token_scores_cls: type, losses: bool):
    """Last pass's token scores, plus per-pass `PassReports` when `pass_weights` and `scores.exits` hold."""
    assert scores.correct is not None
    scored = token_scores_cls(scores.losses, scores.weights, scores.correct)
    if pass_weights is None or scores.exits is None:
        return scored
    terms, _, right, ran = scores.exits
    assert right is not None, "a scoring predicts every pass"
    ran = (*ran, True) if ran else (True,) * len(terms)
    reported = []
    for term, correct, each in zip(terms, right, ran, strict=True):
        weights = scores.weights if isinstance(each, bool) else scores.weights * each.astype(
            scores.weights.dtype)
        mass = jax.lax.stop_gradient(row_mean(weights, batch).total) if losses else None
        loss = None if mass is None else Ratio(row_mean(term, batch, weights=weights).total, mass)
        reported.append((loss, token_scores_cls(term, weights, correct)))
    return scored, PassReports(tuple(reported))


def ce_gate_values(
    ce_gate: TokenGate, losses: jax.Array, logits: jax.Array | None, distilled, width,
) -> jax.Array | None:
    """Resolve the detached per-token CE gate (`TokenGate`) from distilled, loss, or logit terms."""
    if ce_gate == "none":
        return None
    if distilled is not None and distilled.gate is not None:
        return distilled.gate.astype(width)
    if ce_gate == "probability":
        return token_gate(losses[..., None], losses, ce_gate).astype(width)
    assert logits is not None
    return token_gate(logits, losses, ce_gate).astype(width)


def combine_ce_terms(
    losses: jax.Array, weights: jax.Array, ce_weights: jax.Array, batch: Batch, *,
    passes, exit_entropy: float | None, pass_over: Callable[[int, Sequence], Sequence],
    held: Callable[[jax.Array], jax.Array], mass_of: Callable,
    row_mean: Callable, shares: Callable[[jax.Array, jax.Array], jax.Array],
    gate: jax.Array | None, width, counted: jax.Array, ce_mass_of: Callable | None = None,
):
    """Combine single-pass, `pass_weights`, or `exit_entropy` CE terms with optional detached `gate`.
    The per-token denominator stays the ungated token mass (`mass_of`) so gating scales per-token CE
    without renormalizing the gate away; a loss normalizing its targets' weights takes its gated CE over its
    own gated mass (`ce_mass_of`, `held` its gated weighing; row 19305), the mass returned the ungated, and
    one with no `ce_mass_of` that one."""
    non_ce: list[jax.Array] = []
    extra_reported: dict[str, Ratio] = {}
    if passes is not None and exit_entropy is None:
        over = pass_over(len(passes[0]), passes[3])
        term = weighed(over, tuple(map(held, passes[0])))

        def over_passes(weigh):
            return weighed(over, tuple(map(weigh, passes[0])))
        combined = over_passes
        ce_total = row_mean(term, batch, weights=ce_weights).total
        units = shares(term, ce_weights)
    elif passes is not None and exit_entropy is not None:
        pass_losses, gates, _, _ = passes
        term, expected, entropy = exit_objective(tuple(map(held, pass_losses)), gates, exit_entropy, width)

        def expected_over_exits(weigh):
            return exit_objective(tuple(map(weigh, pass_losses)), gates, 0.0, width)[1]
        combined = expected_over_exits
        if gate is None:
            ce_total = row_mean(term, batch, weights=weights).total
            units = shares(term, weights)
        else:
            ce_total = row_mean(expected, batch, weights=ce_weights).total
            ent_term = -jnp.asarray(exit_entropy, width) * entropy
            non_ce.append(row_mean(ent_term, batch, weights=weights).total)
            units = shares(expected, ce_weights) + shares(ent_term, weights)
        extra_reported["exit_ce"] = Ratio(row_mean(expected, batch, weights=weights).total, counted)
        extra_reported["exit_entropy"] = Ratio(row_mean(entropy, batch, weights=weights).total, counted)
    else:
        def one_pass(weigh):
            return weigh(losses)
        combined = one_pass
        ce_total = row_mean(held(losses), batch, weights=ce_weights).total
        units = shares(held(losses), ce_weights)
    # The pass aggregation once, each mass of it: the ungated, and a gated normalized loss's own.
    mass_weights, mass = mass_of(combined)
    ce_mass = mass if ce_mass_of is None else ce_mass_of(combined)[1]
    if gate is not None:
        extra_reported["distill/gate_mean"] = Ratio(row_mean(gate, batch, weights=weights).total, counted)
        extra_reported["distill/gated_ce"] = Ratio(ce_total, ce_mass)
    return Ratio(ce_total, ce_mass), mass, mass_weights, units, non_ce, extra_reported
