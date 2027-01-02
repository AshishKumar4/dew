"""One `Trainer.fit` call's records: what it was asked for (`FitPlan`, its validation splits resolved by
`validation_suites`), what its loop carries from step to step (`FitRun`), and how the loop reads its
training stream (`waited_read`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import functools
import hashlib
import json
import logging
import math
import os
import time
import types
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import grain.python as pygrain
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.early_stopping import EarlyStopping
from jax.sharding import Mesh

from dew import _position
from dew._coordination import (
    SharedStop,
    agreed,
    agreed_next,
    agreed_reads,
    from_every_process,
    landed_together,
    participants,
    pool_size,
)
from dew._heap import settled
from dew._interrupts import interrupts_kept, interrupts_landed, interrupts_let
from dew._records import JSON, integers
from dew.batch import (
    CLOSES_WINDOW,
    CONSUMED_COUNT,
    EXAMPLES_CONSUMED,
    TOKENS,
    TRAINING_FLOPS,
    VALID_ROWS,
    Batch,
    ConsumedCount,
    Variables,
)
from dew.checkpoints import Checkpoints
from dew.data.dataset import (
    Checkpointable,
    DataPartition,
    Ends,
    Loader,
    PhasedStream,
    Position,
    Stage,
    StepPhases,
    closed,
    row_field,
    rows_of,
    stream_ends,
)
from dew.data.handed import Handed, native
from dew.data.pipeline import Dataset
from dew.data.plan import DataResume, PlanChanged
from dew.data.ramp import RampedStream
from dew.distributed.batches import (
    DevicePrefetchIterator,
    Reads,
    restore_position,
    source_place,
    split_fields,
)
from dew.distributed.placement import MeshSpec, Placement, placed_shapes
from dew.held_updates import waiting
from dew.objectives.base import Initializer, Metric, Objective, TrainingScalar
from dew.optim import OptimConfig
from dew.optim_schedules import reclocked
from dew.scores import Summary
from dew.state import Accumulation, Count, Open, TrainState, last_commit, local_count, update_open
from dew.telemetry.profile import Profiler, region
from dew.telemetry.records import EvaluationFailed
from dew.training._lowering import LaunchedStep, launched_step
from dew.training.budget import EVAL_AT_CHECKPOINT, Pause, Plateau, every_step, pass_point, recorded
from dew.training.cadence import AtSteps, Cadence, Counted, PassEnds
from dew.training.contest import Contest, branched, kept_of
from dew.training.cooldown import Branch, Cooldowns
from dew.training.evaluation import Declared, EvalSuite, Evaluation, Split, SplitLoss, episodic
from dew.training.interval import Interval, LogWriter, Taken, TokenClock
from dew.training.memory import CodeBounded, code_bytes
from dew.training.model_flops import model_shapes
from dew.training.observe import Observe
from dew.training.profiling import ProfileWindow, start_capture, stop_capture
from dew.training.rollout import Rewinding, Rollout, rolled_out
from dew.training.runtime import Preempted, PreemptionNotice, StartupPreempted, starting, stopping_point
from dew.training.selection import Best, HeldBest

if TYPE_CHECKING:
    from concurrent.futures import Future

    from dew.nn.kernels.begun import Compiling
    from dew.training._candidates import RunShape, StepSettings
    from dew.training.distributed import StartBuild
    from dew.training.ladder import Plan
    from dew.training.phase_passes import PhasePasses
    from dew.training.planning import Planned
    from dew.training.reading import Timing
    from dew.training.stages import StageLocal
    from dew.training.startup import Startup
    from dew.training.transaction import Committed

_log = logging.getLogger(__name__)


def validation_suites(dataset: Loader, validation: Mapping[str, Split | EvalSuite] | None,
                      metrics: Sequence[Metric], eval_every: Cadence | str) -> dict[str, EvalSuite]:
    """Every split `fit` validates, by name, with its metrics and cadence
    resolved (a share of the run's length, `str`, as a suite's `every` takes it): `dataset.val` alone is
    the one suite `val`."""
    if validation is None:
        if metrics and dataset.val is None:
            # Else the metrics would never be scored, and the run would not say so.
            raise ValueError("metrics score validation data: give the dataset a val split, or validation=")
        # `val` is read only when a pass is scheduled; a dataset need not hold one.
        validation = {"val": dataset.val} if (eval_every or metrics) and dataset.val is not None else {}
    elif not validation:
        raise ValueError("validation must contain a split")
    suites = {}
    for name, entry in validation.items():
        suite = entry if isinstance(entry, EvalSuite) else EvalSuite(entry)
        # A split scored by its episodes scores what they declare; fit's metrics are its data splits'.
        inherited = suite.data.metrics if episodic(suite.data) else tuple(metrics)
        suites[name] = EvalSuite(suite.data, tuple(suite.metrics) or inherited,
                                 eval_every if suite.every is None else suite.every)
    return suites


def declarations(suites: Mapping[str, EvalSuite], metrics: Sequence[Metric],
                 summaries: Sequence[Summary], *, loss: bool) -> dict[str, tuple[Declared, ...]]:
    """Every score a fit declares, by split: each suite's metrics (fit's own `metrics` as `val` where it
    validates no suite), beside them the split's loss where the objective defines one (`loss`), the split
    is scored by its batches (an episodic one scores its episodes alone, `episodic`) and no metric of the
    suite is named `loss` (`SplitLoss`), and the summaries in their namespace
    (`Summary.SPLIT`), which no split can be named. Its selections resolve against this and its rankings
    read their aggregates' scores off it, one declaration for both. A summary is refused where it repeats
    another's name or weighs a score no evaluation records (`Summary.check`, the objective's validation
    loss only where it defines one)."""
    names = [summary.name for summary in summaries]
    if len(names) != len(set(names)):
        raise ValueError(f"summaries are named apart, and {names} repeats one")
    for summary in summaries:
        summary.check(suites, loss)
    declared: dict[str, tuple[Declared, ...]] = {
        split: (*suite.metrics, *((SplitLoss(),) if loss and not episodic(suite.data)
                                  and all(metric.name != "loss" for metric in suite.metrics) else ()))
        for split, suite in suites.items()} or {'val': tuple(metrics)}
    if summaries:
        declared[Summary.SPLIT] = tuple(summaries)
    return declared




class WindowStart(NamedTuple):
    """Where a run's open window began (`FitRun.window_start`): the step its last commit stands at, the data
    position after it, the examples consumed and microbatches dispatched there, and the call putting a
    rewinding rollout back there (`dew.training.rollout.Rewinding`), None for none."""

    step: int
    position: _position.Place
    consumed: int
    microbatches: int | None
    rewind: Callable[[], None] | None


class Scoring(NamedTuple):
    """What one step's evaluation scores and for whom (`FitPlan.scoring`), decided once at the step's
    boundary and read unchanged by its evaluation (`suites`) and its save (`ranks`, `stops`)."""

    scored: bool
    """Whether the step's save is scored (`FitPlan.scores_at_save`): its evaluation runs for it."""
    suites: tuple[str, ...] | None
    """The suites the step's evaluation runs, every suite where None: those its cadences make due and those
    its save asks for (`FitPlan.saved_suites`), none where it is scored for no policy."""
    ranks: tuple[bool, ...]
    """Whether each of the run's `best` policies ranks the step's evaluation."""
    stops: bool
    """Whether the run's `stop` counts it."""


@dataclasses.dataclass(frozen=True)
class FitPlan:
    """What one `Trainer.fit` call was asked for."""

    dataset: Loader
    steps: int | None
    log_every: int | Counted
    eval_every: Cadence | str
    tokens: int | None
    checkpoint_every: Cadence | datetime.timedelta
    checkpoint_final: bool
    local_every: Cadence
    metrics: Sequence[Metric]
    preview: bool
    """Whether its evaluations draw a preview: `fit`'s ask, where rank zero's tracker receives it."""
    scored_to: str | None = None
    keep_scores: bool = False
    """Rank zero's decision to write artifacts. Only the writer needs the output path."""
    preview_programs: bool = False
    """Whether its evaluations' programs are compiled with the preview's (`warmed_ahead`): `fit`'s ask alone,
    which a tracker only receives, so a run compiled ahead, which holds none, compiles the preview its
    tracked run draws (row 19793)."""
    best: tuple[Best, ...] = ()
    stop: Plateau | None = None
    pause: tuple[int | None, int | None, int | None] = (None, None, None)
    """The step, the real tokens and the consumed examples a `Pause` ends the run at (`Pause.at`)."""
    suites: Mapping[str, EvalSuite] = dataclasses.field(default_factory=dict)
    held_best: bool = False  # a restore_best without Checkpoints (`HeldBest`)
    restore_best: bool = False
    """Whether the run returns the model it ranked best (`Trainer.fit`'s `restore_best`)."""
    """Every validation split by name, its metrics and cadence resolved."""
    summaries: tuple[Summary, ...] = ()
    """The scalars each step whose evaluations score every split they weigh forms (`Summary`)."""
    branches: tuple[Branch, ...] = ()
    """The run's cooldown branches (`dew.training.cooldown`)."""
    declared: Mapping[str, tuple[Declared, ...]] = dataclasses.field(default_factory=dict)
    """Every score the fit declares, by split (`declarations`)."""
    observe: Observe | None = None
    window: int = 1
    """The batches an update adds up (`Trainer.accumulation`): what the run's planned updates and its
    explicit step lists' committed updates count past (`AtSteps`)."""
    after_programs: Callable[[TrainState], None] | None = None
    """Programs a configured run applies to the returned state, collected over its shapes."""

    @property
    def validation(self) -> bool:
        return bool(self.suites)

    @property
    def listed_updates(self) -> tuple[int, ...]:
        """The committed updates the run's explicit step lists name (`AtSteps`), every cadence's and suite's,
        in order: those its loop reads its state's committed updates at (`FitRun.committed_updates`)."""
        cadences = (self.eval_every, self.checkpoint_every, self.local_every,
                    *(suite.every for suite in self.suites.values()))
        listed = (every for every in cadences if isinstance(every, AtSteps) and every.clock == "updates")
        return tuple(sorted({step for every in listed for step in every.steps}))

    def finished(self, step: int, real: int, consumed: int = 0) -> bool:
        """Whether a run-length cap has been reached, after `real` tokens and `consumed` examples: its
        steps, its tokens, or its bound in examples, which the run's own count reaches (`Loader.examples`;
        where its data started again, before its stream runs out: `admitted`)."""
        bound = self.dataset.examples
        return ((self.steps is not None and step >= self.steps)
                or (self.tokens is not None and real >= self.tokens)
                or (bound is not None and consumed >= bound))

    def paused(self, step: int, real: int, consumed: int = 0) -> bool:
        """Whether the run has reached where its `Pause` ends it, after `real` tokens and `consumed`
        examples."""
        at, tokens, examples = self.pause
        return ((at is not None and step >= at) or (tokens is not None and real >= tokens)
                or (examples is not None and consumed >= examples))

    def ended(self, step: int, real: int, consumed: int = 0) -> bool:
        """Whether this fit has nothing left to train: its budget reached, or its pause."""
        return self.finished(step, real, consumed) or self.paused(step, real, consumed)

    def horizon(self, real: int) -> int | None:
        """The least count of committed tokens past `real` at which something this plan reads of the
        clock changes: its budget, its pause, the next multiple of each cadence of tokens, a cooldown
        branch's tokens, or the end of a schedule's stage. None where nothing it reads does."""
        cadences = (self.log_every, self.eval_every, self.checkpoint_every, self.local_every,
                    *(suite.every for suite in self.suites.values()))
        nexts = [(real // every.every + 1) * every.every for every in cadences
                 if isinstance(every, Counted) and every.clock == "tokens"]
        branches = [branch.at.every for branch in self.branches
                    if isinstance(branch.at, Counted) and branch.at.clock == "tokens"]
        ends = (self.tokens, self.pause[1], *(self.dataset.token_ends or ()), *nexts, *branches)
        return min((end for end in ends if end is not None and end > real), default=None)

    def committed(self, interval: Interval, clock: TokenClock, state: TrainState) -> int:
        """The run's committed tokens after its latest step, as this plan reads them: read off the
        devices, with the tokens `state`'s open window holds, where the clock's bound reaches the next
        count the plan reads (`horizon`), and otherwise the count of its last read, which falls on no
        budget, cadence or stage the latest step's count could not, so the loop does not wait on that
        step."""
        horizon, bound = self.horizon(clock.read), clock.bound
        if horizon is not None and (bound is None or bound >= horizon):
            clock.reread(*interval.clocked(state.pending_tokens))
        return clock.read

    @property
    def scored(self) -> tuple[Metric, ...]:
        """Fit's metrics and every suite's, each instance once: two suites' instances of one metric
        are both a selection's to name."""
        every = (*self.metrics, *(metric for suite in self.suites.values() for metric in suite.metrics))
        return tuple({id(metric): metric for metric in every}.values())

    @property
    def evaluates(self) -> bool:
        """Whether the run evaluates at all: midway (`evaluates_midway`) or at its end, which validates
        where it names a split, a cadence, a ranking or a stop."""
        return bool(self.validation or self.eval_every or self.best or self.stop or self.held_best)

    @property
    def evaluates_midway(self) -> bool:
        """Whether an evaluation can run before the end's: on a cadence shorter than the run, or to
        rank a checkpoint written before its end (`midway_suites`, `scores_at_save`)."""
        return self._before_end(self.eval_every) or self.midway_suites() != () or (
            self.scores_at_save(paused=False) and self._before_end(self.checkpoint_every))

    def midway_suites(self) -> tuple[str, ...] | None:
        """The suites an evaluation before the end's can score, which `Evaluator.warm` warms (row 15995):
        each whose cadence falls before the end, and those a checkpoint its cadence writes before the end
        scores (`saved_suites`); every suite (None) where those are. A pause ends the fit, which scores
        there as at its end."""
        saving = self.scores_at_save(paused=False) and self._before_end(self.checkpoint_every)
        saved = self.saved_suites(paused=False) if saving else ()
        if saved is None:
            return None
        return tuple(name for name, suite in self.suites.items()
                     if name in saved or self._before_end(suite.every))

    def _before_end(self, every: Cadence | str | datetime.timedelta | None) -> bool:
        """Whether the cadence `every` falls before the run's end."""
        if every == EVAL_AT_CHECKPOINT:
            return self._before_end(self.checkpoint_every)
        if isinstance(every, AtSteps):
            window = self.window if every.clock == "updates" else 1
            return every.before(None if self.steps is None else self.steps // window)
        if isinstance(every, Counted):
            length = {"tokens": self.tokens, "examples": self.dataset.examples}[every.clock]
            return length is None or every.every < length
        if isinstance(every, PassEnds):
            return every.before(self.steps)
        return bool(every) and (self.steps is None or not isinstance(every, int) or every < self.steps)

    @staticmethod
    def falls(every: Cadence | str | datetime.timedelta, step: int,
              counts: Mapping[str, tuple[int, int]] | None = None, *,
              checkpoint_due: bool = False) -> bool:
        """Whether a cadence of steps (`int`), an explicit step list (`AtSteps`, on the clock `counts` holds
        the step's count of: its committed updates or its steps), a counted clock (`Counted`), the ends
        of passes of unlike steps (`PassEnds`), or `eval_every='checkpoint'` falls on `step`; a duration or
        none never does here."""
        if every == EVAL_AT_CHECKPOINT:
            return checkpoint_due
        if isinstance(every, AtSteps | Counted):
            return every.due(counts or {})
        if isinstance(every, PassEnds):
            return every.due(step)
        return isinstance(every, int) and bool(every) and step % every == 0

    @staticmethod
    def cadences(loader: Loader, validation: Mapping[str, Split | EvalSuite] | None,
                 metrics: Sequence[Metric], steps: int | None, tokens: int | None, accumulation: int,
                 written: tuple[Cadence | str, Cadence | str, Cadence | str | datetime.timedelta],
                 checkpoints: Checkpoints | None = None, examples: int | None = None) -> tuple[
                     int | Counted, Cadence | str, Cadence | datetime.timedelta, Cadence,
                     dict[str, EvalSuite]]:
        """`fit`'s log, validation and checkpoint cadences, its `checkpoints`' local one
        (`Checkpoints.local_every`), and its suites' (`validation_suites`), each
        written as steps, a list of updates or steps (`AtSteps`, `updates:a,b`, `steps:a,b`; a log's cadence
        recurs), a duration, `'checkpoint'` (`eval_every`), a pass of the data as `'epoch'` or `'passes'`
        (validation's and the checkpoints', `pass_point`), or a share of the run such as "5%"."""
        def cadence(value, name: str) -> Cadence:
            return every_step(value, steps, tokens, accumulation, name=name, examples=examples)

        def passing(value, name: str) -> Cadence:
            return cadence(pass_point(value, loader, accumulation, name=name), name)

        def eval_cadence(value, name: str, saved_cadence) -> Cadence | str:
            if value == EVAL_AT_CHECKPOINT:
                if not saved_cadence:
                    raise ValueError(f"{name}='checkpoint' requires checkpoint_every")
                return EVAL_AT_CHECKPOINT
            return passing(value, name)

        log_every, eval_every, checkpoint_every = written
        logged = cadence(log_every, "log_every")
        if not logged or isinstance(logged, AtSteps | PassEnds):
            raise ValueError(f"log_every must be a positive cadence, got {log_every!r}")
        saved = checkpoint_every if isinstance(checkpoint_every, datetime.timedelta) else passing(
            checkpoint_every, "checkpoint_every")
        evaluated = eval_cadence(eval_every, "eval_every", saved)
        suites = {
            name: dataclasses.replace(suite, every=eval_cadence(suite.every, f"{name}'s every", saved))
            for name, suite in validation_suites(loader, validation, metrics, evaluated).items()
        }
        local = None if checkpoints is None else cadence(checkpoints.local_every, "local_every")
        return logged, evaluated, saved, local, suites

    @property
    def example_points(self) -> tuple[int, ...]:
        """The consumed examples its cooldown branches of examples begin at (`Counted`)."""
        return tuple(branch.at.every for branch in self.branches
                     if isinstance(branch.at, Counted) and branch.at.clock == "examples")

    def recorded(self, config: OptimConfig | None, accumulation: int, *, clocked: bool = False
                 ) -> dict[str, JSON]:
        """The cadences this plan resolved and the warmups of `config`'s schedules over its updates,
        `accumulation` microsteps each, or as written over a `clocked` run's progress, as the run's
        start records them (`dew.telemetry.FitStarted`)."""
        warmups = {} if config is None else config.warmups(
            None if self.steps is None else self.steps // accumulation, clocked=clocked)
        suites = {f"{name}.every": recorded(suite.every) for name, suite in self.suites.items()
                  if suite.every != self.eval_every}
        local = {} if self.local_every is None else {"local_every": recorded(self.local_every)}
        if self.branches:
            local["cooldowns.at"] = [branch.recorded() for branch in self.branches]
        return {"log_every": recorded(self.log_every), "eval_every": recorded(self.eval_every),
                "checkpoint_every": recorded(self.checkpoint_every), **local, **suites,
                **{f"warmup_steps.{name}": value for name, value in warmups.items()}}

    def plateaued(self, run: FitRun, scores: Mapping[str, float]) -> bool:
        """Whether the run's `Plateau` stops it at this step's `scores`: its count of evaluations
        without improvement held in the run's control, so a resume counts on (`Checkpoints.control`)."""
        stop = self.stop
        if stop is None:
            return False
        assert isinstance(stop.metric, str) and stop.split is not None, (
            "fit binds the stopping selector before stepping"
        )
        name = f'{stop.split}/{stop.metric}'
        if name not in scores:
            return False
        value = scores[name] if stop.mode == 'min' else -scores[name]
        if not math.isfinite(value):
            return False
        key = f'plateau:{name}'
        held = run.stop_control.get(key)
        rule = {'mode': stop.mode, 'evals': stop.evals, 'min_delta': stop.min_delta}
        if held is not None and held.get('rule') != rule:
            raise ValueError(
                "Plateau policy differs from the resumed checkpoint; resume with the same stopping rule"
            )
        if held is not None and held.get('step') == run.current:
            return held['bad'] >= stop.evals
        # Flax's recurrence, which stops at its `patience`-th bad evaluation past the first.
        stopping = EarlyStopping(min_delta=stop.min_delta, patience=stop.evals - 1)
        if held is not None:
            stopping = stopping.replace(best_metric=held['best'], patience_count=held['bad'])
        stopping = stopping.update(value)
        run.stop_control[key] = {'best': stopping.best_metric, 'bad': stopping.patience_count,
                                 'step': run.current, 'rule': rule}
        return stopping.should_stop

    def due(self, step: int, counts: Mapping[str, tuple[int, int]] | None = None, *,
            checkpoint_due: bool = False) -> tuple[str, ...]:
        """The suites whose own cadence falls on `step`, sharing `checkpoint_due` when tied to saves."""
        return tuple(name for name, suite in self.suites.items()
                     if self.falls(suite.every, step, counts, checkpoint_due=checkpoint_due))

    def scores_at_save(self, *, paused: bool) -> bool:
        """Whether a checkpoint written between evaluations is scored (`saved_suites`; rows 15980, 15993,
        18907, 19145, 19330): a deliberate pause scores wherever the run validates; a periodic cadence save
        scores where a policy needs it to rank anything before the end (`_scorers`)."""
        if paused:
            return bool(self.best or self.stop or self.validation)
        return any(self._scorers(paused=False))

    def saved_suites(self, *, paused: bool) -> tuple[str, ...] | None:
        """The suites a checkpoint written between evaluations scores where it is scored (`scores_at_save`):
        what the policies scoring it read (`_scorers`, `_read`), never every suite where they name some; with
        no `best`, in a run that restores its best or at a pause, its first suite, whose loss ranks the run's
        steps (`rankings`). Every suite (None) where a policy scoring it ranks in code over its suites
        (`Best.score`)."""
        scorers = self._scorers(paused=paused)
        reads = [self._read(selection) for selection, scores in zip(self._policies, scorers, strict=True)
                 if scores]
        if any(read is None for read in reads):
            return None
        first = not self.best and bool(self.validation) and (paused or self.restore_best)
        named = {name for read in reads if read is not None for name in read}
        named.update((next(iter(self.suites)),) if first else ())
        return tuple(name for name in self.suites if name in named)

    def scoring(self, due: Sequence[str], evaluating: bool, *, saved: bool, paused: bool) -> Scoring:
        """What a step's evaluation scores and for whom (`Scoring`), decided at its boundary: the suites `due`
        and those a `saved` step's save asks of it where it is scored (`scores_at_save`, `saved_suites`), and
        the policies that rank or count it, every one where it is `evaluating` by a cadence (or the end,
        `Trainer._saves`'s own), whose scores a policy reads, a missing one read as missing
        (`MetricScores`), else those the save is scored for (`_scorers`), a `paused` one's every policy: none
        ranks or stops on scores it never asked of a save (row 19330)."""
        scored = saved and self.scores_at_save(paused=paused)
        every = (True,) * len(self._policies)
        policies = self._scorers(paused=paused) if scored and not evaluating else every
        asked = self.saved_suites(paused=paused) if scored else ()
        return Scoring(scored, None if asked is None else tuple(dict.fromkeys((*due, *asked))),
                       policies[:len(self.best)], all(policies[len(self.best):]))

    @property
    def _policies(self) -> tuple[Best | Plateau, ...]:
        """The run's `best` policies, then its `stop`: what a save is scored for (`_scorers`)."""
        return (*self.best, *(() if self.stop is None else (self.stop,)))

    def _scorers(self, *, paused: bool) -> tuple[bool, ...]:
        """Whether a checkpoint written between evaluations is scored for each of the run's policies
        (`_policies`), by what that policy reads (`_read`): at a pause, every policy; at a periodic save,
        those whose own evaluations rank no step before the end (rows 15980, 18907, 19330): one reading a
        training scalar, which the step's evaluation carries (row 15993), and one reading a suite that runs
        on no cadence (row 19145). A policy whose suites all run on cadences ranks the steps their
        evaluations score, a winner among them saved there (`dew.checkpoints._room.ranked_candidates`), and a
        periodic save between them stays a recovery save, scored by none and evaluating nothing, whatever
        another policy's needs are."""
        reads = [self._read(selection) for selection in self._policies]
        if paused:
            return (True,) * len(reads)
        return tuple(read == () or any(suite.every is None for suite in (
            self.suites.values() if read is None else (self.suites[name] for name in read)))
            for read in reads)

    def _read(self, selection: Best | Plateau) -> tuple[str, ...] | None:
        """The suites a policy reads: every suite (None) for a score in code (`Best.score`), which names
        none, a run of no suite's reading its training reports alone (none); a summary's, the suites among
        the splits it weighs (`Summary.weights`); its split where that is a suite; none for a training
        scalar."""
        if isinstance(selection, Best) and selection.score is not None:
            return None if self.suites else ()
        if selection.split == Summary.SPLIT:
            summary = next(each for each in self.summaries if each.name == str(selection.metric))
            return tuple(dict.fromkeys(name for score in summary.weights
                                       if (name := score.rpartition("/")[0]) in self.suites))
        split = selection.split
        return (split,) if split is not None and split in self.suites else ()


def settled_heap(run: FitRun, *, compiled: bool = False) -> None:
    """Settle the process's heap before a fit's steps (`dew._heap.settled`): after each compile of its step
    (`compiled`: its first, a ramp stage's, a phase's; row 8760: a compile mid-fit too), and once a fit whose
    step the process held (`FitRun.settled`)."""
    if run.settled and not compiled:
        return
    run.settled = True
    settled()


@dataclasses.dataclass(frozen=True)
class Asked:
    """The work a step's cadences ask for that reads or saves the run's state between updates: its checkpoint,
    its local copy, the `suites` due and whether any evaluation is, and a cooldown `branch`."""

    checkpoint: bool = False
    local: bool = False
    suites: tuple[str, ...] = ()
    evaluation: bool = False
    branch: Branch | None = None

    def joined(self, later: Asked) -> Asked:
        """This work and what a `later` step of the same update asks, each once."""
        return Asked(self.checkpoint or later.checkpoint, self.local or later.local,
                     tuple(dict.fromkeys((*self.suites, *later.suites))),
                     self.evaluation or later.evaluation, self.branch or later.branch)


def signature_digest(signature: Hashable) -> str:
    """The digest of a step's batch signature (`batch_signature`, keyed by its phase's passes), which names
    the step compiled for it in a run's records (`StepCompiled.signature`, `ProfileTraced.signature`; each
    plan a contest runs its own, `dew.training.contest.Contest.launching`), computed once a compile."""
    return hashlib.sha256(repr(signature).encode()).hexdigest()[:16]


@dataclasses.dataclass
class FitRun:
    """One `Trainer.fit` call's progress: what its loop carries from step
    to step and what its cleanup reads however the run ends."""

    started: float
    startup: Startup
    """Startup from fit entry, including checkpoint selection and cursor I/O."""
    compilation_cache: Mapping[str, JSON] | None = None
    """The persistent compilation cache the fit's process read as the fit began, before it traced or
    compiled anything (`dew._cache.kept_compilations`), which its start records (`FitStarted`)."""
    restarted: tuple[str, ...] | None = None
    """What differed between a relaxed resume's saved data plan and the run's, which started its data
    again (`dew.data.plan.PlanChanged.differs`); None where the data read on or the run did not resume."""
    settled: bool = False
    """Whether this fit has held its heap to a collection before its steps (`settled_heap`), once a fit."""
    unworked: bool = False
    """Whether a per-share stream reads its data in the training process, no loading workers sized for it
    (row 5852), asked through the wrappers it reads under (`dew.data.dataset.Forwarding.in_process`), which
    its log says once where it starves the step (`dew.training._written.written`)."""
    current: int = 0
    steps: int | None = None
    """The steps the run states (`FitPlan.steps`), None where its tokens or its data end it: what a contest of
    its plans is held within (`dew.training.contest.window`)."""
    loss: jax.Array | None = None
    stated: jax.Array | None = None
    """Whether the latest step stated its loss and metrics (`Committed.stated`), None where every step does:
    a tick before its commit of a window that defers its forwards states none, which no score reads."""
    evaluation: Evaluation | None = None
    last_checkpoint: float = 0.0
    checkpoint_due: bool = False
    local_due: bool = False
    """Whether the local checkpoint cadence falls on the run's latest step (`FitPlan.local_every`)."""
    asked: Asked = Asked()
    """The work asked inside the run's open update, which waits for its commit, or at its last step for the
    step it ends on (`Asked`, `dew.state.update_open`)."""
    clock: TokenClock = dataclasses.field(default_factory=TokenClock)
    """The run's committed tokens as its budget, cadences and schedule read them (`FitPlan.committed`)."""
    stop_control: dict = dataclasses.field(default_factory=dict)
    passes_words: tuple[int, ...] = ()
    """The words of the key the fit's states draw their pass counts under, as its start places them
    (`Trainer._placed_passes`' rule): its step's, its rollout's and its checkpoints' (row 17806); none where
    the run draws no count."""
    last_local_saved: int | None = None
    updates: int = 0
    """The run's committed updates as it last read them off its state (`committed_updates`), the clock its
    explicit step lists fall on."""
    committed: int = 0
    """The step the latest of `updates` committed at, as the run last read it (`committed_updates`): where
    each update after it commits a window of microbatches on."""
    primed_from: _position.Read = None
    """Where the stream the run's start read its first batch from stood before that read, read there where a
    rollback can use it (`dew.distributed.batches.DevicePrefetchIterator`'s `started`)."""
    window_start: WindowStart | None = None
    """Where the run's open window began (`window_opening`), the one record a run that ends inside an update
    rolls back to (`last_commit`), dropped where the window commits (`window_stepped`)."""
    stopped: bool = False
    training: dict[str, jax.Array] = dataclasses.field(default_factory=dict)
    update_flops: float | None = None
    """One update's optimizer work beyond the model's (`OptimConfig.update_flops`), which its logs report."""
    source: Iterator[Batch] | None = None
    train: DevicePrefetchIterator | None = None
    partition: DataPartition | None = None
    """The share of the training data this process reads, where the stream opens again at a stage of
    a schedule (`Trainer._scheduled`)."""
    timed: Timing | None = None
    """The fit's timing of its step, keeping its read's automatic workers to it (`dew.training.reading`)."""
    waits: float = 0.0
    """The seconds the loop waited on its batches over the run, which no log's interval begins afresh."""
    tracing: bool = False
    traced: int = 0
    unprofiled: bool = False
    """Whether the profile window's capture did not start (`start_capture`): the run trains on, its window
    unopened, asking for none again."""
    window: Profiler | None = None
    """The profiler whose capture the open profile window writes (`open_window`), none once it closes."""
    window_paused: bool = False
    """Whether the open window's capture is stopped for work beside the steps (`outside_window`), to start
    again before the next step's read."""
    unexported: str | None = None
    """Why its window's capture was not exported whole (`dew.training.profiling.waited_export`), None
    where it was or nothing was captured: the window's outcome reports the failure, not a profile written."""
    window_waits: bool = False
    """Whether the open window's stops convert its reports as they stop (`ProfileWindow.wait`)."""
    other: float = 0.0
    first_step: float | None = None
    preempted: int | None = None
    paused: int | None = None
    notice: PreemptionNotice | None = None
    stop: SharedStop | None = None
    """Where its processes stop together on an interrupt one of them holds (`boundary`); None for a run of
    one process, whose interrupts land where it waits (`runtime.signal_wake`)."""
    ends: Ends = "apart"
    """Where the training stream ends (`stream_ends`)."""
    taken: Taken | None = None
    marked: Callable[[Batch], Batch] | None = None
    """How its reader marks each batch it reads with the rows it counts (`marked`), once it is open."""
    writer: LogWriter = dataclasses.field(default_factory=LogWriter)
    """Where the logs the loop takes are read and reported, off the loop
    (`dew.training._written.read_taken`)."""
    scored: frozenset[str] = frozenset()
    """The suites `evaluation` scored at its step, which a run whose stream ends there scores once."""
    evaluation_failures: list[EvaluationFailed] = dataclasses.field(default_factory=list)
    """The evaluations that failed and the run went on past, their steps unscored (`Evaluator.survived`),
    which its end reports (`FitEnded.evaluations_failed`)."""
    warm_failed: Callable[[], None] | None = None
    """A validation warm's failure the run trains past (`Evaluator.warmed`), said where the run next waits for
    its evaluations (`wait_for_evaluation`), on every process alike, as a midway evaluation's is."""
    saved: tuple[int, frozenset[str]] | None = None
    """The step this fit's latest checkpoint saved between steps and the scores it recorded, which a stream
    ending past it publishes the rest of at the run's last step (`Checkpoints.scored`, row 15994); None
    before its first, a resumed step among them."""
    save_id: tuple[int, str] | None = None
    """The step this fit's latest persistent save wrote and its id (`dew.checkpoints._published.generation`),
    under which the run writes the step again where its storage failed it."""
    ahead: tuple[Batch | None, _position.Place] | None = None
    """The next batch, or None for the stream's end, read before the step that takes it, where a
    save had to know whether the run ends there (`ends_here`), with the stream's position before it."""
    read_from: _position.Place = None
    """The stream's position before the batch the run read last (`waited_read`), which its prefetcher
    carries with it where a rollback can use it (`rolls_back`, `DevicePrefetchIterator.before`)."""
    rolls_back: bool = False
    """Whether a run that ends inside an update rolls back to where its window began (`window_start`): one
    with checkpoints whose update spans more than one step (`Trainer._rolls_back`)."""
    pooled: bool = False
    """Whether the run is on the examples clock in a pool, whose shares end apart: each reads on, a share
    that ran out with a batch of the pool's tree emptied (`emptied`), until every one has, the examples
    each step consumed counted over the pool (`pooled_read`)."""
    emptied: Emptied | None = None
    """A pooled run's batches of the pool's tree with nothing in them, which a share that ran out steps
    with (`pooled_read`)."""
    profiled: tuple[int, int, str, str | None] | None = None
    """The steps a stopped profile window traced, the step it stopped at, its directory and the program its
    last step ran (`program`), whose export the run's cleanup waits for before it reports the window
    (`Trainer._exported_profile`)."""
    primed: tuple[DataPartition, Iterator[Batch], Batch, Position | None, bytes | None] | None = None
    """The stream the start read its first batch from to declare its input (`Trainer._primed_first`): the
    share it reads, the stream, the batch, the stream's position after it and the saved position it was
    restored to (None for its beginning), which the run's prefetcher takes over where it reads from that
    same position (`source_opened`) and any other start closes."""
    resumed: Resumed | None = None
    """The checkpoint step a fresh fit resumes and its data position, read once for its start
    (`Trainer._fit`)."""
    stages: tuple[tuple[Stage, ...], tuple[Stage, ...]] = ((), ())
    """The stages that stream reads in and those of them a ramp's (`stages_of`), read as it opened, its
    first batch read or none: what the layout choice plans its first step over (`staged`)."""
    searched: Hashable | None = None
    """The search signature already checked while placing this fit's initial state."""
    start_compiling: tuple[Start, Compiling | None] | None = None
    """The in-flight initializer, transferred to placement or dropped if the run changes layout."""
    signatures: dict[Hashable, str] = dataclasses.field(default_factory=dict)
    """Each batch signature's digest the run compiled a step for (`signature_digest`), computed as it
    compiled."""
    challenged: int = 0
    """The compiles of deferred challengers its contests attempted (`contest.challenger_compiled`), each
    recorded as a compile whatever it found, none an entry of its steps (`compiled.made`)."""
    launched: dict[Hashable, LaunchedStep] = dataclasses.field(default_factory=dict)
    """What each step the run compiled launches, by its batch signature (`launched_step`), read beside its
    FLOP count and recorded as the run ends (`StepLaunched`)."""
    signature: str | None = None
    """The digest of the signature the run's latest step was compiled for (`signatures`)."""
    best: HeldBest = dataclasses.field(default_factory=HeldBest)
    """The log taken at the latest logging step and not yet read."""
    stepped: tuple[jax.Array, dict[str, jax.Array], jax.Array] | None = None
    """The latest step's loss, objective metrics and acceptance, which the log of the interval it
    ends takes."""
    reads: dict[Hashable, tuple[bool, ...]] = dataclasses.field(default_factory=dict)
    """Which leaves of its batch each compiled step reads (`step_reads`), by the step's key
    (`PhasePasses.key`: its batch's placed signature, the pass count and device steps of the phase it was read
    in), which the prefetcher alone places (`placing`)."""
    compiled: CodeBounded[Hashable, tuple] = dataclasses.field(default_factory=CodeBounded[Hashable, tuple])
    """Compiled steps by signature, pass count and data phase. Charge the largest device program of each
    rank so a pool evicts the same entry everywhere. The caller retains a step during dispatch."""
    splits: dict[Hashable, int | None] = dataclasses.field(default_factory=dict)
    """The split each step it compiled runs at (`hold_step`, its plan's), by its key; none a host step's,
    whose window no runner lays out, nor a contest's (`dew.training.contest.Contest.met`)."""
    keyed_last: Hashable | None = None
    """The key of the step the run handed its latest state (`keyed`)."""
    awaiting: Contest | None = None
    """The contest whose update a call of its own began and left open, which another step's call may end
    (`ended_by`)."""
    programs: set[Hashable] = dataclasses.field(default_factory=set)
    """What each step it compiled runs beside its batch (`PhasePasses.program`: its pass count and device
    steps), which a step of a phase no step ran begins afresh by (`PhasePasses.begins`), whatever steps
    `compiled` let go."""
    cooling: Mapping[str, object] | None = None
    """The cooldown branch the run is to run at its current step before it reads on, resolved
    (`dew.training.cooldown.Pending`): one its checkpoints kept unfinished, as the pool agreed it, or
    one due at its last step, which runs after the step's final save (`Trainer._wind_down`)."""
    branched: int | None = None
    """The step this fit last ran a cooldown branch from to its end (`dew.training._cooling.cooled`): a point
    its last update asks again, resolved at the step the run ends on (`Trainer._wind_down`), branches there
    once, a resume's pending branch there among them."""
    warmed: JSON = None
    """The last rung the programs past the run's first steps were warmed at (`Trainer._warmed`): its saves'
    and logs' on the loop, its scoring programs beside training or not."""
    scoring: tuple[JSON, frozenset[str]] | None = None
    """The last rung whose scoring programs a warm beside training (`Evaluator.warmed`) or an evaluation
    compiled, and the suites they score: an evaluation of others, or at another rung, compiles its own on the
    live path, which the loop lands a save of the step whole before (row 17535)."""
    validation_shapes: dict[str, list[Batch]] | None = None

    def scores_compiled(self, rung: JSON, suites: frozenset[str]) -> bool:
        """Whether every one of `suites`' scoring programs was compiled at `rung` (`scoring`)."""
        return self.scoring is not None and self.scoring[0] == rung and suites <= self.scoring[1]

    def scored_compiled(self, rung: JSON, suites: frozenset[str]) -> None:
        """Hold `suites`' scoring programs compiled at `rung`, beside those compiled there before
        (`scoring`)."""
        held = self.scoring[1] if self.scoring is not None and self.scoring[0] == rung else frozenset()
        self.scoring = (rung, held | suites)

    def window_handed(self, state: TrainState, interval: Interval, rollout: Rollout | None,
                      start: Callable[[], _position.Place]) -> None:
        """Note the window of an update a state handed to the fit stands inside (`window_start`,
        `dew.state.update_open`) as the fit admits it: begun at that update's step, in the fit that made the
        state, whose data this one never read, so its data where this fit's stream starts (`start`,
        `handed_start`), its clocks and a rewinding rollout as they stand. A fit at its cap already, which
        opens no stream, rolls back to it all the same, its stream's start read only where a save or a
        branch needs it (`dew._position.Unread`)."""
        if update_open(state, phase="handed window").attempts:
            assert state.window is not None and state.window.started is not None
            began = local_count(state.window.started.step)
            self.window_start = WindowStart(began, start(), interval.consumed, interval.microbatches,
                                            _rewinder(rollout))

    def window_opening(self, interval: Interval, rollout: Rollout | None, *, restarts: bool) -> None:
        """Note where the window the step about to train begins (`window_start`), as it consumes the batch it
        read: where none is open, or where the step `restarts` one (a stage's start drops a part-filled
        window, `Trainer._staged`). Its data where the stream stood before that batch (`read_from`), its
        clocks and a rewinding rollout as they stand before the step; an update a handed state stands inside
        was noted as the fit admitted it (`window_handed`)."""
        if self.window_start is not None and not restarts:
            return
        self.window_start = WindowStart(self.current, self.read_from, interval.consumed,
                                        interval.microbatches, _rewinder(rollout))

    def window_stepped(self, steps: int) -> None:
        """Drop `window_start` where the run's step committed its window: a window closes `steps` steps after
        it opens, a rejected attempt's among them (`Accumulation.spanned`)."""
        start = self.window_start
        if start is not None and self.current - start.step == steps:
            self.window_start = None

    def last_commit(self, state: TrainState, position: _position.Place, interval: Interval
                    ) -> tuple[TrainState, _position.Place, int]:
        """The state and data position a run that ends inside an update saves (`dew.state.update_open`): its
        window rolled back to its last update's (`dew.state.last_commit`), each DiLoCo group's, the run and
        its clocks counted back to the step that committed it, so a longer run reads the batches after it
        again as one never stopped does; and the steps let go. A window opens at a step's first part and
        spans its update's steps (`Accumulation.spanned`), a rejected attempt's among them, from where
        `window_start` notes it began, a rewinding rollout put back there (`dew.training.rollout.Rewinding`).
        An input the optimizer holds stays in its state, saved whole with the position the run stands at."""
        if not update_open(state, phase="run end window").attempts:
            return state, position, 0
        ended, stands, start = last_commit(state), self.current, self.window_start
        assert start is not None and start.step == int(ended.step), "a window opens at the last commit's step"
        position, interval.consumed = start.position, start.consumed
        interval.microbatches = start.microbatches
        if start.rewind is not None:
            start.rewind()
        self.current = start.step
        return ended, position, stands - start.step

    def wait_for_evaluation(self, interval: Interval | None = None) -> None:
        warm = self.startup.warm
        if warm.pending is not None:
            before = warm.waiting
            warm.finish()
            waited = warm.waiting - before
            self.other += waited
            if interval is not None:
                interval.compiling += waited
        if (failed := self.warm_failed) is not None:
            # A failed warm said past the devices' answer (`Evaluator.warmed`), outside the run's steps.
            self.warm_failed, began = None, time.perf_counter()
            failed()
            self.other += time.perf_counter() - began

    def open_window(self, profile: ProfileWindow | None, profiler: Profiler | None, seen: int,
                    compiled: bool) -> None:
        """Open the profile window's capture before an iteration's first read, so the step row records
        the read it waits on, once its warmup steps have run and the run's first step has `compiled`:
        the window holds steps, not the compile. A window whose capture stopped for work beside the steps
        (`outside_window`) starts its next capture here. A capture that does not start ends the window, the
        run training on (`start_capture`)."""
        if self.window is not None and self.window_paused:
            self.window_paused = False
            if not start_capture(self.window):
                self.tracing, self.window = False, None
        elif (profiler is not None and profile is not None and not self.tracing and self.traced == 0
                and not self.unprofiled and seen >= profile.warmup and compiled):
            if start_capture(profiler):
                self.tracing, self.window, self.window_waits = True, profiler, profile.wait
            else:
                self.unprofiled = True

    @contextlib.contextmanager
    def outside_window(self) -> Iterator[None]:
        """A block of the work between two steps (an evaluation, a save, a cooldown branch) run outside the
        open profile window's capture: it stops before the block and starts again before the next step's
        read (`open_window`), so the window holds training steps alone, over a capture of each run of them,
        and no capture ends empty. The log the run takes at its cadence and an observer's call stay in it:
        the loop's own cadenced reads of its steps, which a profile of the loop shows; work inside a step's
        iteration (a rollout, a new shape's compile) stays too, as the step it serves."""
        if self.window is not None and not self.window_paused:
            if stop_capture(self.window, self.loss, wait=self.window_waits):
                self.window_paused = True
            else:
                # A capture that did not stop ends the window, which reports nothing (row 16180).
                self.tracing, self.window, self.unprofiled = False, None, True
        yield

    def close_window(self, profiler: Profiler) -> None:
        """Stop the window's owned capture (`stop_capture`), its reports exported beside the steps after
        it until the run's cleanup waits for them and its outcome reports the window
        (`dew.training._written.reported_outcome`); a capture stopped for work beside the steps has stopped
        already."""
        stopped = self.window_paused or stop_capture(profiler, self.loss, wait=self.window_waits)
        self.window, self.window_paused = None, False
        if stopped:
            self.profiled = (self.traced, self.current, str(profiler.directory), self.signature)

    def started_updates(self, state: TrainState, *, listed: bool, split: int) -> None:
        """At the run's start where an explicit step list is `listed`, the committed updates it falls past
        and the step the latest of them committed at (`committed`: the steps a handed state's open window has
        spanned, `split` attempts a step, counted back from the start), read once: a run extended past a
        shortened update commits its next a window past that update, not on the update clock's multiples
        (row 19676)."""
        if listed:
            self.updates = int(state.updates)
            self.committed = self.current - update_open(state, phase="started updates").attempts // split

    def committed_updates(self, listed: Sequence[int], state: TrainState, window: int, *,
                          last: bool) -> tuple[int, int]:
        """The run's committed updates after its latest step and before it (`TrainState.updates`), the clock
        an explicit step list falls on (`AtSteps`): read off the state only where a `listed` update lies
        past the last read and the run's steps reach where it commits, a window of `window` batches for each
        update past the step the last read one committed at (`committed`: a run extended past a shortened
        update counts from it, row 19676; a window a rejection left nothing to commit commits no update at
        its end, read at each step until one has), or the step is the run's `last`, where a window its
        batches end inside commits shortened (row 19434), so the loop waits on no other step."""
        before = self.updates
        if any(before < step and (last or self.committed + (step - before) * window <= self.current)
               for step in listed):
            self.updates = int(state.updates)
            if self.updates > before:
                self.committed = self.current
        return self.updates, before

    def committed_examples(self, interval: Interval, points: Sequence[int], opened: Callable[[], Open]
                           ) -> tuple[int, int]:
        """Where the run stands at an update's end (`opened`, its step's read of `dew.state.update_open`,
        asked only while one of the cooldown `points` of examples lies past the last commit), the consumed
        examples now and at that commit, which a point is crossed between
        (`dew.training.cooldown.Branch.due`), so its branch starts where an update has committed; none
        crossed otherwise."""
        if not any(interval.consumed_committed < point <= interval.consumed for point in points):
            return 0, 0
        if opened():
            return 0, 0
        crossed = interval.consumed, interval.consumed_committed
        interval.consumed_committed = interval.consumed
        return crossed

    def ends_here(self, interval: Interval) -> bool:
        """Whether a stream that may run out has, so this step is the run's last: its next batch is
        read now, agreed as every such read is, and kept for the step that takes it (`ahead`), the
        position the step saves taken before it. A run whose stream is closed (`Trainer._wind_down`)
        ends on this step without another read, and a stream that never ends never ends here otherwise."""
        if self.ahead is None and self.train is None:
            return True
        if self.ends == "never":
            return False
        if self.ahead is None:
            self.ahead = (waited_read(self, interval, agree=self.agrees(first=False)), self.read_from)
        return self.ahead[0] is None

    @property
    def ran_out(self) -> bool:
        """Whether the stream ran out after the batch the run steps now (`ends_here`'s read found its
        end), not closed before it ran out."""
        return self.ahead is not None and self.ahead[0] is None

    def closing(self, interval: Interval, batch: Batch, examples: int | None
                ) -> tuple[Batch, _position.Place]:
        """`batch` marked where it is the last of a run on the examples clock (`examples`, its bound;
        `CLOSES_WINDOW`), so the update it ends commits with the microbatches its window holds, known by
        reading ahead (`ends_here`), every batch of the run marked so the step keeps one program; and
        the stream's position after it, taken before that read, which the step saves. Where its stream
        ran out, at its bound (`clocked`), the last also consumes the examples the bound read that no
        batch counted (`drained`). A run on another clock's batch is as read."""
        if examples is None:
            return batch, None
        position = None if self.train is None else self.train.place
        # Its last where its stream runs out, or where the run's count reaches its bound with it (a stream
        # started again holds the bound's examples whole: `admitted`), its rows all trained.
        last = self.ends_here(interval) or interval.consumed + counted(batch).examples >= examples
        if self.ran_out:
            batch = drained(batch, interval.consumed, examples)
        return closes_window(batch, examples, last=last), position

    def restarting(self, differs: tuple[str, ...]) -> None:
        """Note a resume whose data starts again, its saved plan differing in `differs` (`DataRestarted`)."""
        if not differs or differs == self.restarted:
            return
        self.restarted = differs
        _log.warning("the saved data position's plan differs from this run's in %s, so its data starts "
                     "again from the beginning of its order while its state resumes (data_resume='relaxed'; "
                     "'exact' refuses it)", ", ".join(differs))

    def admit(self, stream: Iterator[Batch] | Checkpointable) -> bytes | None:
        """Bring `stream`, just opened, to the position the run's data reads on from (`resumed`, `admitted`),
        noting a restart, and return it."""
        if self.resumed is None:
            return None
        self.resumed = admitted(stream, self.resumed)
        self.restarting(self.resumed.differs)
        return self.resumed.position

    @property
    def checkpointed(self) -> bool:
        """Whether it resumed a checkpoint's step (`resumed`; a fresh run's states none)."""
        return self.resumed is not None and self.resumed.step is not None

    @property
    def compiles(self) -> int:
        """The compiles the fit made, each a `StepCompiled` record: each step its store held anew
        (`compiled.made`) and each challenger's its contests attempted (`challenged`)."""
        return self.compiled.made + self.challenged

    def hold_step(self, signature: Hashable, step: tuple, executable: jax.stages.Compiled | None,
                  planned: Planned | None, program: Hashable) -> None:
        """Hold `step`, compiled for `signature` running `program` (`PhasePasses.program`), charged the device
        code of every retained executable in `planned.inventory()` (step, prepare, sampled, commit; 19023), at
        its plan's split (`splits`) and what it launches (`launched`); a contest's
        (`dew.training.contest.Contest`) charged both its plans' code, its entry and its launches its own,
        which settling holds the one taken at."""
        if isinstance(step[0], Contest):
            step[0].held(self, signature)
            charge = sum(each.code for each in step[0].contestants)
        else:
            executables = ((executable,) if planned is None
                           else tuple(exe for _, exe in planned.inventory()))
            charge = max(from_every_process(code_bytes(*executables)))
            self.splits[signature] = None if planned is None else planned.split
            if executable is not None:
                self.launched[signature] = launched_step(planned, executable)
        self.compiled.hold(signature, step, charge)
        self.programs.add(program)

    def keyed(self, signature: Hashable, state: TrainState, accumulation: int,
              plan: Callable[[], Plan | None]) -> tuple[Hashable, bool]:
        """The key of the step that runs `state` for `signature`, and whether `state` stands inside an update
        another step opened (`dew.state.update_open`), where a step compiled for it contests nothing
        (`dew.training.contest.contested`): its own (`hold_step`), unless that update's window is laid out at
        another split than its own, where a step compiled at that update's split runs it (`(signature,
        split)`, row 21280): every call of an update runs at the split its first laid its window out at, an
        attempt it rejected among them, whose window holds nothing (`_windows.laid_out` would lay it out
        again). Its own split is its held step's (`splits`; a contest's asked first, `Contest.met`, which
        joins the update at its plan of that window where it holds one), else, none held (a resumed or let
        go step's), its layout's plan's (`plan`: a checkpoint's or this process's search's), else none: a
        layout's first step is planned at the update's split. Read only where another step ran last or none
        is held: the window's size, which a step's runner reads there too, and the pool's read of whether an
        update is open only where that size is not its own. A DiLoCo group's state binds its split at its
        first step (`_windows.resumed_stepping`): none is read."""
        held = None if state.inner is not None else self.compiled.get(signature)
        step = None if held is None else held[0]
        key, opened = signature, False
        if state.inner is not None or (held is not None and self.keyed_last == signature):
            pass  # The state the step it runs returned, or a DiLoCo group's.
        elif isinstance(step, Contest) and step.taken is None and not branched():
            size = int(state.window_size)
            update = update_open(state, "a contest's next update")
            opened = bool(update)
            key = signature if step.met(size, update) else (signature, size // accumulation)
        else:
            split = (None if (stated := plan()) is None else stated.split) if held is None else (
                step.plan.planned.split if isinstance(step, Contest) else self.splits.get(signature))
            if held is None or split is not None:
                size = int(state.window_size)
                bound = split is not None and size != split * accumulation
                # A step held at the window's split runs it whatever the update: the pool's read only past it.
                if ((held is None or bound) and (opened := bool(update_open(state, "a step's open update")))
                        and bound):
                    key = (signature, size // accumulation)
        self.keyed_last = key
        return key, opened

    def noticed_start[Started](self, start: Callable[[], Started]) -> Started | None:
        """The fit's `start` under the run's preemption notice, made here (`starting`): None where the notice
        stopped it between the programs it compiles or reached it as it compiled its last, nothing trained,
        the run preempted at its step, the checkpoint it started from its latest complete state, which it
        ends on (`over`); a run that trained on past it would commit a whole window first."""
        self.notice = PreemptionNotice()
        try:
            with starting(self.notice):
                started = start()
                stopping_point()
                return started
        except StartupPreempted:
            self.preempted = self.current
            return None

    def states(self) -> bool:
        """Whether the latest step stated its loss and metrics (`stated`), read off the devices where it
        says."""
        return self.stated is None or bool(jax.device_get(self.stated))

    def trained(self) -> dict[str, jax.Array]:
        """The latest step's training values a score reads (`training`): none where it stated none."""
        return self.training if self.states() else {}

    def ended_by(self, committed: Committed | None, accumulation: int) -> None:
        """Past the run's call of another step than the contest whose update stands open (`awaiting`), the
        commit outcome of the call that ends that update, the `accumulation`th from its first, a rejected
        attempt's among them (`window_stepped`), held unread for the contest to move on by as it next meets
        the run's state (`Contest.met`): a window it dropped uncommitted counts for neither plan, one it
        committed moves the contest on untimed (row 21509's review: a window another step's rejected closing
        attempt dropped moved the contest on as a shared update)."""
        contest = self.awaiting
        if contest is None or (owner := contest.owner()) is None or self.keyed_last == owner[1]:
            return
        if self.current - contest.opened_at == accumulation - 1:
            self.awaiting, contest.closed_by = None, kept_of(committed)

    def placing(self, phases: PhasePasses) -> Reads:
        """What placement reads a batch's mask by (`shard_batch`'s `reads`): the mask of the step of the batch
        itself (`reads`), its key read off the phase its host fields say it was read in (`PhasePasses.key_of`)
        before placement sets them apart, never the loop's, since the prefetch worker places a batch of the
        next phase before the loop steps it; none for a step not compiled yet, whose batch is placed whole."""
        return lambda host, signature: self.reads.get(phases.key_of(host, signature))

    def held(self) -> contextlib.AbstractContextManager[None]:
        """The training stream's placements held for a block of device work beside the steps
        (`DevicePrefetchIterator.held`), none to hold once the stream is closed."""
        return contextlib.nullcontext() if self.train is None else self.train.held()

    def placed_ahead(self) -> None:
        """The training stream's batches placed ahead of its reads from here on
        (`DevicePrefetchIterator.ahead`), once its step is compiled; none to place once it is closed."""
        if self.train is not None:
            self.train.ahead()

    def further(self, interval: Interval) -> Callable[[], Batch | None]:
        """A read of the training stream's next batch for a rollout that draws past its step's
        (`Rollout.draws_further`): from inside the step's hold on placements (`read_held`), agreed as a
        step's read after its first is (`agrees`), or pooled as a pool's step's read is (`pooled_read`), its
        wait counted in `interval`; None where the stream ran out on every process. Its position is the
        stream's after it, which the step saves as any read's."""
        def read() -> Batch | None:
            assert self.train is not None
            asked = time.perf_counter()
            held = iter(self.train.read_held, None)
            if self.pooled:
                batch = pooled_read(self, held, phase="rollout read")
            else:
                batch = agreed_next("rollout read", held) if self.agrees(first=False) else next(held, None)
            waited = time.perf_counter() - asked
            interval.waited += waited
            self.waits += waited
            return batch

        return read

    def opened(self, source: Iterator[Batch], examples: int | None, *, counting: bool = False) -> None:
        """Take where the training stream `source` says it ends (`stream_ends`) and whether the run reads it
        as a pool that counts the examples it consumes (`pooled`): on the examples clock (bounded to
        `examples`) or `counting` its passes."""
        self.ends = stream_ends(source)
        self.pooled = pooled(examples, counting=counting)

    @contextlib.contextmanager
    def stopping_together(self) -> Iterator[None]:
        """Have the run's processes, where it has more than one, stop together through the block on an
        interrupt one of them holds (`stop`): the run from its start to its end, and what the cleanup of one
        that failed agrees."""
        if len(participants()) == 1:
            yield
            return
        with contextlib.closing(SharedStop()) as self.stop:
            yield

    def boundary(self) -> bool:
        """The point between two steps, a cooldown branch's among them, that every process of the run passes
        alike: whether a preemption notice stops the run here (`PreemptionNotice.reached`).

        An interrupt one process of a pool holds lands here on all of them, at the step they stop at together
        (`SharedStop.reached`): the program's own handler runs where it arrived, and what that raises ends
        the run on every process. One whose handler raises nothing ends none, and the run goes on. A
        preemption reached with it, or before it, is the run's outcome, the same on every process: its
        checkpoint is written, which an interrupt's is not."""
        assert self.notice is not None
        preempted = self.notice.reached()
        if self.stop is not None and self.stop.reached(asked=interrupts_kept()) and not preempted:
            landed_together("training run", lambda: None)
            self.stop.again()
        return preempted

    def over[Returned](self, returned: Callable[[], Returned]) -> Returned:
        """The fit's end, once its run is closed: raises `Preempted` where a preemption stopped it, else gives
        what `returned` makes, the last work a pool's processes share, the caller's own of the state it
        returns among it.

        They end it together (`landed_together`): a failure of one's, as its caller's callback's, ends the
        fit on every one, and so does an interrupt any of them took since the run's last point between steps,
        as in the run (`boundary`). Where a preemption stopped the run they come to its end together too, a
        peer's failure on the way being each one's, and one that this process took is spent on the
        preemption."""
        if self.preempted is None:
            return returned() if self.stop is None else landed_together("training run", returned)
        landed = None
        if self.stop is not None:
            agreed("training run", lambda: None)
            try:
                interrupts_landed()
            except BaseException as raised:
                landed = raised
        raise Preempted(self.preempted) from landed

    def agrees(self, *, first: bool) -> bool:
        """Whether a read of the training stream is agreed over the pool (`agreed_next`): its `first`,
        and every read of a stream that may run out on some processes and not others (`ends`). Later
        reads of one that never ends, or ends on every share at the same read, are not: a read that
        fails on one process stops its peers by the failure it publishes
        (`dew._coordination.end_pool_on_failure`), as any error outside an agreement does."""
        return first or self.ends == "apart"

    def read(self) -> Batch | None:
        """The training stream's next batch, or None where it ran out, read through this run each
        time: a caller's alias would keep the closed stream reachable from a failed run's
        traceback."""
        assert self.train is not None
        return next(self.train, None)


def clocked(examples: int | None, steps: int | None, *, custom_progress: bool = False,
            bound_ends: bool = True) -> int | None:
    """The examples bound of a run that no plan counts steps ahead of, which keeps its progress in the
    examples its batches consume (`TrainState.consumed`), its schedule and cadences reading it; None for
    a run counted otherwise. The transaction hands the run's optimizer that progress, which a custom
    step's update is not handed: one whose schedule reads it (`custom_progress`, a schedule over the
    whole run) is refused. A rollout's batch consumes what the batches it read did
    (`dew.training.rollout.carried`), the run reading ahead for its stream's end after the
    rollout's last draw. Its progress reaches its end where its read ends at its bound
    (`Loader.bound_ends`), so a take or slice after the bound, which would end it first, is refused."""
    if examples is None or steps is not None:
        return None
    if custom_progress:
        raise ValueError("a run bounded in examples that no plan counts ahead hands its optimizer the run's "
                         "progress, which a custom step='s update is not handed, and this optimizer's "
                         "schedule decays over the whole run: give the schedule its own decay_steps, or "
                         "give steps=")
    if not bound_ends:
        raise ValueError("a run bounded in examples that no plan counts ahead ends where its bound does, "
                         "which its schedule's end reads; a take or slice after the bound would end it "
                         "first: name the run's length once, by examples= or by the take")
    return examples


def drained(batch: Batch, consumed: int, bound: int) -> Batch:
    """A clocked run's last `batch`, its stream run out, holding the examples its bound read that no row
    it dispatched carried: an example rejected, or of no rows, after the last row kept. The stream's end
    consumes them, so the run ends at its bound (`TrainState.consumed`). `consumed` is what the batches
    before it consumed (`Interval.consumed`), and the batch's count (`ConsumedCount`) what it consumes,
    in a pool the whole pool's (`pooled_read`): every process counts them, and the batch's first row
    carries them (`credited`), so the step's sum over the pool's rows takes them once."""
    held = counted(batch)
    remainder = bound - consumed - held.examples
    assert remainder >= 0, f"the run's batches consumed {consumed + held.examples} of its {bound} examples"
    if not remainder:
        return batch
    return {**batch, EXAMPLES_CONSUMED: credited(batch[EXAMPLES_CONSUMED], remainder),
            CONSUMED_COUNT: ConsumedCount(held.examples + remainder)}


def credited(column: jax.Array | np.ndarray, examples: int) -> jax.Array | np.ndarray:
    """A batch's `column` of consumed examples with `examples` more at its first row: a placed column shard
    by shard where it is, the shard that holds the first row taking them and the others as they were, so
    every process of a pool does the same and no transfer waits on another process; a column on the host
    is one process's whole batch."""
    if not isinstance(column, jax.Array):
        held = column.copy()
        held[0] = Count.words(Count.host(held[0]) + examples)
        return held

    def credit(shard: jax.Shard) -> jax.Array:
        counts = shard.data
        assert isinstance(counts, jax.Array), "an addressable shard holds its rows' counts"
        if shard.index and (shard.index[0].start or 0):
            return counts
        owed = jax.device_put(Count.words(examples), shard.device)
        return counts.at[0].set(Count.add(counts[0], owed))

    return jax.make_array_from_single_device_arrays(column.shape, column.sharding,
                                                    [credit(shard) for shard in column.addressable_shards])


def restored(state: TrainState, resume: int, examples: int | None) -> TrainState:
    """`state`, restored from step `resume`'s checkpoint, as the run reads on from it. A run on the
    examples clock (`examples`) refuses a checkpoint of a run on another clock, which kept no examples
    consumed (`TrainState.consumed`) for its schedule to read on from. A checkpoint that kept no tokens
    waiting for an update its optimizer holds back (`TrainState.deferred`), as an earlier Dew wrote it
    before they waited, is refused."""
    if examples is not None and state.consumed is None:
        raise ValueError(
            f"step {resume}'s checkpoint is of a run counted in steps or tokens, which kept no examples "
            "consumed, and this run reads its schedule off them: resume it on the clock it was written "
            "on, or start a fresh run from its weights")
    if state.deferred is None and waiting(state.opt_state) is not None:
        raise ValueError(
            f"step {resume}'s checkpoint keeps no tokens waiting for the update its optimizer holds back, as "
            "an earlier Dew wrote it: resume it with the Dew that wrote it, or start a fresh run from its "
            "weights")
    return state


def afresh(initial: TrainState, made: optax.OptState, examples: int | None) -> TrainState:
    """A state supplied to a fit, which reads its data afresh: its clock of examples at none consumed
    where the run is on that clock (`examples`), none on another, the start of an update it stands inside
    on that clock too (`dew.state.WindowStart`), and its schedules in the form the run's
    own optimizer makes (`made`, its init's shapes; `dew.optim_schedules.reclocked`), a DiLoCo run's in each
    group's inner state, its outer optimizer's as it is."""
    def reset(own):
        return dataclasses.replace(own, opt_state=reclocked(own.opt_state, made),
                                   deferred=waiting(made) if own.deferred is None else own.deferred,
                                   accumulation=_rebased(own.accumulation, examples))

    initial = dataclasses.replace(initial, consumed=Count.examples(examples))
    if initial.inner is None:
        return reset(initial)
    # Change the clocks in place along the replica axis. Taking groups apart to reset
    # them would gather even untouched tables and optimizer moments from host memory.
    return dataclasses.replace(initial, inner=jax.vmap(reset)(initial.inner))


def _rebased(window: Accumulation | None, examples: int | None) -> Accumulation | None:
    """`window`'s start (`dew.state.WindowStart`) on the clock of a fit that reads its data afresh
    (`afresh`): the update it stands inside began on the clock of the fit that made it, and on this one's
    at none read where it counts examples, none kept where it does not."""
    if window is None or window.started is None:
        return window
    began = jnp.shape(window.started.step)
    return dataclasses.replace(window, started=dataclasses.replace(
        window.started, consumed=Count.examples(examples, began)))


def validation_read(name: str, suite: EvalSuite, *, read: bool, previewed: bool) -> None:
    """Refuse a validation cadence whose batches nothing would read: no metric, no loss `read` (the
    objective's validation loss, a checkpointer's or a held best's) and no preview a tracker takes
    (`previewed`). Only an objective with no validation loss (Flow-GRPO's) and none of the rest would
    open nothing and report nothing, and that contradiction is refused before the run does any work."""
    if not suite.metrics and not read and not previewed:
        raise ValueError(
            f"{name} is scored every {suite.every} steps and nothing consumes it: "
            "pass metrics to score it, preview=True with a tracker to sample from it, "
            "or leave eval_every unset")


def consumption_counted(batch: Batch, *, clocked: bool, counting: bool = False,
                        marks_rows: bool = True) -> Batch:
    """A clocked run's `batch` with the examples it consumes counted on the host (`ConsumedCount`) as it is
    prepared; one a step after the bound rebuilt without its count is refused, as the run would stay at
    its start, and each marks its real rows (`VALID_ROWS`) where it `marks_rows`, as a step's batch does;
    a rollout's read keeps its rows as read. A run `counting` its passes (`dew.data.compile`'s
    `count_passes`) counts them on the host alone, its batch's column dropped, so its step reads the batch a
    run counting none would. A run on another clock, one bounded in examples whose plan counts its steps
    ahead, keeps no count: none rides to its step."""
    if not clocked and not counting:
        return batch if EXAMPLES_CONSUMED not in batch else {
            name: value for name, value in batch.items() if name != EXAMPLES_CONSUMED}
    if EXAMPLES_CONSUMED not in batch:
        raise ValueError("a step after the examples bound dropped the batch's count of the examples it "
                         f"consumes ({EXAMPLES_CONSUMED!r}), which this run's progress reads: a native Grain "
                         "step that rebuilds its records keeps no count")
    rows = np.asarray(batch[EXAMPLES_CONSUMED], np.uint64)
    count = ConsumedCount(int(rows.sum()))
    if not clocked:
        return {**{name: value for name, value in batch.items() if name != EXAMPLES_CONSUMED},
                CONSUMED_COUNT: count}
    counted_batch = {**batch, EXAMPLES_CONSUMED: Count.words(rows), CONSUMED_COUNT: count}
    if VALID_ROWS not in batch and marks_rows:
        # A clocked read ends at its bound, in a short batch filled and marked: each of its batches marks
        # its real rows, so every one is the same tree, the run's one program.
        counted_batch[VALID_ROWS] = np.ones(len(rows), bool)
    return counted_batch


def waited_read(run: FitRun, interval: Interval, *, agree: bool, peek: bool = False,
                phase: str = "training read") -> Batch | None:
    """The training stream's next batch, its wait counted in `interval`, or None where it has run out
    on every process, which ends the run as its length would. Where `agree` (`FitRun.agrees`), the
    read is agreed (`agreed_next`): one that fails, or runs out on some processes only, stops every
    process. A stream with no batch at all ends its run where it starts, as its length would, its final
    checkpoint written (row 9068: refused at step 0), where its start declares all it builds; one whose
    start reads its input off a batch is refused there (`first_batch`). A batch read ahead (`FitRun.ahead`)
    is this read's. Where `peek`, an agreed read of the stream's first batch as its source gives it, on
    the host, placed at the run's first read (`DevicePrefetchIterator.peek`)."""
    if run.ahead is not None:
        (batch, run.read_from), run.ahead = run.ahead, None
        return batch
    assert run.train is not None
    # The prefetcher's peek, as a stream of one batch that ends where the source holds none.
    stream = iter(run.train.peek, None) if peek else run.train
    with region("input.wait"):
        asked = time.perf_counter()
        if run.pooled:
            batch = pooled_read(run, _Landing(stream), phase=phase, peek=peek)
        elif agree or peek:
            batch = agreed_next(phase, _Landing(stream))
        else:
            # A read no pool agrees, a process's own: interrupts let in as it reads, where a pool's firm hold
            # lets none in (`runtime.signal_wake`).
            batch = interrupts_let(run.read)
        waited = time.perf_counter() - asked
        interval.waited += waited
        run.waits += waited
    if not peek:
        run.read_from = run.train.before
    return batch


class _Landing:
    """`stream`, each read of it first landing an interrupt the fit held (`interrupts_landed`): inside the
    read a pool agrees (`agreed_next`, `agreed_reads`), where its process's interrupt is every process's
    failure of that read (the review of row 20864's head: landed before the read, one process left the
    loop while its peers waited in the read's agreement)."""

    def __init__(self, stream: Iterator[Batch]):
        self.stream = stream

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        interrupts_landed()
        return next(self.stream)


def pooled(examples: int | None, *, counting: bool = False) -> bool:
    """Whether a run that counts the examples it consumes, on the examples clock (bounded to `examples`,
    its shares ending apart) or `counting` its passes (`dew.data.compile`'s `count_passes`), is a pool's,
    whose every process's count is the pool's (`FitRun.pooled`, `pooled_read`)."""
    return (examples is not None or counting) and jax.process_count() > 1


def pooled_read(run: FitRun, stream: Iterator[Batch], *, phase: str = "training read",
                peek: bool = False) -> Batch | None:
    """A pooled run's next batch (`FitRun.pooled`): this share's, or one of the pool's tree emptied where
    its stream has run out and another share's reads on (`emptied`), from the run's first read on; None
    once every share's has run out. Each read counts the examples the whole pool's batches consume, each
    share's once, by its first reader (`DataPartition.reader`), whose readers hold the same rows, so every
    process's clock is the pool's; one round of the coordination service a read (`agreed_reads`), taken
    here, on the loop's thread, which orders every round (evaluation's, checkpoints'), never on the prefetch
    worker, which reads and counts its own share alone (`consumption_counted`), so a rank whose prefetch
    runs ahead and one whose runs behind take their rounds in one order; the round runs while the step
    before runs on the devices, its batch already read. A `peek` reads the stream's first batch on the
    host, which counts nothing: the read that takes it does.
    An emptied batch holds as many rows as the others' batches of the step, a ramp's stage's included."""
    partition, empty = run.partition, run.emptied
    assert partition is not None and empty is not None

    def said(batch: Batch) -> JSON:
        # Its share's rows: a placed batch's are the step's, every share holding as many of them.
        rows = rows_of(batch) if peek else rows_of(batch) // partition.count
        return [counted(batch).examples if partition.reader == 0 else 0, rows]

    read, words = agreed_reads(phase, stream, said)
    live = [integers(word, "a pool's read") for word in words if word is not None]
    if not live:
        return None
    if read is None:
        # Every share's batch of the step holds as many rows (`DataPartition.rows`), a ramp's stage's.
        read = empty(live[0][1], placed=not peek)
    return read if peek else {**read, CONSUMED_COUNT: ConsumedCount(sum(examples for examples, _ in live))}


def counted(batch: Batch) -> ConsumedCount:
    """The examples a clocked run's `batch` consumes (`consumption_counted`)."""
    held = batch[CONSUMED_COUNT]
    assert isinstance(held, ConsumedCount), "a clocked run's batch is counted (`consumption_counted`)"
    return held


@dataclasses.dataclass
class Emptied:
    """A pooled run's batches of the pool's tree with nothing in them (`emptied`), which a share that ran out
    steps with (`pooled_read`): each of a share's first batch (`read`, read afresh once) at as many rows as
    the step's other batches hold (`resized`), prepared (`prepare`) and placed (`place`) as the run's
    prefetcher prepares and places its own, made once for each count of rows and placement. It is asked
    for only once this share's stream has run out, its prefetcher preparing nothing more."""

    read: Callable[[], Batch]
    prepare: Callable[[Batch], Batch]
    place: Callable[[Batch], Batch]
    first: Batch | None = None
    made: dict[tuple[int, bool], Batch] = dataclasses.field(default_factory=dict)

    def __call__(self, rows: int, *, placed: bool) -> Batch:
        if (rows, placed) not in self.made:
            if self.first is None:
                self.first = self.read()
            batch = emptied(self.prepare(resized(self.first, rows)))
            self.made[rows, placed] = self.place(batch) if placed else batch
        return self.made[rows, placed]


def pooled_first(loader: Loader, partition: DataPartition) -> Batch:
    """The first batch of the first of `partition`'s pool's shares whose training stream holds one, read
    afresh and kept past its stream (`Emptied.read`): one share's stream has a batch where another's has
    run out."""
    batch = _pooled_first(loader, partition, kept=True)
    assert batch is not None, "a share that ran out steps on only while another share's stream reads"
    return batch


def resized(batch: Batch, rows: int) -> Batch:
    """`batch` holding `rows` rows, its own repeated or cut to that many: each field with a row a leaf of
    its first dimension, the rest as they are."""
    held = rows_of(batch)

    def cut(leaf):
        if row_field(leaf, held):
            return np.take(np.asarray(leaf), np.arange(rows) % held, axis=0)
        return leaf

    return jax.tree.map(cut, batch)


EMPTIED = (VALID_ROWS, EXAMPLES_CONSUMED, TOKENS, TRAINING_FLOPS)
"""The fields a batch a share steps with once its stream has run out holds zero (`emptied`): no row real,
none consuming an example, none counting a token, none counting work (train/flops and train/mfu count the
rows that train, row 4403)."""


def emptied(batch: Batch) -> Batch:
    """A share's prepared `batch` of the pool's tree on the host, with no row real, none consuming an
    example, none counting a token and none its work (`EMPTIED`): what the share steps with once its
    stream has run out and another share's reads on, so it trains nothing and its pool's programs and
    collectives stay one. Its rows' other fields stand as they were, masked."""
    return {**batch, **{name: jax.tree.map(np.zeros_like, batch[name]) for name in EMPTIED if name in batch},
            CONSUMED_COUNT: ConsumedCount(0)}


def read_batch[LossT, EffectsT](run: FitRun, interval: Interval, state: TrainState, rollout: Rollout | None,
                                mesh: Mesh, marked, examples: int | None, *, agree: bool,
                                phase: str = "training read", branch: bool = False, restarts: bool = False,
                                objective: Callable[[Batch], Objective[LossT, EffectsT]] | None = None,
                                device_steps: Callable[[Batch], Sequence] | None = None
                                ) -> tuple[Batch, Batch, _position.Place] | None:
    """The one way a training loop's next batch becomes its step's input, the run's and a cooldown
    branch's alike (row 4125): read (`waited_read`), drawn past the rollout (`rolled_out`) and its device
    fields apart (`split_fields`), a run on the examples clock closing its update window where its batch
    does (the run's step at its bound, `FitRun.closing`; a `branch`'s every step, `closes_window`). Returns
    the batch, its device fields and the position a rollout read ahead to; None where the stream ran out.
    A rollout draws for `objective(batch)`, the objective the read batch's step trains (`Rollout`). An
    interrupt the fit held lands in the read (`waited_read`), inside its agreement where a pool agrees it; a
    batch read ahead (`FitRun.ahead`) leaves it held to the next read."""
    batch = waited_read(run, interval, agree=agree, phase=phase)
    if batch is None:
        return None
    if run.rolls_back and not branch:
        run.window_opening(interval, rollout, restarts=restarts)
    trains = None if rollout is None or objective is None else objective(batch)
    has_device = bool(device_steps(batch)) if device_steps is not None else False
    batch, ahead = rolled_out(rollout, state, batch, mesh, marked, interval, run, objective=trains,
                              examples=None if branch else examples, closes=not branch,
                              device_steps=has_device)
    device, _ = split_fields(batch)
    return batch, closes_window(device, examples) if branch else device, ahead


def counted_step(interval: Interval, run: FitRun, row_tokens: Callable[[Batch], int | None], batch: Batch,
                 device: Batch, flops, loss, finite, committed, aux) -> None:
    """A step's batch and results counted in `interval`, its tokens (`row_tokens`) on `run`'s clock: the
    run's step and a cooldown branch's alike (row 4125)."""
    interval.count(batch, flops, loss, finite, committed, aux, run.clock.stepped(row_tokens(device),
                                                                                   rows_of(device)),
                   step=run.current)


def stages_of(source: Iterator[Batch]) -> tuple[tuple[Stage, ...], tuple[Stage, ...]]:
    """The stages the training stream `source` reads in, a ramp's and phases' of other batches
    (`PhasedStream.stages`), and those of them a ramp's (none where it ramps none)."""
    stages = source.stages if isinstance(source, RampedStream | PhasedStream | StepPhases) else ()
    return stages, stages if isinstance(source, RampedStream) else ()


def staged(shape: RunShape, stages: tuple[tuple[Stage, ...], tuple[Stage, ...]]) -> RunShape:
    """`shape` as a training stream's `stages` (`stages_of`) stage the run: the steps a stage after the
    first begins at, each where an update does (`Ramp.stages`; a schedule's as each begins,
    `Trainer._scheduled`), where the step lays its window out; each stage's batch of a ramp read whole, no
    plan splitting a ramp's (`Trainer._laid_out` keeps it whole). Read wherever a plan of the run's first
    step is made over the shape, before the run opens its stream (`streaming.laid_start`, the stages of the
    stream its start read first, `FitRun.stages`, on a process whose share reads no batch too) and as it
    opens it (`Trainer._opened`), so the first compile takes the plan the layout's choice made
    (`FitRun.searched`), where a ramped or phased run planned and compiled its first step
    twice."""
    every, ramp = stages
    return dataclasses.replace(shape, ramp=ramp, split=1 if ramp else shape.split, stage_starts=frozenset(
        accumulate((after.records - stage.records) // stage.batch for stage, after in pairwise(every))))


def handed(batch: Batch, examples: int | None) -> Batch:
    """A run's first batch as its loop hands the step it (`read_batch`), counted and its rows marked
    (`dew.training.distributed.marked`), its arrays or their placed shapes: its device fields alone
    (`split_fields`), on the examples clock marked as closing no window (`closes_window`). The one form
    every plan of a run's first step is made over: the layout choice's (`streaming.laid_start`), the start's
    (`Trainer._compiled_fresh`) and a step compiled ahead (`dew.training.ahead.step_batch`), so the run's
    first compile takes the plan the choice made (`FitRun.searched`)."""
    return closes_window(split_fields(batch)[0], examples)


def closes_window(batch: Batch, examples: int | None, *, last: bool = False) -> Batch:
    """`batch` as a run on the examples clock (bounded to `examples`) hands its step: marked whether it is
    the run's `last`, closing its update window (`CLOSES_WINDOW`), every batch of such a run marked, so
    every step it compiles is one program, fit's, one compiled ahead (`dew.training.ahead.step_batch`)
    and a cooldown's; a run on another clock's batch as it is."""
    return batch if examples is None else {**batch, CLOSES_WINDOW: np.bool_(last)}


def fit_policies[LossT, EffectsT](objective: Objective[LossT, EffectsT], best, stop, scored,
                                 checkpoint_every, *, steps: int | None, tokens: int | None,
                                 accumulation: int, checkpointed: bool, ranked: bool = True,
                                 restore_best: bool = False, examples: int | None = None):
    """A fit's best selection and its stop policy over `objective`: a `Plateau` with its metric bound
    to the objective, or the step, tokens and examples a `Pause` of a run of `steps` and `tokens`, or
    bounded to `examples` no pass counts steps ahead of, updates of `accumulation`, ends it at
    (`Pause.at`), which needs the run `checkpointed` to resume from."""
    if isinstance(checkpoint_every, datetime.timedelta) and checkpoint_every.total_seconds() <= 0:
        raise ValueError("checkpoint_every duration must be positive")
    pause = stop.at(steps, tokens, accumulation, examples) if isinstance(stop, Pause) else (None, None, None)
    # A pause before the budget's end ends a run its checkpoint resumes; one at the end pauses nothing.
    if any(point is not None for point in pause) and not checkpointed:
        raise ValueError("a Pause ends a run its checkpoint resumes, and this trainer has no "
                         "checkpointer; pass Checkpoints(directory)")
    plateau = stop if isinstance(stop, Plateau) else None
    raw = (
        ()
        if best is None
        else tuple(best)
        if isinstance(best, Sequence) and not isinstance(best, str)
        else (best,)
    )

    def objectives_loss(choice) -> bool:
        # The objective's own `loss` method, the shorthand for its training loss (`objective.scalars.loss`).
        return (isinstance(choice, types.MethodType) and choice.__name__ == 'loss'
                and choice.__self__ is objective)

    def owned(choice):
        if objectives_loss(choice):
            return objective.scalars.loss
        if isinstance(choice, types.MethodType):
            raise TypeError("a training selector must be this objective's loss or declared scalar")
        if isinstance(choice, TrainingScalar) and choice.owner is not objective:
            raise ValueError("training scalar belongs to a different objective")
        if isinstance(choice, Best) and objectives_loss(choice.score):
            # The objective's loss as a score is ranked as its training scalar, as the loss given alone is;
            # any other method a score is a custom score of the fit's scores (`Best.score`).
            return dataclasses.replace(choice, metric=objective.scalars.loss.name, split="train", score=None)
        return choice

    # The objective's training scalars, which a selection of the `train` split names (`Best.resolved`).
    scalars = objective.scalars.__getitem__
    selection = tuple(
        (chosen if isinstance(chosen, Best) else Best(chosen)).resolved(scored, scalars)
        for chosen in (owned(choice) for choice in raw)
    )
    labels = [(choice.split, choice.metric) for choice in selection
              if choice.score is None and choice.split != Summary.SPLIT]
    if len(labels) != len(set(labels)):
        raise ValueError("select each metric once; one Best.top already keeps all its winners")
    if checkpointed and not ranked and restore_best and not selection:
        raise ValueError("restore_best with Keep(ranked=False) requires an explicit best ranking")
    if plateau is not None:
        # A name binds as a Best of it does, to the metric fit scores under it, its split and direction.
        metric = plateau.metric if isinstance(plateau.metric, str) else owned(plateau.metric)
        if not isinstance(metric, (str, Metric, TrainingScalar, Summary)):
            raise TypeError(
                "Plateau selects a declared metric object or summary, not a Best policy or score function"
            )
        stopping = Best(metric, mode=plateau.mode, split=plateau.split).resolved(scored, scalars)
        plateau = dataclasses.replace(plateau, metric=stopping.metric, mode=stopping.mode,
                                      split=stopping.split)
    return selection, plateau, pause


def first_batch(loader: Loader, partition: DataPartition) -> Batch:
    """The first batch of `partition`'s share, its reader closed after."""
    return _available(loader, partition, _first_read(loader, partition))


def _available(loader: Loader, partition: DataPartition, batch: Batch | None) -> Batch:
    """An empty share may infer input shapes from a peer when the pool has examples."""
    if batch is None and partition.count > 1:
        batch = _pooled_first(loader, partition)
    if batch is None:
        raise ValueError("the training data holds no batch to read the model's input shape off")
    return batch


def _pooled_first(loader: Loader, partition: DataPartition, *, kept: bool = False) -> Batch | None:
    """The first batch of the first of `partition`'s pool's shares whose training stream holds one, read
    afresh (and `kept`, `_first_read`); None where none does."""
    shares = (dataclasses.replace(partition, index=index) for index in range(partition.count))
    reads = (_first_read(loader, share, kept=kept) for share in shares)
    return next((read for read in reads if read is not None), None)


@contextlib.contextmanager
def opened_at(loader: Loader, partition: DataPartition, position: bytes | None) -> Iterator[Iterator[Batch]]:
    """`loader`'s training stream of `partition`'s share, restored to `position` where given, which
    refuses a position its plan does not read on from (`dew.data.plan.Plan.check`), closed after."""
    stream = loader.train(partition)
    try:
        if position is not None:
            restore_position(_positioned(stream), position)
        yield stream
    finally:
        closed(stream)


def resumed_first(loader: Loader, partition: DataPartition, resumed: Resumed, *,
                  placed: Callable[[bytes], bytes]) -> Batch:
    """The first batch `resumed` reads on to, for ahead compilation: admitted, sought and read on one stream,
    sought again only past a phase boundary its committed tokens crossed (`placed`)."""
    with opened_at(loader, partition, None) as stream:
        at = admitted(stream, resumed).position
        if at is not None and (moved := placed(at)) != at:
            restore_position(_positioned(stream), moved)
        batch = next(iter(stream), None)
    return _available(loader, partition, batch)


def admitted(stream: Iterator[Batch] | Checkpointable, resumed: Resumed) -> Resumed:
    """`resumed` with the position its data reads on from as `stream` takes it, just opened and left there:
    the saved one, or, its plan changed under a relaxed resume, the one the data starts again at
    (`restarted`). A run admits its position once, on the first stream that reads it, and every later stream
    is restored to that one. A pool's processes each admit their own, entering no
    collective: the caller agrees the outcome."""
    saved, differs = resumed.position, resumed.differs
    if resumed.admitted or (saved is None and not differs):
        if saved is not None:
            restore_position(_positioned(stream), saved)
        return dataclasses.replace(resumed, admitted=True)
    fresh = stream.get_state() if isinstance(stream, Checkpointable) else None
    if not differs:
        assert saved is not None
        try:
            restore_position(_positioned(stream), saved)
            return dataclasses.replace(resumed, admitted=True)
        except PlanChanged as changed:
            if resumed.resume == "exact":
                raise
            differs = tuple(changed.differs)
    if saved is not None or isinstance(stream, StepPhases | PhasedStream | RampedStream):
        assert resumed.step is not None
        saved = restarted(stream, fresh, saved, resumed.step, differs)
        restore_position(_positioned(stream), saved)
    return dataclasses.replace(resumed, position=saved, differs=differs, admitted=True)


def restarted(stream: object, fresh: Position | None, saved: bytes | None, step: int,
              differs: tuple[str, ...]) -> bytes:
    """Where `stream` starts again where its saved plan differs in `differs`: the beginning of its order
    (`fresh`, its state as it opened), or, for a stream read in stages, the stage the run's progress stands
    in (`step`, the run's, or the records and phases its `saved` position states, none where another plan
    version wrote it) opened at its own start, every boundary kept where the run's progress places it
    (`StepPhases.restarted`, `PhasedStream.restarted`, `RampedStream.restarted`). A run bounded in examples
    keeps its bound on its own count (`FitPlan.finished`). Refused where the stream keeps no position."""
    if isinstance(stream, StepPhases | PhasedStream | RampedStream):
        # A position another plan version wrote states nothing this Dew reads (`dew.data.plan.read_by`).
        start = stream.restarted(step, None if "version" in differs else saved)
    elif fresh is not None:
        start = fresh
    else:
        raise PlanChanged(differs, f"the saved data position's plan differs from this run's in "
                          f"{', '.join(differs)}, and the run's stream keeps no position to start from, so "
                          "its data cannot start again: resume it exactly with the data that wrote it, or "
                          "start a new run from its weights")
    return start if isinstance(start, bytes) else json.dumps(start).encode()


def _positioned(stream: object) -> Checkpointable:
    """`stream`, which a resume restores: refused where it keeps no position."""
    if not isinstance(stream, Checkpointable):
        raise TypeError("the training stream keeps no position a resume reads its batch from")
    return stream


def _first_read(loader: Loader, partition: DataPartition, *, kept: bool = False) -> Batch | None:
    """The first batch `loader`'s training stream gives `partition`'s share, the stream then closed; None
    where it holds none. A batch `kept` holds copies of its arrays, which outlive the stream, as a batch a
    stream yields does only until its next read (`Loader`)."""
    with opened_at(loader, partition, None) as stream:
        batch = next(iter(stream), None)
        if kept and batch is not None:
            batch = jax.tree.map(lambda leaf: np.array(leaf) if isinstance(leaf, np.ndarray) else leaf, batch)
        return batch


type HandedSplits = (Dataset | pygrain.MapDataset | pygrain.IterDataset
                     | Mapping[str, Dataset | Handed | Split | EvalSuite])
"""`fit`'s validation: a chain or a Grain dataset, the split `val`, or splits by name, each a chain, a
Grain dataset, NumPy arrays, a reader or an evaluation suite."""


class FitArguments(TypedDict, total=False):
    """`Trainer.fit`'s keywords for what a run is asked for beside its data, its starting state and its
    resume, which select where it starts rather than what it plans: its length, cadences, scores, policies
    and reading, every keyword `Trainer._fit_plan` takes, which states their defaults. `fit` hands them to
    it as asked, and so does a run compiled ahead, which plans its evaluations from them
    (`dew.training.ahead.compile_ahead`'s `fit`, `fit_plan`), as a configured run hands them to `fit`
    (`dew.config.RunConfig.train`)."""

    steps: int | None
    epochs: int | None
    tokens: int | None
    examples: int | None
    max_tokens: int | None
    log_every: int | str | Counted
    eval_every: Cadence | str
    checkpoint_every: Cadence | str | datetime.timedelta
    checkpoint_final: bool
    scored_to: str | os.PathLike[str] | None
    metrics: Sequence[Metric]
    preview: bool
    best: str | Metric | TrainingScalar | types.MethodType | Best | Sequence[Best] | None
    stop: Plateau | Pause | None
    restore_best: bool
    cooldowns: Cooldowns | None
    validation: HandedSplits | None
    summaries: Sequence[Summary]
    observe: Observe | None
    device_prefetch: int


def handed_splits(
        validation: HandedSplits | None) -> Dataset | Mapping[str, Dataset | Split | EvalSuite] | None:
    """`fit`'s validation with what was handed as it is read as handed (`dew.data.handed.native`): a
    Grain dataset as the split `val`, and a named split's Grain dataset or NumPy arrays as that split.
    Arrays are a split by name alone, as a mapping of splits is one by its names."""
    if isinstance(validation, pygrain.MapDataset | pygrain.IterDataset):
        return {"val": native(validation, training=False)}
    if validation is None or isinstance(validation, Dataset):
        return validation
    return {name: _handed_split(entry) for name, entry in validation.items()}


def _handed_split(entry: Dataset | Handed | Split | EvalSuite) -> Dataset | Split | EvalSuite:
    """One split of `handed_splits`: read as handed where it is a Grain dataset or arrays."""
    if isinstance(entry, Mapping | pygrain.MapDataset | pygrain.IterDataset):
        return native(entry, training=False)
    return entry


def check_inputs(trainer, device: Batch) -> None:
    """Refuse a training batch's device fields (`split_fields`) the objective's declared inputs or
    post-`DeviceStep` admission schema do not take, as every process agrees, before its first step compiles:
    the batch the device steps of its phase make (`PhasePasses.device`, `at` it), which the objective reads
    (`model_inputs`, row 18751)."""
    inputs = trainer.objective.inputs
    steps = trainer.phase_passes.device
    if inputs is None and not steps:
        return
    with jax.set_mesh(trainer.device_mesh):
        checked = model_shapes(steps, device) if steps else device

    def _admit_shapes() -> None:
        if inputs is not None:
            inputs.check(checked)
        if steps:
            trainer.objective.admit_shapes(checked)

    agreed("training input declaration", _admit_shapes)


def unrecorded_parts(objective: str, dataset: Dataset | Loader | Handed, *, optimized: bool,
                     seeded: bool, mesh: MeshSpec | Mesh | None, given: Mapping[str, object]) -> list[str]:
    """Why a run's record cannot rebuild a trainer's run on `dataset`, each a part a
    `dew.config.RunConfig` states otherwise, read from the trainer's own fields
    (`Checkpoints.python_run`): an objective, of the class `objective` names, built in Python, an optax
    optimizer (not `optimized` from an OptimConfig), a JAX key (no integer seed), a native mesh, a
    compiled Loader, and each part `given` to the trainer that a run's record does not state. A run
    built as a RunConfig writes its own record, which rebuilds it, before it trains."""
    reasons = [f"the objective, {objective}, was built in Python; a run's record names it "
               f"by an ObjectiveConfig over a ModelConfig"]
    if not optimized:
        reasons.append("the optimizer is an optax transformation; a run's record states an OptimConfig")
    if not seeded:
        reasons.append("the key is a JAX key; a run's record states an integer seed")
    if isinstance(mesh, Mesh):
        reasons.append("the mesh is a jax.sharding.Mesh; a run's record states a MeshSpec")
    if isinstance(dataset, Loader):
        reasons.append("the data is a compiled Loader; a run's record states its chain")
    elif not isinstance(dataset, Dataset):
        reasons.append("the data was handed as it is, a Grain dataset or arrays; a run's record states "
                       "a chain")
    reasons += [f"{name} is given to the trainer, which a run's record does not state"
                for name, part in given.items() if part is not None]
    return reasons


def stage_reached(plan: FitPlan, run: FitRun, *, opens: bool = True
                  ) -> tuple[PhasedStream | StepPhases, bytes, int] | None:
    """Where the run's commits reached the tokens of the schedule's stage it stands in
    (`dew.data.phases` on `Tokens`), on every process alike, as the committed tokens are the pool's: its
    stream opened again where the step that reached them left it (`phases_ended`; the prefetcher's place,
    the step's batch's, as nothing reads ahead of a step before its stage ends, `Trainer._between_steps`),
    the stages that step's commit passed ended there, reading nothing, and the stage it now reads, closed
    where the run ends at that step (`opens`); what the prefetch worker read ahead of the end is dropped
    untrained. The last stage's tokens, where they end the data, are the run's token budget
    (`dew.training.budget.run_tokens`). None before a stage's end, which the
    run's clock reads off the devices where its steps may have reached it (`FitPlan.committed`), as a token
    budget's."""
    ends = plan.dataset.token_ends
    place = None if run.train is None else run.train.place
    if ends is None or place is None:
        return None

    def reopened() -> Iterator[Batch]:
        assert run.train is not None and run.partition is not None
        run.train.close()
        run.train = None
        return stream_reopened(run, plan.dataset, run.partition)

    reached = phases_ended(reopened, place, ends, run.clock.read)
    if reached is not None and not opens:
        # The run ends at this step: where its stages ended is its last save's, none of them read.
        closed(reached[0])
    elif reached is not None:
        run.source = reached[0]
    return reached


def phases_ended(opened: Callable[[], Iterator[Batch]], place: bytes | _position.Cursor,
                 ends: Sequence[int | None], committed: int
                 ) -> tuple[PhasedStream | StepPhases, bytes, int] | None:
    """Where `committed` tokens reach the end of the phase a read of phases on the committed-token clock
    (`ends`, the tokens each phase ends at) stands in at `place`, the position the batch of the step that
    committed them left (`DevicePrefetchIterator.place`, a checkpoint's position): the read opened afresh
    (`opened`), each phase whose tokens they reach ended there, one that a single commit passed where it
    starts, reading nothing, and the phase it then reads; None where they reach none, nothing opened, and
    the read closed where its phases cannot end there. The one transition a run's loop (`stage_reached`)
    and its resume (`committed_place`) take: what a prefetch worker read past the step is none of the
    run's, and every process ends its phases at that step, the committed tokens being the pool's, wherever
    its own share's draws stand."""
    stage = _position.phase_of(place)
    if stage >= len(ends) - 1 or committed < (ends[stage] or 0):
        return None
    source, state = opened(), _position.stored(place)
    try:
        if not isinstance(source, PhasedStream | StepPhases):
            raise TypeError("a schedule reads its stages as phases")
        assert state is not None
        while stage < len(ends) - 1 and committed >= (ends[stage] or 0):
            state, stage = source.ending(state), stage + 1
    except BaseException:
        closed(source)
        raise
    return source, state, stage


def committed_place(loader: Loader, partition: DataPartition, position: bytes, committed: int) -> bytes:
    """A resume's `position`, the one it restores or starts again at, with each phase on the committed-token
    clock its checkpoint's `committed` tokens reached ended where it stands (`phases_ended`), as the run's
    loop ends them before its next read: so the batch its start reads first, which its state is checked
    against and its input declared by, is of the phase the run reads on in; as it is where they reach no
    end or it reads no such phases. A plan that refuses it (`PlanChanged`) refuses it here, before anything
    is read."""
    ends = loader.token_ends
    if ends is None:
        return position
    reached = phases_ended(functools.partial(loader.train, partition), position, ends, committed)
    if reached is not None:
        closed(reached[0])
    return position if reached is None else reached[1]


def committed_resume(loader: Loader, partition: DataPartition, resumed: Resumed, committed: int) -> Resumed:
    """`resumed` admitted on `partition`'s stream of `loader` (`admitted`), with the phases `committed`
    tokens, its checkpoint's, reached ended (`committed_place`), as the loop ends them before its next read:
    one transition, before the start reads, checks or compiles anything (`Trainer._starting`)."""
    if not resumed.admitted:
        with opened_at(loader, partition, None) as stream:
            resumed = admitted(stream, resumed)
    if resumed.position is None:
        return resumed
    return dataclasses.replace(resumed,
                               position=committed_place(loader, partition, resumed.position, committed))


@dataclasses.dataclass(frozen=True)
class Resumed:
    """What a fit resumes, read once for its start. The step every process agrees it continues
    (`dew.training.startup.resumed_step`), None for a fresh run, and the data position this process's share
    reads on from (None, the start of its data): the saved one, until a stream of the run's data takes it
    (`admitted`), which replaces it with the one the data starts again at where its plan changed under a
    relaxed resume (`differs`, what changed). A configured run hands its fit (`Trainer._fit`) the step and the
    position it admitted before it replaced its record, its numerics compared among them (`RunConfig.train`,
    row 13708), which its start then neither chooses, reads nor checks again."""

    step: int | None
    position: bytes | None = None
    differs: tuple[str, ...] = ()
    resume: DataResume = "exact"
    """How a stream that refuses `position` goes on: started again (`relaxed`) or refused (`exact`)."""
    control: Mapping[str, JSON] = dataclasses.field(default_factory=dict)
    """The step's control record (`Checkpoints.control`), which the run's clocks go on from."""
    admitted: bool = False
    """Whether `position` is settled: every stream is restored to it as it is."""
    training: JSON = None
    """The training record its run admitted the step by (`RunConfig._trained_record`: a checkpoint's own,
    the passes of a checkpoint's phases that records none its run's), which its restore takes the phases
    it trained from (`PhasePasses.resumed`); None for the checkpoint's own, read at its restore."""


@dataclasses.dataclass(frozen=True)
class Start:
    """What `Trainer.place` reads before it places the state (`Trainer._started`): the objective's
    held tree and the key, the state's shapes, which frozen leaves its init passes through and which it
    builds (`traced_draw`), the checkpoint step a run resumes from, the state's placement and its build."""

    initializer: Initializer
    key: jax.Array
    abstract: TrainState
    through: dict[int, int]
    built: tuple[int, ...]
    resume: int | None
    shardings: Placement[TrainState]
    build: Callable[[Initializer, jax.Array], TrainState]
    """The fresh state's build replayed from the program its shapes were traced from (`traced_draw`),
    which the start's program traces in place of the objective's init."""
    held: Mapping[int, int]
    """Each device's bytes of the state, by its id, as the layout validates its placement
    (`Validation.device_bytes`): its own memory's alone, none of a field kept in the host's."""
    staging: StageLocal
    """How the state keeps its runs (`Trainer._staging`), which its held tree is laid out as
    (`execution.held_initializer`): the runs stage-local stacked, the host tables padded."""
    kept: bool = False
    """Whether its build is the one its process keeps for the trainer's refits (`traced_draw`'s, under the
    trainer's step key): only such a build's program a refit reads again (`start_build`)."""
    restoring: Future[tuple[TrainState, bytes | None]] | None = None
    """An array read or fresh draw under way. The caller has already admitted the input cursor."""

    def pending(self, mesh: Mesh) -> int | Callable[[], tuple[TrainState, bytes | None]]:
        """The state bytes still to place, or the placement to finish before measuring free memory."""
        return self.unplaced(mesh) if self.restoring is None else self.restoring.result

    def draw[L, E](self, objective: Objective[L, E], mesh: Mesh) -> Callable[[], TrainState]:
        """Bind the held inputs before the plan selects a phase or changes the objective's remat."""
        from dew.training.distributed import placed_start
        from dew.training.execution import held_initializer

        initializer, owned = held_initializer(objective, objective.initializer, lambda: self.staging,
                                              self.shardings.variables)
        return functools.partial(placed_start, self.placing, initializer, self.key, self.abstract,
                                 self.shardings, mesh, owned)

    @contextlib.contextmanager
    def preparing[L, E](self, step: StepSettings[L, E], run: FitRun, begun: Compiling | None
                        ) -> Iterator[Start]:
        """Fill a fresh state's pinned buffers beside planning. Keep a pool's placement collectives
        in order with the planner's agreements and keep transfers out of live kernel timings.
        A resume has its own read already under way."""
        from dew.nn.kernels.begun import attempting

        if (self.resume is not None or jax.process_count() > 1
                or not any(s.memory_kind == "pinned_host" for s in jax.tree.leaves(self.shardings))):
            yield self
            return
        draw = self.draw(step.objective, step.device_mesh)
        run.start_compiling = None

        def initialized() -> tuple[TrainState, bytes | None]:
            with attempting(begun):
                return jax.block_until_ready(draw()), None

        with run.startup.beside("draw", initialized) as ready:
            yield dataclasses.replace(self, restoring=ready)

    @property
    def placed_variables(self) -> Variables:
        """Its state's variables as shapes at the shardings the start places them at (`shardings`): what a
        plan before the state is placed reads of their placement (`layer_gathers`, which sizes an FSDP
        step's gathers by the layers its parameter axes split)."""
        return placed_shapes(self.abstract.variables, self.shardings.variables)

    def unplaced(self, mesh: Mesh) -> int:
        """The most bytes any of this process's devices of `mesh` takes as the start places the state: the
        state's as the layout validates it (`held`), none of a field kept in the host's, but for the frozen
        held arrays its build keeps as they are (`_kept_through`), each device's own shards of them, at every
        path the state holds one at, as the layout counts it; every other held array it copies."""
        from dew.training.memory import local_devices

        devices = local_devices(mesh)
        inputs = jax.tree.leaves(self.initializer)
        kept = _device_bytes((inputs[given] for given in self._kept_through().values()), devices)
        return max(self.held[device.id] - kept[device.id] for device in devices)

    def freed(self, mesh: Mesh) -> int | None:
        """The most bytes any of this process's devices of `mesh` can free as the start places the state: the
        held arrays in its own memory its build copies, every one but those it keeps as they are
        (`_kept_through`), whose sources it may let go once copied: room its devices may gain beside what a
        plan read of them before the state was placed (`StepCompiler.refuse_unplaced`). None, unknown, where
        the state holds a held array it copies at several paths, which the layout counts at each and the
        build places once or more (`placed_start`'s `held_at`; row 11712's review)."""
        from dew.training.memory import local_devices

        kept = self._kept_through()
        copied = [given for index, given in self.through.items() if index not in kept]
        if len(set(copied)) < len(copied):
            return None
        devices = local_devices(mesh)
        held = set(kept.values())
        freed = _device_bytes((leaf for position, leaf in enumerate(jax.tree.leaves(self.initializer))
                               if position not in held), devices)
        return max(freed[device.id] for device in devices)

    def _kept_through(self) -> dict[int, int]:
        """Each path of the state (`through`'s index) its build (`placing`) holds a frozen held array at as
        it is, to that array's position among the initializer's leaves: the array placed, in a device's own
        memory, where the build keeps it (`StartBuild.shared`), at a path the build places there; a path of
        another placement takes a copy of its own (row 11712's review: a model of its own beside the build's
        named a path kept whose placement the build copies)."""
        placing = self.placing
        if placing.frozen is None:
            return {}
        inputs, where = jax.tree.leaves(self.initializer), placing.frozen[0]
        return {index: given for index, given in placing.through.items()
                if isinstance(leaf := inputs[given], jax.Array)
                and (leaf.sharding.memory_kind or "device") == "device"
                and leaf.sharding == placing.shared.get(given) == where[index]}

    @functools.cached_property
    def placing(self) -> StartBuild:
        """How a fresh state is built and placed (`dew.training.distributed.start_build`), its program built
        once, whether its start is compiled beside the step (`start_compiling`) or as it is placed: made
        where a fresh start is placed or compiled, never for a host-master run's, which places its own
        (`placed_host`)."""
        from dew.training.distributed import start_build

        return start_build(self.build, self.shardings, self.through, self.built,
                           kept=self.kept)


def _device_bytes(leaves, devices) -> collections.Counter:
    """The bytes each of `devices` holds, by its id, of the arrays among `leaves` in its own memory: a shard
    on another device (a host's CPU whose id is a GPU's) counts for none of them (row 11712's review)."""
    held: collections.Counter = collections.Counter()
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and (leaf.sharding.memory_kind or "device") == "device":
            for shard in leaf.addressable_shards:
                if shard.device in devices:
                    held[shard.device.id] += shard.data.nbytes
    return held


def _rollout_admitted(rollout: Rollout | None) -> Rollout | None:
    """`rollout`, refused where it checkpoints state (`Rollout`'s `saved_shapes` not None) in a pool of
    several processes: each process holds its own environments and a checkpoint holds the pool's tree.
    A run with a checkpointer reads this as its fit starts, before it restores or steps and after any
    pool its program formed, and again as it restores the rollout (`_rollout_resumed`), which `place`
    does too; the pool's size is read without opening the backend (`pool_size`). Read at this boundary,
    as the trainer reads a rollout's optional members."""
    shapes = getattr(rollout, "saved_shapes", None)
    if shapes is not None and pool_size() > 1 and shapes() is not None:
        raise ValueError(f"{type(rollout).__name__} checkpoints the state it carries, which a run of "
                         f"{pool_size()} processes holds one of a process, and a checkpoint holds the "
                         "pool's; train it on one process")
    return rollout


def source_opened(run: FitRun, dataset: Loader, partition: DataPartition, position: bytes | None
                  ) -> tuple[Iterator[Batch], tuple[Batch, Position | None] | None]:
    """The training stream of `partition` and its first batch, chosen in one round every process enters
    alike (`agreed`), whichever its own share holds: the stream a start primed (`FitRun.primed`, its batch
    and the position after it) where it primed this share at `position`, a resumed pool's processes taking
    it together or none, else one opened afresh, the primed one it does not take closed. Held by `run`
    (`FitRun.source`) as it is chosen, so the fit's cleanup closes it where a peer's open failed: no
    process opens alone ahead of the pool's collectives (row 19780)."""
    primed, run.primed = run.primed, None
    mine = primed is not None and primed[0] == partition and primed[4] == position
    if run.checkpointed and jax.process_count() > 1:
        mine = all(from_every_process(mine))

    def chosen() -> tuple[Iterator[Batch], tuple[Batch, Position | None] | None]:
        if mine and primed is not None:
            run.source = primed[1]
            return primed[1], (primed[2], primed[3])
        if primed is not None:
            closed(primed[1])
        return _held_open(run, dataset, partition), None

    return agreed("training stream open", chosen)


def stream_reopened(run: FitRun, dataset: Loader, partition: DataPartition) -> Iterator[Batch]:
    """`run`'s training stream of `partition` opened again (a cooldown branch's and the run's after it, a
    token phase's, a read retimed into its workers), in one round every process enters alike, as its first
    open is (`source_opened`): held by `run` as it opens (`FitRun.source`), so a share one process fails to
    open fails every process there, the fit's cleanup closing what its peers opened, none crossing alone into
    the collectives after it (row 19842)."""
    return agreed("training stream reopen", functools.partial(_held_open, run, dataset, partition))


def _held_open(run: FitRun, dataset: Loader, partition: DataPartition) -> Iterator[Batch]:
    """`dataset`'s training stream of `partition`, held by `run` as it opens (`FitRun.source`)."""
    run.source = stream = dataset.train(partition)
    return stream


def handed_start(train: DevicePrefetchIterator | None, dataset: Loader, partition: DataPartition
                 ) -> Callable[[], _position.Place]:
    """Where the training stream of `partition` starts for a fit handed a state inside an update
    (`FitRun.window_handed`), read on every process alike (`agreed`), so a share one process fails to open
    fails all of them there, none alone before the collectives after it (row 19780): an opened stream's
    (`train`'s start) at admission; for a fit that opened none, one opened and closed on this thread where a
    save or a branch needs it (`dew._position.Unread`)."""
    if train is not None:
        return functools.partial(agreed, "handed stream start", train.start)

    def read() -> _position.Read:
        stream = dataset.train(partition)
        try:
            return source_place(stream)
        finally:
            closed(stream)
    return lambda: _position.Unread(functools.cache(functools.partial(agreed, "handed stream start", read)))


def _rewinder(rollout: Rollout | None) -> Callable[[], None] | None:
    """The call putting a rewinding `rollout` back where it stands now (`Rewinding`), None for another."""
    return rollout.rewinder() if isinstance(rollout, Rewinding) else None


def _rollout_saved(rollout: Rollout | None) -> Mapping[str, object] | None:
    """The state a checkpoint holds of `rollout` (`Rollout`'s `saved`), read at this boundary, its host
    leaves placed on the default device as every checkpoint's leaves are arrays; None for none. A 64-bit
    host leaf is refused: JAX keeps it in 32 bits unless it runs in 64, so a rollout writes a wide count
    as 32-bit words."""
    saved = getattr(rollout, "saved", None)
    tree = None if saved is None else saved()
    if tree is None:
        return None

    def placed(leaf):
        if isinstance(leaf, jax.Array):
            return leaf
        host = np.asarray(leaf)
        if host.dtype.itemsize > 4 and not jax.config.read("jax_enable_x64"):
            raise ValueError(f"{type(rollout).__name__} saves a {host.dtype} leaf, which a checkpoint keeps "
                             "in 32 bits with JAX's 64-bit mode off: save it as 32-bit words")
        return jax.device_put(host)

    return jax.tree.map(placed, dict(tree))


def _rollout_resumed(rollout: Rollout | None, checkpoints: Checkpoints, step: int,
                     where: jax.sharding.Sharding) -> None:
    """`rollout` carrying on from the state the step it resumes from holds (`Rollout`'s `restored`, read at
    this boundary, as `saved_shapes` is: a rollout is any callable), a key read back typed, as the run's
    own key is (`request_key`); a rollout that saves none (its `saved_shapes` None, or absent) resumes as
    it starts, and one whose step holds none (a checkpoint written before rollouts saved theirs) starts
    its state afresh, said. A pool of several processes is refused one that saves its state before it
    restores any (`_rollout_admitted`): `place` restores here as `fit` does."""
    _rollout_admitted(rollout)
    shapes, restored = getattr(rollout, "saved_shapes", None), getattr(rollout, "restored", None)
    if shapes is None:
        return
    if restored is None:
        raise TypeError(f"{type(rollout).__name__} saves its state and holds no `restored` to carry on "
                        "from it")
    shaped = shapes()
    if shaped is None:
        return
    # The pool's state, placed as the run's key is, every device holding it whole.
    template = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), shaped)
    tree = checkpoints.rollout_state(step, template)
    if tree is None:
        _log.warning("step %d holds no state of the run's %s: it starts its environments afresh", step,
                     type(rollout).__name__)
        return

    def typed(leaf, want):
        keyed = jnp.issubdtype(want.dtype, jax.dtypes.prng_key) and not jnp.issubdtype(
            leaf.dtype, jax.dtypes.prng_key)
        return jax.random.wrap_key_data(leaf) if keyed else leaf

    # Read as the keys the step holds: one saved before the rollout held a key lacks it (`rollout_state`).
    restored(jax.tree.map(typed, tree, {name: template[name] for name in tree}))
