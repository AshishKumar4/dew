"""Coordinated evaluation of trained variables, independent of optimization."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import itertools
import logging
import operator
import os
import time
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from typing_extensions import TypeIs

from dew._cleanup import exited
from dew._coordination import (
    agree_process_phase,
    agreed,
    agreed_outcome,
    agreed_same,
    agreed_values,
    broadcast_from_process_zero,
    from_every_process,
)
from dew._records import JSON
from dew.artifacts import Artifact, Artifacts, FixedRows
from dew.batch import VALID_ROWS, Batch, Variables
from dew.collective import collective_host
from dew.data.dataset import DataPartition, Reader, closed, row_field, rows_of, take_batch, take_rows
from dew.data.pipeline import Dataset
from dew.distributed.batches import (
    batch_signature,
    placed_abstract,
    row_origins,
    shard_batch,
    shared_host_fields,
    split_fields,
    with_host,
)
from dew.distributed.placement import Layout, MeshSpec, Placement
from dew.nn.kernels.options import collecting, program, shapes_of
from dew.nn.sharding import Link, tracing
from dew.objectives.base import Effects, Loss, Metric, Objective, Ratio, Shown, Step, TrainingScalar, Weighted
from dew.objectives.passes import PassReports
from dew.scores import Summary, recorded_name
from dew.telemetry.profile import region
from dew.telemetry.records import EvaluationFailed
from dew.training.cadence import AtSteps, Counted
from dew.training.memory import noted_outside
from dew.training.staging import fetched, fetched_state
from dew.training.tracker import Tracker, write_artifact
from dew.training.transaction import with_ema

if TYPE_CHECKING:
    from dew.inputs.spec import InputSpec
    from dew.state import TrainState
    from dew.training._fit import FitPlan, FitRun
    from dew.training.display import TrainingDisplay

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Flown:
    """The scores a split's episodes earned in one evaluation, by name: the artifact every
    `EpisodeScore` of the split reads."""

    scores: Mapping[str, float]


@dataclass(frozen=True)
class EpisodeScore:
    """A score a split's episodes report (`Episodes`), declared as any metric is, so a selection, a stop
    or a summary reads it as a data split's (`Best("flight/return")`): its `name` and how it shows
    (`shown`, which way is better). A pass holds one artifact, the episodes' `Flown` scores, which it
    reads its own entry of."""

    name: str
    shown: Shown

    @property
    def reads(self) -> type:
        return Flown

    def __call__(self, artifact: Artifact, batch: Batch, /) -> float:
        if not isinstance(artifact, Flown):
            raise TypeError(f"{self.name} reads a split's episodes (Flown), not a {type(artifact).__name__}")
        return float(artifact.scores[self.name])

    def merge(self, accumulated: float, contribution: float, /) -> float:
        return contribution

    def finalize(self, accumulated: float, /) -> float:
        return accumulated


@dataclass(frozen=True)
class Episodes:
    """A split scored by flying a policy, not by reading records: `score(variables, key)` returns the
    split's scores by name (`dew.rl.evaluation.episodes`), each declared with how it shows (`scores`,
    the split's metrics, `EpisodeScore`). It goes where a reader goes (`EvalSuite(Episodes(...))`), and
    `Evaluation.run` scores it on the averaged weights where the run keeps them, on every process and
    agreed (a scorer that fails on one, or reports other scores than `scores` declares, fails the
    evaluation on all), process 0's scores the pool's, each of the metrics asked for (all of `metrics`
    unless a suite names fewer) named `<split>/<name>` as a data split's; a warming pass flies to compile
    and keeps none. Its key is
    the evaluation's event key (`_event`: the run's key folded with 'EVAL' and the step) folded with
    'EPIS'. It reads no batches, so a run's data metrics and loss are not its."""

    score: Callable[[Variables, jax.Array], Mapping[str, float]]
    scores: Mapping[str, Shown]

    @functools.cached_property
    def metrics(self) -> tuple[Metric, ...]:
        """The split's metrics: one `EpisodeScore` a declared score, made once, so a selection given one
        (`Best(split.metrics[0])`) reads the very metric the run declares."""
        return tuple(EpisodeScore(name, shown) for name, shown in self.scores.items())


type Split = Reader | Episodes
"""What a validation split is scored from: the batches a reader opens, or the episodes a policy flies."""


def episodic(reader: Reader | Dataset | Episodes | None) -> TypeIs[Episodes]:
    """Whether a split is scored by its episodes (`Episodes`) rather than by the batches a reader
    opens: the one test every reader of a suite's data makes."""
    return isinstance(reader, Episodes)


@dataclass(frozen=True)
class EvalSuite:
    """A validation split `fit` scores with its own metrics on its own cadence.

    Empty `metrics` scores fit's, and `every` None scores it on fit's
    `eval_every`. A `best` or `stop` policy that reads a suite running on no
    cadence also scores every checkpoint, by each suite it reads; one whose
    suites all run on cadences ranks the steps their evaluations score, a
    winner saved there, and leaves the checkpoints between them unscored.
    Every suite is scored at the end, so no ranking reads an earlier score
    (`FitPlan.saved_suites`). A split scored by its episodes holds an
    `Episodes` as its `data`.
    """

    data: Split
    metrics: Sequence[Metric] = ()
    every: int | str | Counted | AtSteps | None = None


@dataclass(frozen=True, eq=False)
class SplitLoss:
    """A validation split's loss, which its evaluation records beside the split's metrics
    (`<split>/loss`) wherever the objective defines one (`Objective.defines_validation_loss`): a score
    the fit declares for each split it validates whose suite holds no metric named `loss` of its own, so
    `Best` and `Plateau` rank it by its name, lower better, as they rank a metric. Each split's is its
    own object, as each suite's instance of one metric is."""

    name = "loss"
    shown = Shown(better="lower")


type Declared = Metric | Summary | SplitLoss
type Phase = Literal["midway", "warm", "cooldown", "final"]
"""Which of a run's evaluations failed (`Evaluator.survived`): a step's midway one, its validation warm, a
cooldown branch's, or the run's final one."""
"""A score a fit declares (`dew.training._fit.declarations`), which its selections resolve against."""


EXAMPLES_SCALAR = "evaluation/examples_consumed"
"""The scalar an evaluation of a run on the examples clock records the examples it had consumed under,
the coordinate the run's own clock places it at (`Evaluation.examples`)."""

COOLDOWN = "cooldown"
"""What a cooldown branch's evaluation is named under (`Evaluation.branched`): each split it scores,
`cooldown/<split>`, which no split's own name can be (a split's name holds no `/`), and the examples the
branch had consumed, `cooldown/examples_consumed`, apart from the run's own at the step it branched at
(`EXAMPLES_SCALAR`)."""


@dataclass(frozen=True)
class Evaluation:
    """The result of one evaluation, with its previews kept on process 0.

    Every process holds the same `scores`, row counts and RNG identity
    (`event_key`). Each score's name starts with the split, as in `val/loss`.
    `coordinated_batches` is the number of batches every process scored, and
    `records` the number of real rows in them, which covers every record of the
    split once. `elapsed_seconds` is process 0's wall time, including closing the
    batch iterator. `examples` is the source examples the run had consumed when it
    evaluated, on the examples clock, its own coordinate there; None on another. The
    metric accumulators and the validation batches are not kept.
    """

    step: int
    split: str
    scores: dict[str, float]
    coordinated_batches: int
    records: int
    event_key: tuple[int, ...]
    elapsed_seconds: float
    previews: tuple[Artifact, ...]
    examples: int | None = None
    real_token_share: float | None = None
    """Of the tokens the split's batches computed (each row's `Objective.row_tokens`, padding and a
    drained rank's repeats included), the share the loss scored (`Objective.scored_tokens` of its real
    rows); None where the objective counts no tokens or its rows declare none."""

    @property
    def scalars(self) -> dict[str, float]:
        """Return the metric values, plus the split's counts if a batch was scored
        (`evaluation/counts/<split>/records`, each split's its own at a step that scores several, apart
        from every summary's, `Summary.SPLIT`, and its `real_token_share` where known), and on the
        examples clock the examples the run had consumed (`EXAMPLES_SCALAR`), a cooldown branch's under its
        own name (`COOLDOWN`)."""
        named = f"{COOLDOWN}/examples_consumed" if self.split.startswith(f"{COOLDOWN}/") else EXAMPLES_SCALAR
        clocked = {} if self.examples is None else {named: float(self.examples)}
        if not self.coordinated_batches:
            return {**self.scores, **clocked}
        share = ({} if self.real_token_share is None else
                 {f"evaluation/counts/{self.split}/real_token_share": self.real_token_share})
        return {**self.scores,
                f"evaluation/counts/{self.split}/coordinated_batches": float(self.coordinated_batches),
                f"evaluation/counts/{self.split}/records": float(self.records), **share, **clocked}

    def _report(self, display: TrainingDisplay, tracker: Tracker | None) -> None:
        """Print this evaluation on rank zero (`display`) and log its previews and scores there to `tracker`,
        every process agreeing it was reported: the trainer's, whose display is its own."""
        def report() -> None:
            if jax.process_index() != 0:
                return
            display.evaluation(self)
            if tracker is not None:
                for artifact in self.previews:
                    tracker.artifact(artifact, self.step)
                scalars = self.scalars
                if scalars:
                    tracker.log(scalars, self.step)

        agreed("evaluation reporting", report)

    def branched(self) -> Evaluation:
        """This evaluation as a cooldown branch's: its split and every score named under `COOLDOWN`."""
        return replace(self, split=f"{COOLDOWN}/{self.split}",
                       scores={f"{COOLDOWN}/{name}": value for name, value in self.scores.items()})

    @classmethod
    def run(cls, objective: Objective[Loss, Effects], variables: Variables,
            batches: Reader | Dataset | Episodes | None, *,
            key: int | jax.Array, metrics: Sequence[Metric] = (),
            step: int | jax.Array = 0, averaged: Variables | None = None,
            preview: bool = False, mesh: Mesh | None = None, split: str = "val",
            schedule_step: int | jax.Array | np.ndarray | None = None, loss: bool = False,
            training: Mapping[str, jax.Array] | None = None, warm: bool = False,
            updates: int | jax.Array | None = None,
            scored_to: str | os.PathLike[str] | None = None, microbatch: int | None = None) -> Evaluation:
        """Evaluate the split, including real rows from every process. Ranks with fewer batches
        continue with masked copies until the longest share finishes. Metrics see only real rows.
        Scores reach every process, previews stay on rank zero. A batch of more rows than `microbatch` (a
        training step's microbatch, its rows over every data share) is scored a microbatch at a time
        (`_Microbatches`), in the shape and memory the step trains in.

        Pass a reader or a Dataset. Training scores are included in the event for ranking.
        The evaluation key folds in the attempted step. The schedule and committed update
        counts each default to that step when omitted. A preview uses a different folded key.

        An explicit warm pass scores at most two batches and publishes nothing. Training can
        instead prepare the scoring programs over admitted shapes. With scored_to, rank zero
        writes the real rows' artifacts to <split>-<batch>.npz for offline scoring.

        The caller reports the result. A pool must agree on any failure before the next
        collective. An in-flight device failure requires ending the distributed runtime."""
        from dew.data.compile import held
        from dew.nn.inputs import request_key
        requested = request_key(key)
        if episodic(batches):
            # A policy flies off the mesh, reading a stage-local store as its layers (`off_stages`).
            return cls._episodes(batches, averaged if averaged is not None else variables, key=requested,
                                 step=step, schedule_step=schedule_step, updates=updates, split=split,
                                 warm=warm, metrics=metrics or batches.metrics, training=training)
        if isinstance(batches, Dataset):
            batches = held(batches, objective=objective.data())
        started = time.perf_counter()
        root = jax.process_index() == 0
        _agree_configuration(metrics, batches, split, loss=loss, training=training is not None, warm=warm)
        preview_enabled = bool(broadcast_from_process_zero(root and preview))
        pooled = (MeshSpec().build() if mesh is None else mesh) if jax.process_count() > 1 else None

        def placed(key: jax.Array) -> jax.Array:
            if pooled is None or key.committed:
                return key
            # On every device of the pass's mesh, as a run's state holds its key: the programs a pool compiles
            # alike over its folds (`_compile_scores`) are then those it runs, where an uncommitted key's fold
            # compiles placed and runs unplaced. Its words placed from the host, as JAX
            # places no device array on devices of other processes.
            words = jax.device_put(np.asarray(jax.random.key_data(key)), NamedSharding(pooled, P()))
            return jax.random.wrap_key_data(words, impl=jax.random.key_impl(key))

        # Each a rank's own work, agreed before any collective after it: a failure one rank meets, the pool's.
        key = agreed("evaluation key placement", lambda: placed(requested))
        event_step, context, event_words, training_scores = _event(
            key, step, schedule_step, averaged, training, updates)
        score_key, preview_key = agreed("evaluation keys folded", lambda: (
            _folded(context.key, _SCORE), _folded(context.key, _PREVIEW)))
        scores: dict[str, float] = {}
        previews: tuple[Artifact, ...] = ()
        scored = records = 0
        share = None
        written = None if scored_to is None or warm else Path(scored_to) / split
        # Root writes what it is asked to keep, and every process scores the batches it writes, so each
        # runs the same collectives: root's ask is the pool's.
        kept = bool(broadcast_from_process_zero(root and written is not None))
        if batches is not None and (metrics or preview_enabled or loss or kept):
            scores, previews, scored, records, share = _score_split(
                objective, variables, batches, context, mesh if pooled is None else pooled, metrics=metrics,
                split=split, root=root, preview_enabled=preview_enabled, score_key=score_key,
                preview_key=preview_key, loss=loss, warm=warm, written=written if root else None,
                kept=kept, alike=pooled is not None, microbatch=microbatch)
        scores.update(training_scores)
        elapsed = time.perf_counter() - started
        scores, elapsed = broadcast_from_process_zero((scores, elapsed))
        return cls(event_step, split, scores, scored, records, event_words, elapsed, previews,
                   real_token_share=share)


    @classmethod
    def _episodes(cls, episodes: Episodes, variables: Variables, *, key: jax.Array, step: int | jax.Array,
                  schedule_step: int | jax.Array | np.ndarray | None, updates: int | jax.Array | None,
                  split: str,
                  warm: bool, metrics: Sequence[Metric], training: Mapping[str, jax.Array] | None
                  ) -> Evaluation:
        """`run`'s evaluation of a split scored by its episodes: its metrics checked and agreed as a data
        split's are (`_agree_configuration`), each one reading the flight's scores (`Flown`), its clocks,
        key and training values as well (`_event`); then, on every process and agreed, the flight, its
        scores held to those the split declares and each metric asked for read off them (`EpisodeScore`)
        and named `<split>/<name>`, process 0's the pool's; a warming pass flies once to compile and keeps
        none."""
        started = time.perf_counter()
        _agree_configuration(metrics, episodes, split, loss=False, training=training is not None, warm=warm)
        unread = [metric.name for metric in metrics if not issubclass(metric.reads, Flown)]
        if unread:
            raise ValueError(f"the {split} split is scored by its episodes, which its metrics read (Flown); "
                             f"{unread} read none")
        event_step, context, event_words, training_scores = _event(key, step, schedule_step, None, training,
                                                                   updates)

        def flown() -> dict[str, float]:
            reported = Flown(dict(episodes.score(variables, _folded(context.key, 0x45504953))))
            if set(reported.scores) != set(episodes.scores):
                raise ValueError(f"the {split} split's episodes report {sorted(reported.scores)}, and it "
                                 f"declares {sorted(episodes.scores)}")
            # A split's episodes read no batch: each of its metrics reads the one artifact the flight made.
            return {} if warm else {f"{split}/{metric.name}": metric.finalize(metric(reported, {}))
                                    for metric in metrics}

        scores = {**agreed(f"{split} episodes", flown), **training_scores}
        scores, elapsed = broadcast_from_process_zero((scores, time.perf_counter() - started))
        return cls(event_step, split, scores, 0, 0, event_words, elapsed, ())


def _pick(artifacts: tuple[Artifact, ...], reads: type):
    """Find the one artifact a metric reads, refusing an ambiguous report."""
    matching = [artifact for artifact in artifacts if isinstance(artifact, reads)]
    if len(matching) != 1:
        raise ValueError(
            f"a metric reads {reads.__name__}, and the objective's evaluation produced "
            f"{[type(a).__name__ for a in artifacts]}")
    return matching[0]


def _artifacts(value: Artifacts | None) -> tuple[Artifact, ...]:
    """Read an objective's report as a tuple, whether it returned one or many."""
    return () if value is None else value if isinstance(value, tuple) else (value,)


class _LossSums:
    """The validation loss's statistics, summed on the devices in batch order by a program of Dew's
    (`_summed`), reduced there (`reduced`) and read once after the split, every rank agreeing on the
    value: each a program a run compiled ahead takes (`warmed_ahead`)."""

    def __init__(self) -> None:
        self._total = None

    def add(self, statistics) -> None:
        if statistics is None:
            return
        self._total = statistics if self._total is None else _summed(self._total, statistics)

    def value(self, objective: Objective[Loss, Effects], mesh: Mesh) -> float | None:
        reduced = self.reduced(objective, mesh)
        if reduced is None:
            return None
        value, valid = reduced
        if not bool(valid) or not np.isfinite(float(value)):
            raise ValueError("validation loss has no finite statistical support")
        return float(value)

    def reduced(self, objective: Objective[Loss, Effects], mesh: Mesh
                ) -> tuple[np.ndarray, np.ndarray] | None:
        """The sums' loss and whether it has support, unchecked, reduced where the sums are (`reduction`)
        and read home on every rank; None where nothing was summed, the rank taking part in the read home
        all the same, as its peers that summed some do (row 19918: a rank that summed none of a depth one
        peer reported alone skipped the round that peer entered)."""
        return collective_host(self.reduction(objective, mesh), phase="validation loss")

    def reduction(self, objective: Objective[Loss, Effects], mesh: Mesh):
        """The sums reduced on the devices of `mesh` that hold them (`Objective.reduce_loss`), traced under
        that mesh as the batches' scoring is, so its program is one whatever devices it is lowered for
        (`warmed_ahead`), its shapes where the sums are shapes; None where nothing was summed."""
        if self._total is None:
            return None
        with jax.set_mesh(mesh):
            return objective.program('reduction', objective.reduce_loss)(self._total)


@program
def _summed(total, statistics):
    """Two batches' loss statistics summed, leaf by leaf (`_LossSums`)."""
    return jax.tree.map(operator.add, total, statistics)


class _Accumulators:
    """Each metric's running accumulator over the batches scored so far.

    A metric owns its accumulator type; the pass only carries one per metric
    and hands it back to the same metric to merge and finalize.
    """

    def __init__(self) -> None:
        self._held: dict[str, Any] = {}

    def add[S](self, metric: Metric[S], contribution: S) -> None:
        held = self._held.get(metric.name)
        self._held[metric.name] = contribution if held is None else metric.merge(held, contribution)

    def finalize[S](self, metric: Metric[S]) -> float | None:
        """`metric`'s value over what it accumulated; None where it accumulated nothing, a pass reported
        without artifacts (its loss alone, `dew.objectives.passes.PassReports`)."""
        held = self._held.get(metric.name)
        return None if held is None else float(metric.finalize(held))


type _PassTotals = dict[int, tuple[_Accumulators, _LossSums]]
"""A split's metrics and loss sums of each pass by its depth (`PassReports.by_depth`)."""


def _agreed_depths(passes: _PassTotals) -> list[int]:
    """The depths every process finalizes, in order: each process's own (`from_every_process`), so a depth
    one process's reports alone named (a host `evaluate`'s diagnostic of its own rows) meets its peers at the
    same agreements, finalized of nothing where a process scored none of it (row 19827: each process walked
    its own depths into the finalizing agreements)."""
    return sorted({depth for depths in from_every_process(sorted(passes)) for depth in depths})


def _agree_configuration(
    metrics: Sequence[Metric], batches, split: str, *, loss: bool = False, training: bool = False,
    warm: bool = False,
) -> None:
    """Check this rank's evaluation settings, then agree they match root's.

    Ranks that disagree about the split, the metrics, whether there is a
    validation stream or whether the pass warms would walk different phases
    below, and hang at a collective one of them never reaches.
    """
    def checked() -> list[bool | str | list[list[str]]]:
        names = [metric.name for metric in metrics]
        if len(names) != len(set(names)):
            raise ValueError("evaluation metric names must be unique")
        if not split or "/" in split:
            raise ValueError("evaluation split must be a nonempty name without '/'")
        if any("/" in name for name in names):
            raise ValueError(f"evaluation metric names hold no '/', which a score's name puts after its "
                             f"split's: {names}")
        # Each metric's name and the module and qualified name of the artifact it reads.
        return [batches is not None, split,
                [[metric.name, metric.reads.__module__, metric.reads.__qualname__] for metric in metrics]]

    agreed_same("validation availability, split, ordered metric names and types, loss and warming",
                lambda: [checked(), loss, training, warm])


def _event(key: jax.Array, step: int | jax.Array, schedule_step: int | jax.Array | np.ndarray | None,
           averaged: Variables | None, training: Mapping[str, jax.Array] | None = None,
           updates: int | jax.Array | None = None) -> tuple[int, Step, tuple[int, ...], dict[str, float]]:
    """Draw the event's clocks and RNG, and the identity every rank reports.

    The clocks come home through a collective and every rank takes root's,
    so a rank whose own step differs uses root's step and schedule step. The
    key folds in 'EVAL' and that step, so an evaluation never draws what a
    training step at the same clock drew; a rank whose key differs from its
    peers' is refused, by the identity they compare.
    """
    scheduled = step if schedule_step is None else schedule_step
    step_home, schedule_home, updates_home, reports = collective_host(
        (step, scheduled, scheduled if updates is None else updates, dict(training or {})),
        phase="evaluation clocks",
    )

    def root_clocks() -> list | None:
        # Root's clocks as root holds them; a clock root cannot read is refused on every rank.
        schedule = np.asarray(schedule_home)
        return ([int(step_home), schedule.item(), schedule.dtype.name, int(updates_home)]
                if jax.process_index() == 0 else None)

    at, schedule_at, dtype, updates_at = broadcast_from_process_zero(agreed("evaluation clocks", root_clocks))

    def event() -> tuple[Step, jax.Array]:
        context = _context(key, at, jax.device_put(np.asarray(schedule_at, np.dtype(dtype))),
                           jax.device_put(np.asarray(updates_at, np.dtype(dtype))), averaged)
        return context, jax.random.key_data(context.key)

    context, event_data = agreed("evaluation context", event)
    event_words = agreed_same("evaluation key", lambda: [int(word) for word in np.asarray(collective_host(
        event_data, phase="event identity"))])
    return at, context, tuple(event_words), {name: float(value) for name, value in reports.items()}


_EVENT, _SCORE, _PREVIEW = 0x4556414C, 0x53434F52, 0x50524556
"""The words an evaluation's keys fold in ('EVAL', 'SCOR', 'PREV'): its event's, from the run's key and its
step (`_context`), and its scoring's and preview's, from the event's."""


def _context(key: jax.Array, at: int, schedule: jax.Array, committed: jax.Array,
             averaged: Variables | None) -> Step:
    """The step an evaluation at step `at` hands its objective: its key folded from `key` with 'EVAL' and
    `at`, the step its schedules read and the updates committed (`schedule`, `committed`, placed), and the
    averaged weights. An evaluation's model calls train nothing, its metrics, loss and preview alike, so a
    model that reads the run's progress reads its end (`Objective.progress`) whatever the pass reports."""
    return Step(step=schedule, key=_folded(_folded(key, _EVENT), at), ema=averaged, training=False,
                committed=committed)


def _folded(key: jax.Array | jax.ShapeDtypeStruct, word: int) -> jax.Array:
    """`jax.random.fold_in(key, word)`, the host integer placed beside the
    key by name rather than moved there implicitly by the fold: on the key's
    devices, or uncommitted with an uncommitted key. Folded by a program of
    Dew's (`_fold`), as every program a run runs is, so one compiled ahead
    runs in its place (`dew.nn.kernels.options.taking`); a key's shape, as
    a pass compiled ahead holds it (`warmed_ahead`), folds over the word's."""
    if isinstance(key, jax.ShapeDtypeStruct):
        return _fold(key, jax.ShapeDtypeStruct((), np.uint32, sharding=key.sharding))
    return _fold(key, jax.device_put(np.uint32(word), key.sharding if key.committed else None))


@program
def _fold(key: jax.Array, word: jax.Array) -> jax.Array:
    return jax.random.fold_in(key, word)


def _score_split(objective: Objective[Loss, Effects], variables: Variables, batches,
                 context: Step, mesh: Mesh | None, *, metrics: Sequence[Metric],
                 split: str, root: bool, preview_enabled: bool,
                 score_key: jax.Array, preview_key: jax.Array, loss: bool = False,
                 warm: bool = False, written: Path | None = None, kept: bool = False, alike: bool = False,
                 microbatch: int | None = None
                 ) -> tuple[dict[str, float], tuple[Artifact, ...], int, int, float | None]:
    """Walk local batches under rank agreement, each a training microbatch at a time (`microbatch`,
    `_Microbatches`). Count each data share once, and merge per-pass metrics and real artifacts on rank
    zero. A warmed pass builds its loss reductions without finalizing scores. A pooled pass compiles each
    new signature before first dispatch."""
    summaries = _Accumulators()
    loss_sums = _LossSums()
    # Each pass's metrics and loss by its depth, where the objective reports its passes.
    passes: _PassTotals = {}
    scores: dict[str, float] = {}
    previews: tuple[Artifact, ...] = ()
    last = None
    scored = records = 0
    # The tokens the batches' loss scored and those they computed, on the host, for a split the loss
    # scores, whose batches hold what it reads; None where undeclared.
    tokens: list[int] | None = [0, 0] if objective.counts_tokens and loss else None
    seen: set = set()
    compiled: set = set()
    first = None
    def partition() -> DataPartition:
        nonlocal mesh
        mesh = MeshSpec().build() if mesh is None else mesh
        return DataPartition.of(mesh)

    with _validation_read(batches, partition, "iterator construction", microbatches(microbatch)) as iterator:
        assert mesh is not None
        # A pass that writes its scoring artifacts evaluates its batches, whatever metrics it scores.
        evaluating = bool(metrics) or kept
        # A scoring an objective's own `evaluate` runs, which may read its programs' results on the host,
        # compiles where the pass runs it.
        alike = alike and (evaluating or loss) and objective._reports_by_program(loss=loss,
                                                                                 evaluate=evaluating)
        while True:
            held, available = _next_batch(iterator, scored)
            if not available:
                break
            held, last, batch = _covered(mesh, held, last, scored, objective.inputs)
            _admitted(objective, batch, seen)
            if not scored:
                _metrics_read(metrics, batch, split)
            def counted(held=held, batch=batch, tokens=tokens) -> tuple[int, list[int] | None, Batch | None]:
                # This rank's own real rows and tokens, counted on the host (the objective's hooks), and the
                # shapes its programs compile over: the pool's count is summed once after the split.
                device = shapes_of(split_fields(batch)[0]) if alike else None
                return int(np.sum(held[VALID_ROWS])), _counted_tokens(objective, held, tokens), device

            real, tokens, device = agreed(f"batch {scored} counted", counted)
            records += real
            produced = None
            if device is not None:
                signature = batch_signature(device)
                if scored == 1 or signature not in compiled:
                    compiled.add(signature)
                    # Retain the first report's shapes just until we have an actual second batch.
                    prepare = functools.partial(_compile_scores, objective, variables, (device,), context,
                                                mesh, loss, evaluating, score_key, prior=first, start=scored,
                                                metrics=metrics)
                    built = admitting(mesh, f"{split} evaluation's programs compiled at batch {scored}",
                                       prepare)
                    first = built if not scored else None
            if evaluating or loss:
                # The objective scores under the mesh, as the step trains
                # under it: the model's placements and its sequence and stage
                # splits read it. A preview decodes, which neither split does.
                with jax.set_mesh(mesh):
                    produced = _scored_batch(objective, variables, batch, context, scored, loss=loss,
                                             evaluate=evaluating, score_key=score_key, loss_sums=loss_sums,
                                             passes=passes)
                    if evaluating:
                        produced = _merged(produced, batch, held, scored, mesh=mesh, metrics=metrics,
                                           written=written, summaries=summaries, root=root, passes=passes)
            if scored == 0 and preview_enabled:
                previews = _previewed(objective, variables, batch, context, preview_key=preview_key,
                                      scored=produced, root=root)
            produced = batch = held = None
            scored += 1
            if (not metrics and not loss and not kept) or (warm and scored == WARM_BATCHES):
                break
        # Processes on one data share (a replicated stage or sequence axis)
        # read the same rows, so the pool counts each share once.
        # Each share's records and tokens (-1 where its rows declare none), counted once a share.
        shares = from_every_process([int(DataPartition.of(mesh).index), int(records),
                                     *([-1, -1] if tokens is None else tokens)])
        pooled = {index: counts for index, *counts in shares}.values()
        records = sum(counts[0] for counts in pooled)
        tokens = None if any(counts[1] < 0 for counts in pooled) else [
            sum(counts[1] for counts in pooled), sum(counts[2] for counts in pooled)]
        if scored and warm:
            # The reduction compiles here; a part of the split's loss is no score to check. Each depth any
            # process reported, as the scores read them: every rank enters each read home (`reduced`).
            depths = _agreed_depths(passes)
            for sums in (loss_sums, *(passes.get(depth, (None, _LossSums()))[1] for depth in depths)):
                sums.reduced(objective, mesh)
        elif scored:
            scores = _finalized(metrics, summaries, split=split, root=root)
            loss_value = loss_sums.value(objective, mesh)
            if loss_value is not None and f'{split}/loss' not in scores:
                scores[f'{split}/loss'] = loss_value
            for depth in _agreed_depths(passes):
                held, sums = passes.get(depth, (_Accumulators(), _LossSums()))
                named = f"{split}/pass_{depth}"
                scores.update(_finalized(metrics, held, split=named, root=root))
                pass_loss = sums.value(objective, mesh)
                if pass_loss is not None:
                    scores[f"{named}/loss"] = pass_loss
    share = None if tokens is None or not tokens[1] else tokens[0] / tokens[1]
    return scores, previews, scored, records, share


def _counted_tokens(objective: Objective[Loss, Effects], held: Batch, tokens: list[int] | None
                    ) -> list[int] | None:
    """`tokens`, the split's scored and computed tokens so far, with `held`'s: its real rows' scored
    tokens (`Objective.scored_tokens`) and every row's computed ones (`Objective.row_tokens`, from its
    shape); None from the first batch whose rows declare none."""
    per_row = None if tokens is None else objective.row_tokens(held)
    if tokens is None or per_row is None:
        return None
    real = np.asarray(held[VALID_ROWS]).reshape(-1) > 0
    scored = np.asarray(objective.scored_tokens(held), np.int64).reshape(-1)
    return [tokens[0] + int(np.sum(np.where(real, scored, 0))), tokens[1] + rows_of(held) * per_row]


def _admitted(objective: Objective[Loss, Effects], batch: Batch, seen: set) -> None:
    """Check a batch of a shape the split has not shown (`seen`) against what the objective declares
    (`InputSpec.check`), as a training step checks its own (`Trainer.fit`)."""
    inputs = objective.inputs
    device, _ = split_fields(batch)
    signature = batch_signature(device)
    if inputs is None or signature in seen:
        return
    seen.add(signature)
    # A split may carry fewer fields than training, as an objective that scores from prompts reads.
    agreed("validation input declaration", lambda: inputs.check(device, whole=False))


def _named_fields(metrics: Sequence[Metric]) -> list[tuple[str, str]]:
    """Each batch field a metric of `metrics` reads beside its artifact (`_declared_fields`), by the
    metric's name."""
    return [(metric.name, field) for metric in metrics for field in _declared_fields(metric)]


@runtime_checkable
class _MetricPrograms(Protocol):
    @property
    def reads(self) -> type: ...

    def metric_programs(self, artifact, device) -> None: ...


@runtime_checkable
class _ReadsFields(Protocol):
    @property
    def fields(self) -> Sequence[str]: ...


def _declared_fields(metric: Metric) -> tuple[str, ...]:
    return tuple(metric.fields) if isinstance(metric, _ReadsFields) else ()


def _metrics_read(metrics: Sequence[Metric], batch: Batch, split: str) -> None:
    """Refuse a split's first `batch` where it holds no field a metric scoring it names (`_named_fields`),
    a host field among them (the captions a CLIP score compares), on every process at once (row 9063)."""
    missing = [(name, field) for name, field in _named_fields(metrics) if field not in batch]

    def refused() -> None:
        if missing:
            named = ", ".join(f"{name} reads {field!r}" for name, field in missing)
            raise ValueError(f"the {split} split's batches hold no field its metrics read: {named}; keep it "
                             "in the split's records (a caption, EncodeCaptions(keep=...))")

    agreed(f"{split} metric fields", refused)


def admit_split(objective: Objective[Loss, Effects], batches: Reader | Episodes, mesh: Mesh,
                split: str, metrics: Sequence[Metric] = (), *, warming: bool = False) -> list[Batch]:
    """Validate the first batch. Keep only the shape prefix the equivalent offline pass reads."""
    shapes = []
    if episodic(batches) or not (warming or objective.inputs is not None or _named_fields(metrics)):
        return shapes
    opened = _validation_read(batches, lambda: DataPartition.of(mesh), f"{split} iterator construction")
    with opened as iterator:
        seen: set = set()
        for index, batch in enumerate(_agreed_prefix(iterator, mesh, objective.inputs,
                                                     WARM_BATCHES if warming else 1)):
            _admitted(objective, batch, seen)
            if not index:
                _metrics_read(metrics, batch, split)
            if warming:
                shapes.append(split_fields(batch)[0])
    return shapes


WARM_BATCHES = 2
"""The batches a warming pass scores (`Evaluation.run`'s `warm`): the first,
then a later one, which the accumulators pool into it."""


def warmed_ahead(objective: Objective[Loss, Effects], variables: Variables, batches: Split | Dataset | None,
                 mesh: Mesh, *, key: jax.Array, schedule: jax.Array,
                 averaged: Variables | None, metrics: Sequence[Metric], loss: bool,
                 kept: bool = False, admitted: list[Batch] | None = None,
                 microbatch: int | None = None, preview: bool = False) -> None:
    """Collect the scoring and reduction programs over the first batches, matching the live warm pass: each
    a training microbatch at a time (`microbatch`, `_Microbatches`), its admitted shapes cut alike
    (`_microbatch_shapes`); with `preview`, the programs the first batch's preview runs (a text preview's
    sampling, `Objective.preview_programs` over the shapes, `collecting`), as the first evaluation runs
    them beside that batch's scores (`_previewed`). Episodic and host-read objectives run only when their
    inputs are available."""
    context = _context(key, 0, schedule, schedule, averaged)
    evaluating = bool(metrics) or kept
    scoring = (evaluating or loss) and objective._reports_by_program(loss=loss, evaluate=evaluating)
    if batches is None or episodic(batches) or not (scoring or preview):
        return
    if isinstance(batches, Dataset):
        from dew.data.compile import held
        batches = held(batches, objective=objective.data())
    def prepare(shapes):
        if scoring:
            _compile_scores(objective, variables, shapes, context, mesh, loss, evaluating,
                            _folded(context.key, _SCORE), metrics=metrics)
        if preview and shapes:
            # Outside the mesh, as `_previewed` asks it: a preview decodes, which no split of the mesh does.
            # Its programs over the shapes alone (`Objective.preview_programs`), never the public `preview`,
            # which a live batch's values reach (row 19796).
            previewing = replace(context, key=_folded(context.key, _PREVIEW))
            objective.preview_programs(variables, shapes[0], previewing, scored=evaluating or loss)

    if admitted is not None:
        prepare(_microbatch_shapes(admitted, microbatch)[:WARM_BATCHES])
        return
    with _validation_read(batches, lambda: DataPartition.of(mesh), "warm iterator construction") as read:
        # Read before any program's agreement, each batch under the pool's (row 17463's review: a rank whose
        # read ended or failed met its close's agreement where a peer met a batch's), for its shapes alone,
        # as admission keeps them: no value read (`inputs` None, which admission and live scoring check), its
        # microbatches cut as shapes, never its arrays, and no batch read past the one whose cuts complete
        # the warm (every rank's batch the same rows, agreed in its cover's round, so every rank stops at
        # the same one).
        cut = (part for batch in _agreed_prefix(read, mesh, None, WARM_BATCHES)
               for part in _microbatch_shapes([split_fields(batch)[0]], microbatch))
        prepare(list(itertools.islice(cut, WARM_BATCHES)))


@contextlib.contextmanager
def _validation_read(batches, share: Callable[[], DataPartition], phase: str,
                     view: Callable[[Iterator[Batch], DataPartition], Iterator[Batch]] | None = None
                     ) -> Iterator[Iterator[Batch]]:
    """A validation split's read (`batches`) on this rank's share (`share`): the read opened and its iterator
    taken under one agreement (`phase`), so a rank whose opening fails fails every rank's there, seen as the
    caller reads it (`view`: a training microbatch at a time, `microbatches`; the iterator itself where none),
    and closed on every exit, every rank meeting its close's agreement (`_close_source`, through `exited`):
    what was opened, the read where its iterator never was. The one scope of each validation read (scoring,
    admission, a warm compiled ahead; row 17463: each opened its own, a warm's outside its cleanup)."""
    source = iterator = None

    def opened() -> None:
        # Each name bound as it is built, so a failure part way leaves the close what to close.
        nonlocal source, iterator
        partition = share()
        source = batches(partition)
        iterator = iter(source)
        if view is not None:
            iterator = view(iterator, partition)

    with exited(lambda failed: _close_source(iterator if iterator is not None else source, failed)):
        agreed(phase, opened)
        assert iterator is not None
        yield iterator


def microbatches(microbatch: int | None) -> Callable[[Iterator[Batch], DataPartition], Iterator[Batch]]:
    """A validation read's view, a training microbatch (`microbatch`) at a time on a share
    (`_Microbatches`)."""
    return lambda batches, partition: _Microbatches(batches, _local_rows(microbatch, partition))


class _Microbatches:
    """A split's batches (`batches`) read as a training step reads its own, `rows` at a time (its
    microbatch's rows on this data share, `_local_rows`): a batch of more rows cut along them, its last part
    filled out to that shape with its own last row again marked no record (`VALID_ROWS` False), so the split
    scores in the per-device shape, programs and memory the step trains in, each of its records once and its
    metrics and loss over its real rows alone; a batch of no more rows, whole. Its loss statistics add across
    the parts as a step's microbatches' do (`Objective.loss`): a mean over rows (`Ratio`) is the whole
    batch's, a unit-mass scalar a term a part. Closed, it closes its batches."""

    def __init__(self, batches: Iterator[Batch], rows: int | None) -> None:
        self.batches, self.rows = batches, rows
        self.pending: collections.deque[Batch] = collections.deque()

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        if not self.pending:
            self.pending.extend(_cut_rows(next(self.batches), self.rows))
        return self.pending.popleft()

    def close(self) -> None:
        closed(self.batches)


def _cut_rows(batch: Batch, rows: int | None) -> list[Batch]:
    """`batch` cut into parts of `rows` rows (`_Microbatches`), whole where it holds no more."""
    total = rows_of(batch)
    if rows is None or total <= rows:
        return [batch]
    real = np.asarray(_validated(batch)[VALID_ROWS], bool)
    parts = []
    for start in range(0, total, rows):
        taken = np.arange(start, start + rows)
        held = np.minimum(taken, total - 1)
        parts.append({**take_batch(batch, held), VALID_ROWS: real[held] & (taken < total)})
    return parts


def _local_rows(microbatch: int | None, partition: DataPartition) -> int | None:
    """A training microbatch's rows (`microbatch`, over every data share) on this one (`partition`)."""
    return None if microbatch is None else microbatch // partition.count


def _microbatch_shapes(batches: list[Batch], rows: int | None) -> list[Batch]:
    """The admitted batches' shapes (`admit_split`, each over every data share) as `_Microbatches` cuts their
    batches, `rows` rows over every share: each field of a batch's rows (`row_field`) held at `rows` rows,
    placed as it was, and as many of each as its batch is cut into."""
    if rows is None:
        return batches

    def cut(batch: Batch) -> list[Batch]:
        total = rows_of(batch)
        if total <= rows:
            return [batch]
        part = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct((rows, *leaf.shape[1:]), leaf.dtype,
                                                              sharding=leaf.sharding)
                            if row_field(leaf, total) else leaf, batch)
        return [part] * -(-total // rows)

    return [part for batch in batches for part in cut(batch)]


def _answering(mesh: Mesh) -> None:
    """Every device of `mesh` sums a word of its own with the others' and the sum is read back: what a
    device whose context a failure broke, or a broken collective between them, cannot do. Its program is
    admitted to the pool's communicators before it runs (`admitting`), as every evaluation's is."""
    import jax.numpy as jnp

    placed, summed = NamedSharding(mesh, P(mesh.axis_names)), program(jnp.sum)
    admitting(mesh, "devices answering past a failed evaluation", lambda: summed.executable(
        jax.ShapeDtypeStruct((mesh.size,), np.float32, sharding=placed)))

    def answered() -> None:
        words = np.ones(mesh.size, np.float32)
        if (total := float(summed(jax.make_array_from_callback(words.shape, placed, words.__getitem__)))
                != mesh.size):
            raise RuntimeError(f"the mesh's {mesh.size} devices summed their words to {total}")

    agreed("devices answered past a failed evaluation", answered)


def _compile_scores(objective, variables, batches, context, mesh, loss, evaluate, key, *,
                    prior=None, start=0, metrics=()):
    """Extend the shape-only warm pass, including the sum only when a second batch exists."""
    totals, passes = (_LossSums(), {}) if prior is None else prior
    local = [metric for metric in metrics if isinstance(metric, _MetricPrograms)]

    def scoring_rules(produced):
        if jax.process_index() == 0:
            from dew._devices import deviceless

            target = mesh.devices.flat[0]
            device = target if deviceless(target) else jax.local_devices()[0]
            for metric in local:
                metric.metric_programs(_pick(_artifacts(produced), metric.reads), device)

    with jax.set_mesh(mesh):
        for index, batch in enumerate(batches, start=start):
            produced = _scored_batch(objective, variables, batch, context, index, loss=loss,
                                     evaluate=evaluate, score_key=key, loss_sums=totals, passes=passes)
            if local:
                agreed("preparing validation metrics", lambda produced=produced: scoring_rules(produced))
        if start < WARM_BATCHES:
            for sums in (totals, *(held for _, held in passes.values())):
                sums.reduction(objective, mesh)
    return totals, passes


def admitting[T](mesh: Mesh, phase: str, prepare: Callable[[], T]) -> T:
    """`prepare()`'s programs compiled over the shapes it hands them (`collecting`), each admitted to a pool's
    communicators, any compilation or admission failure shared before running a collective."""
    from dew.communicators import admit_pool_program

    def admit():
        with collecting() as programs:
            prepared = prepare()
        if jax.process_count() > 1:
            for executable in programs.live.values():
                admit_pool_program(executable, mesh)

        return prepared

    return agreed(phase, admit)


def _next_batch(iterator: Iterator, index: int) -> tuple[Batch | None, int]:
    """Read one batch, and agree how many ranks still had one to read.

    The count is how many ranks hold a batch, so every rank ends the
    coordinated prefix at the same batch.
    """
    error = None
    batch = None
    try:
        # A drained iterator is the end of the split, which the phase below
        # agrees on; anything else is a failure.
        with contextlib.suppress(StopIteration):
            batch = next(iterator)
    except BaseException as failure:
        error = failure
    available = agree_process_phase(
        error, phase=f"iterator next batch {index}", available=batch is not None)
    return batch, available


def _agreed_prefix(iterator: Iterator[Batch], mesh: Mesh, inputs: InputSpec | None, count: int
                   ) -> Iterator[Batch]:
    """Up to `count` batches of a validation read's `iterator`, placed abstract (`placed_abstract`), each read
    and covered under the pool's agreements as live scoring reads them (`_next_batch`, `_covered`), ending on
    every rank where every rank's read has: an admission's, its values bounded by `inputs`, and a warm's
    compiled ahead, which reads no value (`inputs` None)."""
    last = None
    for index in range(count):
        held, available = _next_batch(iterator, index)
        if not available:
            return
        held, last, batch = _covered(mesh, held, last, index, inputs, abstract=True)
        yield batch


def _covered(mesh: Mesh, batch: Batch | None, last: Batch | None, index: int,
             inputs: InputSpec | None, *, abstract: bool = False) -> tuple[Batch, Batch | None, Batch]:
    """Check token bounds before placement. Cover a drained rank with a copy marked as all
    repeats, and agree any error before scoring it. A pass that scores its batches' signatures alone
    (`abstract`: an admission's, a warm's) places them abstract (`placed_abstract`) and keeps a drained
    rank's replay as shapes, bringing no device array to the host (row 17463's review)."""
    place = placed_abstract if abstract else shard_batch

    def retained(leaf: jax.Array) -> jax.Array | jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) if abstract else jax.device_get(leaf)

    def cover() -> tuple[Batch, Batch | None, Batch]:
        if batch is not None:
            if inputs is not None:
                inputs.bounded(batch)
            held = _validated(batch)
            # Only a drained rank needs to replay a previous share. Retain the host rows,
            # never a placed copy. A reader can also yield process-local device arrays.
            kept = None if jax.process_count() == 1 else jax.tree.map(
                lambda x: retained(x) if isinstance(x, jax.Array) else x, held)
        elif last is None:
            raise ValueError(
                f"process {jax.process_index()}'s reader yields no batch while a peer's yields one; "
                "Dew's readers give an empty share one batch whose rows are all repeats "
                "(`VALID_ROWS` False), and a reader of your own has to as well")
        else:
            held, kept = {**last, VALID_ROWS: np.zeros(rows_of(last), bool)}, last
        return held, kept, place(mesh, held)

    # Each rank's rows said in the cover's own round: an abstract pass's signatures are its share's rows
    # placed (`placed_abstract`), which every rank's has to be alike before any cuts or scores them (row
    # 17463's review: a rank of a shorter share cut fewer microbatches and went on alone).
    covered, rows = agreed_values(f"batch cover and placement {index}", cover,
                                  lambda covered: rows_of(covered[0]))
    if abstract and len(set(rows)) > 1:
        raise ValueError(f"the validation shares' batch {index} holds {rows} rows, process by process: each "
                         "process's share of a batch holds as many rows (Dew's readers fill a short one with "
                         "repeats, `VALID_ROWS` False), and a reader of your own has to as well")
    return covered


def _validated(batch: Batch) -> Batch:
    """`batch` carrying `VALID_ROWS`, every row real where the reader marked none."""
    return batch if VALID_ROWS in batch else {**batch, VALID_ROWS: np.ones(rows_of(batch), bool)}


def _cut(leaf, keep: np.ndarray):
    """`leaf` without the rows `keep` marks as repeats, when its leading axis
    is the batch's rows: an array, a per-row tuple of captions or texts, or a
    per-row list of opaque records (`dew.data.dataset.take_rows`)."""
    if not row_field(leaf, keep.size):
        return leaf
    return take_rows(leaf if isinstance(leaf, list | tuple) else np.asarray(leaf), np.flatnonzero(keep))


def _real_artifact[A: Artifact](artifact: A, keep: np.ndarray) -> A:
    """`artifact` with every per-row field cut to the real rows; one whose metrics read their rows through
    a mask of its own (`FixedRows`) keeps its batch's fixed shape with that mask cleared on its padding
    rows, so a metric reads every batch of a split, a short tail among
    them, in one shape."""
    if isinstance(artifact, FixedRows):
        return artifact.unscored(~keep)
    return dataclasses.replace(artifact, **{field.name: _cut(getattr(artifact, field.name), keep)
                                            for field in dataclasses.fields(artifact)})


def _real_batch(batch: Batch, keep: np.ndarray) -> Batch:
    """`batch` cut to the real rows, without `VALID_ROWS`: a column of opaque records, a list, is
    cut as one column, as `dew.data.dataset.take_batch` selects its rows."""
    return jax.tree.map(lambda leaf: _cut(leaf, keep),
                        {name: leaf for name, leaf in batch.items() if name != VALID_ROWS},
                        is_leaf=lambda leaf: isinstance(leaf, list))


def _scored_batch(objective: Objective[Loss, Effects], variables: Variables, batch: Batch, context: Step,
                  index: int, *, loss: bool, evaluate: bool, score_key: jax.Array, loss_sums: _LossSums,
                  passes: _PassTotals):
    """What the objective produces of one placed batch, its scoring dispatched under one agreement
    (`_dispatched`), with its loss statistics added to `loss_sums` and each of its passes' to that depth's
    (`passes`, a depth's made at the first batch that reports it, whose reports may name depths another's
    does not, row 19814): `_score_split`'s batch before its metrics merge it, and a pool's compiled alike
    before it runs (`_compile_scores`)."""
    statistics, produced = agreed(f"scoring batch {index}", lambda: _dispatched(
        objective, variables, batch, context, index, loss=loss, evaluate=evaluate, score_key=score_key))
    loss_sums.add(statistics)
    for depth, (pass_statistics, _) in _pass_reports(produced).items():
        passes.setdefault(depth, (_Accumulators(), _LossSums()))[1].add(pass_statistics)
    return produced


def _dispatched(objective: Objective[Loss, Effects], variables: Variables, batch: Batch, context: Step,
                index: int, *, loss: bool, evaluate: bool, score_key: jax.Array):
    """One batch's device work, dispatched under one key: the validation-loss
    statistics where `loss`, and what the objective produces where `evaluate`."""
    keyed = replace(context, key=_folded(score_key, index))
    # The objective's programs take what a device holds; the metrics read the rest (`_merged`).
    device, _ = split_fields(batch)
    return objective._validation_report(variables, device, keyed, loss=loss, evaluate=evaluate)


def _model_output(produced):
    """An objective's report without its passes' (`PassReports`): what it scored of its model's output."""
    if not isinstance(produced, tuple):
        return produced
    kept = tuple(artifact for artifact in produced if not isinstance(artifact, PassReports))
    return kept[0] if len(kept) == 1 else kept


def _as_placed(leaf) -> np.ndarray:
    """`leaf` as placing it and reading it back gives it: in JAX's canonical
    dtype, where float64 is float32 unless x64 is on."""
    host = np.asarray(jax.device_get(leaf))
    return host.astype(jax.dtypes.canonicalize_dtype(host.dtype), copy=False)


def _pass_reports(produced) -> dict[int, tuple[Ratio | Weighted | None, Artifacts | None]]:
    """Each pass's `(loss statistics, artifacts)` an objective's report holds by its depth
    (`PassReports.by_depth`), none where it reports its model's output alone."""
    found = next((artifact for artifact in _artifacts(produced) if isinstance(artifact, PassReports)), None)
    return {} if found is None else found.by_depth


def _merged(produced, batch: Batch, held: Batch, index: int, *, mesh: Mesh, metrics: Sequence[Metric],
            summaries: _Accumulators, root: bool, written: Path | None = None,
            passes: _PassTotals):
    """Gather real scores and metric fields on rank zero, optionally persist the artifacts,
    then add this batch to the overall totals and each pass's own totals."""
    if all(leaf.is_fully_addressable for leaf in jax.tree.leaves(batch) if isinstance(leaf, jax.Array)):
        produced = collective_host(produced, phase=f"scoring batch {index}")
        device, host = split_fields(held)
        home = with_host(jax.tree.map(_as_placed, device), host)
    else:
        device, host = split_fields(batch)
        if host:
            rows = rows_of(held)
            produced, home, origins = collective_host(
                (produced, device, row_origins(mesh, rows)), phase=f"scoring batch {index}")
            home = with_host(home, shared_host_fields(mesh, host, np.asarray(origins), rows))
        else:
            produced, home = collective_host((produced, device), phase=f"scoring batch {index}")

    reported = _pass_reports(produced)
    produced = _model_output(produced)

    def merge() -> None:
        if not root:
            return
        # The metrics read the real rows alone, so a repeat filling out the
        # split's last batch scores nothing.
        keep = np.asarray(home[VALID_ROWS], bool)
        artifacts = tuple(_real_artifact(artifact, keep) for artifact in _artifacts(produced))
        real = _real_batch(home, keep)
        for metric in metrics:
            summaries.add(metric, metric(_pick(artifacts, metric.reads), real))
        for depth, (_, pass_artifacts) in reported.items():
            if pass_artifacts is None:
                continue
            cut = tuple(_real_artifact(artifact, keep) for artifact in _artifacts(pass_artifacts))
            for metric in metrics:
                passes[depth][0].add(metric, metric(_pick(cut, metric.reads), real))
        if written is not None:
            # Every batch's scoring artifacts, its real rows alone, for pooling a pass offline.
            written.parent.mkdir(parents=True, exist_ok=True)
            for at, artifact in enumerate(artifacts):
                suffix = f"-{at}" if len(artifacts) > 1 else ""
                write_artifact(artifact, written.with_name(f"{written.name}-{index:05d}{suffix}"))

    agreed(f"metrics batch {index}", merge)
    return produced


def _previewed(objective: Objective[Loss, Effects], variables: Variables, batch: Batch,
               context: Step, *, preview_key: jax.Array, scored,
               root: bool) -> tuple[Artifact, ...]:
    """Ask the objective for one preview of the first batch, hosted on root.

    Every rank takes part in the generation agreement and the transfer that
    brings the artifacts home; only root keeps them.
    """
    produced = agreed("preview generation/decoding", lambda: objective.preview(
        variables, batch, replace(context, key=preview_key), scored=scored))
    produced = collective_host(produced, phase="preview artifacts", held_by="first")
    return _artifacts(produced) if root else ()


def _finalized(metrics: Sequence[Metric], summaries: _Accumulators, *,
               split: str, root: bool) -> dict[str, float]:
    """Reduce each metric's accumulator to one number, agreeing per metric.

    Only root holds accumulators, so its peers reach each agreement with
    nothing to reduce; a failure on root stops them here.
    """
    scores: dict[str, float] = {}
    for metric in metrics:
        def finalize(metric=metric) -> None:
            if root and (value := summaries.finalize(metric)) is not None:
                scores[f"{split}/{metric.name}"] = value

        agreed(f"finalizing metric {metric.name}", finalize)
    return scores


def _close_source(held, primary: BaseException | None) -> None:
    """Close the validation iterator, agreeing its outcome on every rank.

    A cleanup failure on top of a failing pass (`primary`, the pass's own
    failure, handed over by its caller, never an exception an enclosing
    handler holds) becomes a note on that failure: the pass's own error is
    the one worth raising. A fatal cleanup failure (an interrupt) on top of a
    recoverable one is the one raised instead, the pass's noted on it. Every
    rank meets one agreement here, whatever it met (`agreed_outcome`, every
    failure fatal): its word its close's failure, or its pass's own where that
    is fatal, so a fatal failure on any rank ends the pass on every rank, an
    interrupt of its read or of its close a peer's as a `PeerCancelled` naming
    it, never an `Exception` a caller goes on past (`Evaluation.run`,
    `Evaluator.survived`; row 17461: a `PeerFailure`); no rank chooses by the
    class of what it met alone whether to meet its peers (row 17357: the peers
    went on; its review: a rank whose read was interrupted left the agreement
    its peers entered).
    """
    error = None
    try:
        closed(held)
    except BaseException as failure:
        error = failure
    fatal = primary is not None and not isinstance(primary, Exception)
    if primary is not None and error is not None:
        if isinstance(error, Exception) or fatal:
            primary.add_note(f"Validation iterator cleanup failed: {error!r}")
            error = None
        else:
            error.add_note(f"Closing the validation iterator after the pass failed: {primary!r}")
    agreed_outcome(primary if fatal else error, phase="iterator cleanup", survives=False)


class MetricScores[Statistics, Additions](Mapping):
    """A fit's scores keyed by the metric objects, objective scalars and
    `(split, metric)` pairs that `best=` and `stop=` name, or by recorded name.
    Each is resolved against what the fit declares (`declared`, each split's
    metrics and loss, and the objective's training scalars): a declared score
    this evaluation did not record, as a split evaluated on a cadence of its
    own, reads as NaN, which ranks nothing; one the fit does not declare, or a
    metric `fit` was not given, raises."""

    def __init__(
        self,
        declared: Mapping[str, Sequence[Declared]],
        scores: Mapping[str, float],
        objective: Objective[Statistics, Additions],
    ):
        self.objective = objective
        self.declared = declared
        self.training = {f"train/{name}": objective.scalars[name] for name in ('loss', *objective.shown)}
        every = {id(metric): metric for metrics in declared.values() for metric in metrics}
        self.metrics = (*every.values(), *self.training.values())
        # Each split records its loss beside its metrics; the summaries' namespace records none.
        self.names = {*scores, *self.training,
                      *(f"{split}/loss" for split in declared if split != Summary.SPLIT),
                      *(f"{split}/{metric.name}" for split, metrics in declared.items()
                        for metric in metrics)}
        self.scores = scores

    def __getitem__(self, metric):
        if (
            isinstance(metric, types.MethodType)
            and metric.__name__ == "loss"
            and metric.__self__ is self.objective
        ):
            name = 'train/loss'
        elif isinstance(metric, str):
            name = metric
        else:
            named = metric[1] if isinstance(metric, tuple) and len(metric) == 2 else metric
            if not isinstance(named, TrainingScalar) and not any(known is named for known in self.metrics):
                raise KeyError("the score refers to a metric not passed to fit")
            name = recorded_name(metric, self.names, self.objective)
        if name not in self.names:
            raise KeyError(f"{name!r} is not a score this fit records")
        return self.scores.get(name, float("nan"))

    def __iter__(self):
        # Each score by the key that reads it back (`recorded_name`): a training scalar, its split's own
        # metric (the validation split's alone, another's with its split), else its recorded name, as a
        # split's loss and a summary are.
        for name in self.scores:
            split, _, label = name.rpartition('/')
            metric = next((metric for metric in self.declared.get(split, ())
                           if isinstance(metric, Metric) and metric.name == label), None)
            owned = name if metric is None else metric if split == "val" else (split, metric)
            yield self.training.get(name, owned)

    def __len__(self):
        return len(self.scores)


def schedule_step(state: TrainState, accumulation: int) -> np.ndarray:
    """The step `state`'s schedules read, as training reads it (`Transaction`: a window of window_size
    microbatches is `accumulation` steps), on the host, where an evaluation reads its clocks
    (`Evaluation.run`), in its clock's dtype: no program runs it on the devices."""
    microstep = np.asarray(state.microstep)
    return microstep * microstep.dtype.type(accumulation) // np.asarray(state.window_size)


@dataclass(frozen=True)
class Evaluator[L, E]:
    """The run's suite selection, placement and scoring context. Each call supplies the
    current state and links so a replan warms and scores with the new settings."""

    objective: Objective[L, E]
    layout: Layout
    mesh: Mesh
    state_mesh: Mesh
    microbatches: int
    accumulation: int
    display: TrainingDisplay
    tracker: Tracker | None
    ranks: bool
    microbatch: int | None = None
    """A training step's microbatch, its rows over every data share (the run's batch over its split,
    `Trainer._evaluator`): what each validation batch is scored a part at a time in (`Evaluation.run`); None,
    a batch whole."""
    survives: bool = True
    """Whether the run goes on past one of its evaluation's failure (`survived`), the step unscored, or ends
    there (`TrainerAdvanced(evaluation_faults="raise")`)."""

    def midway(self, run: FitRun, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
               links: Mapping[str, Link], names: Sequence[str] | None, *, examples: int | None
               ) -> tuple[bool, TrainState]:
        """A step's midway evaluation (`evaluation`) into `run` (its evaluation, the suites it scored, its
        seconds): whether it scored, and the run's state back (`apart`). A failure (`Exception`: a device
        refusing a program, the evaluation's memory, a metric, its data), which every process meets alike,
        as each of an evaluation's failures is agreed before its next collective, ends the run where it
        says so (`survives`); else the run trains on once every device of the mesh still answers a
        collective (`_answering`; one that does not ends the run, its failure the cause), the failure said
        whole (its traceback logged, shown, counted to the tracker, `evaluation/failures`, handed to it and to
        the run's end, `EvaluationFailed`) and the step
        unscored: no ranking or stopping reads a score its evaluation did not make (`survived`); its
        seconds, to its failure and past the devices' answer, the run's outside its steps as a scored
        evaluation's are (`FitRun.other`, row 17013). `Evaluation.run` raises as it fails."""
        evaluated, state = self.apart(run, "midway", state, shardings, lambda scoring: self.evaluation(
            plan, scoring, shardings, links, run.training, names, examples=examples))
        if evaluated is None:
            return False, state
        run.evaluation, run.scored = evaluated, frozenset(plan.suites if names is None else names)
        return True, state

    def cooled(self, run: FitRun, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
               links: Mapping[str, Link], *, examples: int | None) -> TrainState:
        """A cooldown branch's evaluation of every suite (`evaluation`'s `cooled`) at the run's step, past
        whose failure the run trains on as past a midway one's (`survived`), the branch unscored; its seconds
        the branch's (`dew.training._cooling.cooled`). The branch's state back (`apart`)."""
        return self.apart(run, "cooldown", state, shardings, lambda scoring: self.evaluation(
            plan, scoring, shardings, links, {}, examples=examples, cooled=True), charged=False)[1]

    def final(self, run: FitRun, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
              links: Mapping[str, Link], missing: Sequence[str], joined: Evaluation | None, *,
              examples: int | None) -> tuple[Evaluation | None, TrainState]:
        """The run's final evaluation of the suites its last step did not score (`missing`), joined to those
        it did (`joined`), into `run` as `midway` takes one; None past its failure (`survived`), the run's
        last step scored only as `joined` scored it. The run's state back (`apart`)."""
        evaluated, state = self.apart(run, "final", state, shardings, lambda scoring: self.evaluation(
            plan, scoring, shardings, links, run.training, missing,
            joined=None if joined is None else joined.scores, examples=examples))
        if evaluated is not None:
            run.evaluation = evaluated
        return evaluated, state

    def apart(self, run: FitRun, phase: Phase, state: TrainState, shardings: Placement[TrainState],
              score: Callable[[TrainState], Evaluation], *, charged: bool = True
              ) -> tuple[Evaluation | None, TrainState]:
        """`score` of the state an evaluation scores (`evicted`), gone on past where it fails (`survived`):
        what it made, None past its failure, and the run's state back, its live weights on its devices again
        however the evaluation ended, wherever it failed, every rank agreeing they are (`rejoined`). Where
        `charged`, the whole span, the
        weights' moves with the scoring, is the run's outside its steps (`FitRun.other`, row 17013; a cooldown
        branch charges its own)."""
        began, hosted, back = time.perf_counter(), [], []

        def rejoin(failed: BaseException | None) -> None:
            back.append(self.rejoined(phase, state, shardings, hosted, failed))
            if charged:
                run.other += time.perf_counter() - began

        with exited(rejoin):
            evaluated = self.survived(run, int(state.step), phase,
                                      lambda: score(self.evicted(state, shardings, hosted)))
        return evaluated, back[0]

    def rejoined(self, phase: Phase, state: TrainState, shardings: Placement[TrainState],
                 hosted: list[Variables], primary: BaseException | None) -> TrainState:
        """`state`'s live weights back on every rank's devices after its `phase` evaluation (`restored`),
        every rank agreeing they are before any trains on: a rank that cannot put them back ends the run on
        every rank, none training past it into a collective it left. Where the evaluation's own failure is
        already ending the run (`primary`, a fatal one every rank agreed, an interrupt, handed over by
        `apart`, never one an enclosing handler holds), every rank still takes part in the agreement, and a
        rollback that fails is noted on that failure, the one the run ends with, as a source's cleanup is
        (`_close_source`)."""
        if not self._evicts(state):
            return state
        try:
            return agreed(f"the {phase} evaluation's live weights restored",
                          lambda: self.restored(state, shardings, hosted))
        except BaseException as failure:
            if primary is None:
                raise
            primary.add_note(f"Putting the live weights back after it failed too: {failure!r}")
            return state

    def evicted(self, state: TrainState, shardings: Placement[TrainState], hosted: list[Variables]
                ) -> TrainState:
        """The state an evaluation scores. Where the layout keeps the average in the host's memory and an
        evaluation scores it (not an objective's frozen reference), the live leaves the average holds are
        copied to the host, the copies kept in `hosted` before any device buffer is freed (the rollback
        `restored` reads, however the evaluation fails from there, on this process or another), their device
        buffers freed, and the average fetched in their place (`with_ema`), the state's average the same
        buffers: the devices hold one copy of those weights, as a step does, not the live and the averaged
        both (row 17030). Else `state` itself."""
        if not self._evicts(state):
            return state
        from dew.batch import merge, select

        live = select(state.variables, self._averaged_leaf(state))

        def moved() -> Variables:
            hosted.append(jax.block_until_ready(jax.device_put(live, shardings.ema)))
            for leaf in jax.tree.leaves(live):
                leaf.delete()
            return fetched(state.ema, shardings.ema)

        averaged = agreed("evaluation weights placed apart", moved)
        return dataclasses.replace(state, variables=merge(state.variables, averaged), ema=averaged)

    def restored(self, state: TrainState, shardings: Placement[TrainState], hosted: list[Variables]
                 ) -> TrainState:
        """`state` with the live leaves `evicted` copied to the host (`hosted`) back on its devices, as
        they were placed; `state` itself where it copied none."""
        if not hosted:
            return state
        from dew.batch import merge, select

        placed = select(shardings.variables, self._averaged_leaf(state))
        return dataclasses.replace(state, variables=merge(state.variables, jax.device_put(hosted[0], placed)))

    def _evicts(self, state: TrainState) -> bool:
        """Whether an evaluation of `state` scores its average with the live leaves it holds off the devices
        (`evicted`): the layout keeps the average in the host's memory and the variables on the devices,
        and the objective scores the average, not its frozen reference."""
        return ("ema" in self.layout.host and "variables" not in self.layout.host and state.ema is not None
                and not self.objective.ema_is_reference)

    @staticmethod
    def _averaged_leaf(state: TrainState) -> Callable[[tuple[str, ...]], bool]:
        """Whether the leaf at a path of `state`'s variables is one its average holds."""
        held = {tuple(key.key for key in path)
                for path, _ in jax.tree_util.tree_flatten_with_path(state.ema)[0]}
        return lambda path: path in held

    def survived[T](self, run: FitRun, step: int, phase: Phase, evaluate: Callable[[], T]) -> T | None:
        """`evaluate`, one of the run's evaluations (`phase`) at `step`: what it returns, or None where it
        failed (`Exception`) and the run goes on past it (`survives`, `_survived`). Every process agrees its
        outcome before any goes on, tagged by the evaluation and its step (`agreed_outcome`): a failure one
        process met past the evaluation's last collective (a metric finishing on the host, its read's cleanup)
        fails it on every process alike, each going on past its own failure or its peer's; a fatal one (an
        interrupt, an exit, or any where the run does not go on past one) is raised on every process, never
        one process training on while another stops or scores."""
        failure: BaseException | None = None
        try:
            evaluated = evaluate()
        except BaseException as raised:
            failure, evaluated = raised, None
        outcome = f"the {phase} evaluation at step {step}"
        if (gone_past := agreed_outcome(failure, phase=outcome, survives=self.survives)) is None:
            return evaluated
        self._survived(gone_past, run, step, phase)
        return None

    def warmed(self, run: FitRun, plan: FitPlan, rung: JSON, state: TrainState,
               shardings: Placement[TrainState], links: Mapping[str, Link],
               batches: Mapping[str, list[Batch]]) -> None:
        """`warm` at `rung`, which the run then holds its warmed suites' programs compiled at
        (`FitRun.scored_compiled`), and
        whose failure (its compile's or admission's, agreed on every process as `admitting`
        agrees it) the run trains past where `survives` says so, as a midway evaluation's (`midway`): kept
        for the run's next wait for its evaluations (`FitRun.wait_for_evaluation`), which says it on every
        process past the devices' answer (`_survived`), the evaluation then compiling its programs itself.
        A warm beside training runs off the loop's thread, which says nothing and runs no collective. It
        measures nothing beside the run's steps (`compiling.picks_read`): a program holding a choice no
        compile measured yet compiles where it first runs, its suites then held compiled at no rung (row
        19705)."""
        from dew.nn.kernels import compiling

        try:
            with compiling.picks_read() as deferred:
                self.warm(plan, state, shardings, links, batches)
            if deferred:
                _log.info("the validation warm leaves %s to compile where they first run: a choice of theirs "
                          "no compile has measured yet", ", ".join(deferred))
            else:
                run.scored_compiled(rung, frozenset(batches))
        except Exception as failure:
            if not self.survives:
                raise
            run.warm_failed = functools.partial(self._survived, failure, run, run.current, "warm")

    def _survived(self, failure: Exception, run: FitRun, step: int, phase: Phase) -> None:
        """A failed evaluation (`phase`'s) the run goes on past, once its devices answer (`_answering`)."""
        try:
            _answering(self.mesh)
        except Exception as gone:
            raise failure from gone
        # Said once, whole: its traceback logged, shown, and handed to the tracker (`EvaluationFailed`) and to
        # the run's end (`FitEnded.evaluations_failed`), so a run missing a score or a preview says why.
        failed = EvaluationFailed.of(phase, step, failure)
        run.evaluation_failures.append(failed)
        _log.error("the %s evaluation at step %d failed; the run goes on, the step unscored\n%s", phase, step,
                   failed.traceback)

        def said() -> None:
            if jax.process_index() != 0:
                return
            self.display.note(f"The {phase} evaluation at step {step} failed ({failed.error}); the run goes "
                              "on, the step unscored", style="bold red")
            if self.tracker is not None:
                self.tracker.log({"evaluation/failures": float(len(run.evaluation_failures))}, step)
                self.tracker.artifact(failed, step)

        agreed(f"failed {phase} evaluation reporting", said)

    def admitted(self, plan: FitPlan) -> dict[str, list[Batch]] | None:
        """Validate each suite before training. Retain only the input shapes for compile-only warming."""
        shapes = agreed_same("validation warmup", lambda: plan.evaluates_midway and self.preparable(plan))
        scheduled = plan.midway_suites() if shapes else ()
        batches = {}
        for split, suite in plan.suites.items():
            batch = admit_split(self.objective, suite.data, self.mesh, split, suite.metrics,
                                warming=scheduled is None or split in scheduled)
            if batch:
                batches[split] = batch
        return batches if shapes else None

    def preparable(self, plan: FitPlan) -> bool:
        """A validation executable can be built over shapes when the objective never reads results
        on the host: its scoring, and a preview's programs beside it (`warmed_ahead`: its sampling over the
        weights' shapes), which the first evaluation that asks for it runs. Episodes and host-staged models
        compile at their first evaluation."""
        return not self.layout.host and all(
            not episodic(suite.data) and self.objective._reports_by_program(
                loss=loss, evaluate=bool(suite.metrics) or plan.keep_scores)
            for _, suite, loss in self.scored(plan, plan.midway_suites()))

    def warm(self, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
             links: Mapping[str, Link], batches: Mapping[str, list[Batch]]) -> None:
        """Compile an admitted pass over its batches' shapes, beside training (`Trainer._warmed`). A pool
        confirms every local program before any rank runs it."""
        with region("evaluate"):
            admitting(self.mesh, "evaluation admission", lambda: self.warmed_ahead(
                plan, state, shardings, links, batches=batches))
        noted_outside(self.mesh, "the evaluations' programs warmed")

    def warmed_ahead(self, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
                     links: Mapping[str, Link], *, batches: Mapping[str, list[Batch]] | None = None) -> None:
        """Use the same program builder for an offline plan and a live run's abstract warm pass.
        Live runs use their already admitted batches. An offline build opens its own validation reads."""
        if not plan.evaluates:
            return
        # A warming pass writes nothing; an evaluation writes what it scores where the run says where.
        both = batches is None and plan.evaluates_midway and plan.keep_scores
        kinds = (False, True) if both else (plan.keep_scores,)
        averaged = self.averaged(state, shardings)
        # The step the objective's schedules read, of the dtype `schedule_step` reads it in.
        counters = {name: np.ones(getattr(state, name).shape, getattr(state, name).dtype)
                    for name in ("microstep", "window_size")}
        schedule = shapes_of(jax.ShapeDtypeStruct((), schedule_step(replace(state, **counters),
                                                                    self.accumulation).dtype))
        scored = self.scored(plan, None if batches is None else plan.midway_suites())
        with self.scoring(links):
            if not scored:
                _context(state.key, 0, schedule, schedule, averaged)
            for (name, suite, loss), kept in itertools.product(scored, kinds):
                if (batches is not None and name not in batches) or (both and kept and suite.metrics):
                    continue
                warmed_ahead(self.objective, state.variables, suite.data,
                             self.mesh, key=state.key, schedule=schedule, averaged=averaged,
                             metrics=suite.metrics, loss=loss, kept=kept,
                             admitted=None if batches is None else batches[name], microbatch=self.microbatch,
                             preview=plan.preview_programs)

    def scored(self, plan: FitPlan, names: Sequence[str] | None = None) -> list[tuple[str, EvalSuite, bool]]:
        """The suites in `names`, every suite when None, each by its split and whether an evaluation scores
        its loss: wherever the objective defines one, and where the loss ranks the run's checkpoints or
        the state it holds, which preflight checks it can, unless a metric of the suite is the loss."""
        ranks = (self.ranks or plan.held_best) and not plan.best
        return [(split, suite, (ranks or self.objective.defines_validation_loss)
                 and not any(metric.name == 'loss' for metric in suite.metrics))
                for split, suite in ((split, plan.suites[split])
                                     for split in (plan.suites if names is None else names))]

    @contextlib.contextmanager
    def scoring(self, links: Mapping[str, Link]) -> Iterator[None]:
        """What an evaluation traces its programs under (`evaluate`, `warmed_ahead`), as a step traces
        (`dew.nn.sharding.tracing`): the mesh's `links` and the axes the objective's modules declared."""
        with tracing(self.layout, self.layout.axis_rules, self.microbatches, links,
                     self.objective.boxes()):
            yield

    def averaged(self, state: TrainState, shardings: Placement[TrainState]) -> Variables | None:
        """The averaged weights an evaluation scores beside the live ones (`with_ema`): the EMA alone brought
        to the device where the layout holds it on the host (`fetched_state`'s `fields`), none of the host's
        other fields, the optimizer's state among them, which no evaluation reads."""
        return with_ema(state.variables, fetched_state(state, shardings, ("ema",), layout=self.layout).ema)

    def evaluation(self, plan: FitPlan, state: TrainState, shardings: Placement[TrainState],
                   links: Mapping[str, Link], training: Mapping[str, jax.Array],
                   names: Sequence[str] | None = None, *,
                   joined: Mapping[str, float] | None = None, examples: int | None = None,
                   cooled: bool = False) -> Evaluation:
        """Score the suites in `names`, every suite when None, as one evaluation, joined to the scores
        the step's earlier evaluation of the others recorded (`joined`).

        With no suite at all, the evaluation carries the training values a
        ranking or a stopping rule reads."""
        ranks = self.ranks or plan.best or plan.stop or plan.held_best
        reports = training if ranks else None
        chosen = self.scored(plan, names)
        if not chosen:
            return self.evaluate(state, shardings, links, None, (), plan.preview, split="val",
                                 training=reports, examples=examples, cooled=cooled)
        evaluations = []
        for split, suite, loss in chosen:
            evaluations.append(self.evaluate(state, shardings, links, suite.data, suite.metrics, plan.preview,
                                             loss=loss, split=split, training=reports,
                                             scored_to=plan.scored_to, examples=examples, cooled=cooled))
        scores = {**(joined or {}),
                  **{name: value for report in evaluations for name, value in report.scores.items()}}
        # Each summary is formed once a step, here, by the evaluation that completes the splits it weighs.
        formed = {name: value for summary in plan.summaries
                  for name, value in summary.formed(scores).items() if name not in scores}
        if formed:
            replace(evaluations[0], split=Summary.SPLIT, scores=formed, previews=(),
                    coordinated_batches=0)._report(self.display, self.tracker)
        noted_outside(self.mesh, "the evaluation")
        return replace(evaluations[0], scores={**scores, **formed},
                       elapsed_seconds=sum(report.elapsed_seconds for report in evaluations))

    def evaluate(self, state: TrainState, shardings: Placement[TrainState], links: Mapping[str, Link],
                 reader: Split | None, metrics: Sequence[Metric], preview: bool, *, loss: bool = False,
                 split: str = "val", training: Mapping[str, jax.Array] | None = None,
                 scored_to: str | None = None, examples: int | None = None,
                 cooled: bool = False) -> Evaluation:
        """Score the validation split with this state's variables and report
        it, returning the seconds it took: the run's, but not its steps', which is what the goodput fraction
        is measured against.

        A CPU-owned run evaluates on the accelerator, over the same snapshot
        a step realizes, so validation reads the weights where the loss does."""
        paused = time.perf_counter()
        self.display.status("evaluating")
        mesh = self.mesh

        def weighed() -> tuple[Variables | None, Variables | None, jax.Array]:
            # The weights each rank brings to its devices (a host EMA's, a host-owned state's snapshot), its
            # own work, agreed before the evaluation's first collective: a rank's failure is the pool's.
            params, averaged, key = state.variables, self.averaged(state, shardings), state.key
            if "variables" in self.layout.host:
                from dew.training.execution import HostExecution, stack_sites
                execution = HostExecution(self.objective, self.layout, mesh, self.state_mesh,
                                          stack_sites(self.objective, state.variables))
                with jax.set_mesh(self.state_mesh):
                    params, averaged = execution.snapshot(params), execution.snapshot(averaged)
                key = execution.on_accelerator(key)
            return params, averaged, key

        params, averaged, key = agreed("evaluation weights placed", weighed)
        assert params is not None, "evaluation always has model variables"
        # The rules and the microbatch count; `Evaluation.run` scores under the mesh itself, and
        # previews decode outside it. The objective's schedules read steps, as training does
        # (`Transaction`): a window of window_size microbatches is `accumulation` steps.
        with self.scoring(links):
            evaluation = Evaluation.run(
                self.objective, params, reader, metrics=metrics, key=key,
                step=state.step, schedule_step=schedule_step(state, self.accumulation),
                averaged=averaged, preview=preview, mesh=mesh, loss=loss, split=split, training=training,
                updates=state.updates, microbatch=self.microbatch,
                # A cooldown branch's beside the run's at the step it branched at (`COOLDOWN`).
                scored_to=None if scored_to is None else os.path.join(
                    scored_to, f"step-{int(state.step)}", *((COOLDOWN,) if cooled else ())))
        # On the examples clock an evaluation is placed by the examples the run had consumed, as its host
        # counted them, its record their coordinate beside its step.
        if examples is not None:
            evaluation = replace(evaluation, examples=examples)
        # A cooldown branch's scores, named under `cooldown/` as its report and its ranking read them.
        evaluation = evaluation.branched() if cooled else evaluation
        # The training values ride along for ranking (`_ranking`); the log interval reports
        # them, so the evaluation's own report leaves them out.
        replace(evaluation, scores={
            name: value for name, value in evaluation.scores.items() if name not in (training or {})}
        )._report(self.display, self.tracker)
        return replace(evaluation, elapsed_seconds=time.perf_counter() - paused)
