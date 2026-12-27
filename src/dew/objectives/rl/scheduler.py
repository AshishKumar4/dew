"""Collect rollouts and admit complete groups into the trainer's batches, synchronously or ahead of it.

`RolloutScheduler` is the trainer's `Rollout` for token sessions. Each task
becomes one group of `groups` rollouts, which the scheduler admits, fits
into its rows, packs (`sessions.pack`) and reports, whichever way they were
acquired:

- `Synchronous(collector)` draws every task's sessions at the call from the
  variables the step trains (`sessions.Collector`): `PolicyCollector` for
  single-turn prompts, `EpisodeCollector` for tool episodes in lock step.
  Its draws are one program every process of the trainer's mesh enters, so
  every process collects and the first reader of each data share packs.
  Their raw likelihoods are the proximal policy's, so `old_log_probs` are
  those and no rescoring runs. A collected sample is never drawn again: a
  group with an INFRA_ERROR or CANCELLED session is abandoned.
  `RolloutScheduler.sampled` and `RolloutScheduler.episodes` build this
  case.
- `Asynchronous(source, weights, objective, ...)` keeps rollouts in flight
  from any `SessionSource` (an in-process environment, a single-turn prompt
  set, a harness behind a recording gateway) within a staleness bound, as
  below.

Asynchronously, wrap the task dataset with `scheduler.tasks(dataset)`. The
wrapped stream registers each task batch when the trainer's prefetch reads
it. When the trainer then passes batch `i` to the scheduler, the scheduler
submits batches `i + 1 ... i + ahead` under the weight version the engines
serve at that moment. Batch `i`'s own rollouts were submitted `ahead` calls
earlier and have kept running since, through any weight pushes in between.
The scheduler reads no data beyond the trainer's own prefetch, so the data
position in a checkpoint is still the trainer's. A resumed run reads again
and resubmits whatever was in flight, and reopening the stream cancels the
rollouts the old stream left running.

The scheduler relabels each rollout with its own group id, sample index and
attempt number, so a resubmitted sample rejoins its group. Each finished
rollout is admitted or replaced according to its status:

- COMPLETED and AGENT_ERROR are admitted, because the verifier scored them.
- TRUNCATED is admitted, and `truncation` sets how it trains: `mask` (the
  default, for agentic context, turn and wall-clock limits), `score` on its
  verifier reward (single-turn RLVR), or `zero` (a length penalty); see
  `dew.objectives.rl.sessions`. Under `score`, a truncated rollout without
  a reward is resubmitted as a failed attempt (cause `unscored`), like an
  INFRA_ERROR. Its verifier never ran, so masking it would drop a sample
  for a reason unrelated to the policy, and there is no reward to train it
  on.
- INFRA_ERROR and CANCELLED are never scored. Asynchronously, the sample is
  submitted again under the weights being served. After `max_attempts`
  failures of one sample, the scheduler abandons the whole group instead of
  training it incomplete.
- A rollout whose oldest call is more than `max_lag` updates behind is
  discarded and resubmitted. One still running once its oldest call falls
  past that bound (`DatedSessions.oldest_version`) is cancelled without waiting for
  it to finish; one whose first call still waits for the engine is drawn by
  the weights served then, however long ago it was submitted. A source that
  says no such version has its rollouts count from their submission.

The scheduler keeps no clock of its own: a deadline belongs to the
operation that can stop when it passes. The remote rollout servers bound
each request, a sandboxed environment (`SubprocessEnvironment`) its
`wall_seconds`, and `HarnessSource` each trial (`trial_timeout`). A rollout
that runs out of time there comes back as an INFRA_ERROR, which the
scheduler retries. A reward's program past its sandbox's wall clock is a
TIMEOUT verdict that the reward scores, not a failure.

A source that raises an exception instead of returning a status is broken.
The scheduler cancels the batch's remaining rollouts and lets the exception
propagate.

Two options cut the long tail of slow rollouts, and both keep the batch
shape fixed. With `oversample`, each group runs that many extra samples and
is admitted once its first `groups` rollouts finish; the scheduler cancels
the rest. This is APRIL's active partial rollouts (arXiv:2509.18521)
without the carry-over. With `admit` below the task batch size, the
scheduler admits the first `admit` groups to complete and fit, and cancels
the others, as slime's over-sampling batch does. Both select by completion
time, which favors short rollouts; that bias is the price of not waiting on
the tail. With `varied`, DAPO's dynamic sampling (arXiv:2503.14476 equation
11 and Algorithm 1), a complete group whose members' returns all agree is
left out, since it gives each of them a zero advantage, and admission goes
on through the batch's other groups, drawn under the same weights, until
`admit` groups are admitted or the batch has none left: a batch of more
tasks than `admit` is DAPO's generation batch over its training batch. With
`generation_batches` above one, a call still short of its groups draws the
data stream's next batch, as many as that in all, and admits from its groups
too, until the step's batch is full (DAPO's Algorithm 1, verl's
`max_num_gen_batches`): every process draws while any share's first reader
is short, so the streams read alike, and the step's checkpoint saves the
stream's position after the last batch drawn.

Rollouts that are running when new weights are pushed keep running. Their
later calls are stamped with the new version, and a rollout's staleness is
that of its oldest call, as in Kimi K2's partial rollouts (arXiv:2507.20534
section 3.3.4).

Asynchronously, the scheduler pushes weights through `weights` when the
served version falls `sync_every` updates behind the trainer, or is ahead
of it, as after a resume from an earlier checkpoint. A first submission is
therefore at most `ahead + sync_every - 1` updates stale when the trainer
consumes it, and the constructor refuses a `max_lag` below that. If a
complete group's chains do not fit in `rows` beside the groups admitted
before it, the scheduler cuts that group, so an overfull batch never
reaches the step. The proximal policy is the trainer's current weights. The
scheduler rescores the packed rows under them with
`GRPOObjective.packed_log_probs` (decoupled PPO, AReaL arXiv:2505.24298).
Sources report only behavior likelihoods, and the objective's
`behavior_importance` weights each token by the ratio of its proximal to
its behavior likelihood.

In a multi-process trainer, every process runs its own scheduler over the
task rows its data stream reads, and packs its own rows. The step's batch
is all the processes' rows together, sharded as the trainer shards any
batch, and no rollout moves between processes. The processes act together
at a few points in each call, each an agreement point over the trainer's
mesh where every process raises if one failed, in this order: the call's
preparation, the acquisition and its admission, the `global` estimator's
moments, which every share's pool so its advantages are whitened over the
step's whole batch, the packing, the engine records' layout, the first
reader's rows and the proximal rescoring; with a reward-side reference
penalty (`reference`), the moments wait for it, and the rows' scoring
under the reference, the moments, the advantages priced again and the first
reader's rows follow the rescoring. A
weight push is one call every process makes, so the publisher has to agree
on it across processes. When a tensor or sequence axis spans processes,
several processes read the same share of the data. Then only the share's
first reader packs, and the others train on the rows it packed
(`first_reader_batch`), its recorded likelihoods included, which
independent draws would not give them. An asynchronous source samples on
the first reader alone; a collector's draw is one program, which every
reader enters. Without a mesh nothing is agreed, and each process collects
on its own.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from dew._cleanup import attempted
from dew._coordination import agreed, agreed_count, from_every_process
from dew.batch import LOOP_PASSES, VALID_ROWS, Batch, Variables, part
from dew.data.dataset import DataPartition, Loader, rows_of, tapped
from dew.distributed.batches import first_reader_batch, shard_batch
from dew.inference.rollouts import VLLMGenerateServer, counted
from dew.nn.inputs import local_rows, mesh_of
from dew.nn.precision import at_least_fp32
from dew.nn.progress import Progress
from dew.nn.protocols import Looped, RoutingEntries
from dew.objectives.base import Objective, Shown, own_objective
from dew.sampling.text import Sampling
from dew.state import TrainState

from ..lm import TokenScorer
from .episodes import EnvironmentFactory, EpisodeCollector, EpisodeInference, EpisodeRecorder, Verifier
from .grpo import GRPOObjective
from .journal import EpisodeJournal
from .rollout import PolicyCollector, Reward, prompt_tasks
from .sessions import (
    ADVANTAGES_KEY,
    DISTILLED_SUPPORT_KEY,
    OLD_LOG_PROBS_KEY,
    RESPONSE_MASK_KEY,
    SUPPORT_KEY,
    TEACHER_LOG_PROBS_KEY,
    TOKEN_REWARDS_KEY,
    Collector,
    DatedSessions,
    Moments,
    Planned,
    SampledCalls,
    Session,
    SessionSource,
    Snapshot,
    Status,
    Task,
    advantages,
    agreed_records,
    centred_moments,
    check_credit,
    check_estimator,
    check_truncation,
    local_task_ids,
    pack,
    per_entry_routing,
    planned,
    planned_rows,
    pooled,
    sampled_values,
    session_metrics,
    varies,
)

if TYPE_CHECKING:
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PageSize


class Publisher(Protocol):
    """Serves the trainer's weights to the rollout engines.

    `load(variables, version)` makes the engines serve `variables` under
    `version`, and the `version` property is the version they serve now,
    below zero while they serve none (`NativeRolloutServer.deferred`), which
    the first call loads whatever `sync_every` says. A `RolloutServer` is a
    publisher, and so is an engine fleet's publish sequence.
    """

    @property
    def version(self) -> int: ...

    def load(self, variables: Variables, version: int) -> None: ...


@runtime_checkable
class _AfterRollout(Protocol):
    """A publisher told once a call's rollouts are admitted, before the step trains on them
    (`VLLMGenerateServer.after_rollout`: colocated engines sleep, freeing their GPUs to the step)."""

    def after_rollout(self) -> None: ...


@dataclass(frozen=True)
class SchedulerRecord:
    """What one trainer call consumed and what it cost.

    - `updates` is the trainer's update count at the call.
    - `version` is the version of the oldest admitted call, and `lag` is
      how many updates it is behind `updates`.
    - `groups` counts the admitted groups.
    - `resubmitted` counts resubmissions by cause (`infra_error`,
      `cancelled`, `stale`, `unscored`).
    - `cancelled` counts in-flight rollouts cancelled because they were
      surplus, stale or in an abandoned group.
    - `abandoned` counts groups given up after `max_attempts` failures.
    - `cut` counts complete groups left out because their chains did not
      fit the batch's `rows` beside the groups admitted before them.
    - `waited` is the number of seconds the trainer waited.
    - `metrics` is `session_metrics` over the admitted rollouts and their
      packed batch: merge ratio, status shares and masked shares, mean
      reward and reward components, the submission-to-finish latency tail
      and token lag.

    The trainer-engine mismatch is not in this record; the loss reports it.
    """

    updates: int
    version: int
    lag: int
    groups: int
    resubmitted: Mapping[str, int]
    cancelled: int
    abandoned: int
    cut: int
    waited: float
    metrics: Mapping[str, float]


def task_ids(batch: Batch) -> list[Task]:
    """Return one task per integer `task_id` row of `batch` (`local_task_ids`), named by the id in
    decimal."""
    return [Task(str(int(value))) for value in local_task_ids(batch)]


@dataclass(eq=False)
class _Sample:
    index: int
    attempt: int
    submitted: int
    future: Future[Session]
    started: float = field(default_factory=time.perf_counter)
    finished: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.future.add_done_callback(lambda _: self.finished.append(time.perf_counter()))


@dataclass
class _Group:
    task: Task
    label: str
    live: list[_Sample] = field(default_factory=list)
    done: list[Session] = field(default_factory=list)
    latencies: list[float] = field(default_factory=list)
    failures: Counter[int] = field(default_factory=Counter)
    abandoned: bool = False
    real: bool = True
    """Whether its task comes of a real row of its batch, not a repeat that fills the batch out
    (`VALID_ROWS`), which is neither admitted nor trained on."""
    passes: int | None = None
    """The count of a looped model's passes its samples draw at (`_Entry.passes`)."""


@dataclass
class _Entry:
    serial: int
    tasks: tuple[Task, ...]
    real: tuple[bool, ...]
    """Which of `tasks` come of real rows of the batch (`real_rows`)."""
    groups: list[_Group] = field(default_factory=list)
    complete: list[_Group] = field(default_factory=list)
    plans: list[Planned] = field(default_factory=list)
    """Each of `complete`'s chains as the rows lay them, read once at its admission (`RolloutScheduler._fit`),
    which every later admission plans the rows from."""
    packs: _Entry | None = None
    """The entry whose rows this one's groups pack into: a call's first, for a batch it drew further
    (`RolloutScheduler.generation_batches`); None for its own."""
    passes: int | None = None
    """The count of a looped model's passes its groups draw at and its rows train at, the run's draw at
    the step it trains at (`RolloutScheduler.draws_passes`), its home's where it packs into another's;
    None for every pass."""
    depth: int | None = None
    """The actual passes served, including the full count of a static training phase."""


@dataclass
class _Tally:
    resubmitted: Counter[str] = field(default_factory=Counter)
    cancelled: int = 0
    abandoned: int = 0
    cut: int = 0
    uniform: int = 0
    """Complete groups left out whose returns all agreed (`RolloutScheduler.varied`)."""


def real_rows(batch: Batch, tasks: Sequence[Task]) -> tuple[bool, ...]:
    """Which of a batch's `tasks`, one a row, come of its real rows: those its `VALID_ROWS` marks, every
    one where it marks none. A batch filled out with repeats of its own rows (`FilledBatch`, a stream's
    last partial batch) marks them, and their tasks are drawn where a collection draws every row together,
    but none is admitted or trained on (ledger 4408)."""
    if VALID_ROWS not in batch:
        return (True,) * len(tasks)
    marked = tuple(bool(valid) for valid in np.asarray(batch[VALID_ROWS], bool).reshape(-1))
    if len(marked) != len(tasks):
        raise ValueError(f"a batch marking its real rows ({len(marked)}) maps each row to a task, not "
                         f"{len(tasks)}")
    return marked


def _done(session: Session) -> Future[Session]:
    future: Future[Session] = Future()
    future.set_result(session)
    return future


class Synchronous:
    """Draws each call's groups at the call from the trainer's own variables through `collector`
    (the module docstring's synchronous case); `Snapshot` is what the collector draws from."""

    lag = 0

    def __init__(self, collector: Collector, rescores: bool = False):
        """Synchronous collection draws from the step's live variables; whether packed rows are rescored
        is resolved per call from explicit `rescores`, recorded top-p support, or the live actor objective
        (`rescores_for`; row 18991)."""
        self.collector = collector
        self._rescores = rescores
        self._serial = 0

    def rescores_for(self, actor: GRPOObjective | None, *, support: bool = False, updates: int = 0) -> bool:
        """Whether `actor` needs scores beyond the collected raw likelihoods."""
        return bool(self._rescores or support or (actor is not None and (
            actor.sampling_temperature != 1.0 or actor.distills_at(updates))))

    @property
    def width(self) -> int:
        return self.collector.width

    def rows(self, tasks: int, samples: int) -> int:
        return self.collector.rows(tasks, samples)

    def tasks(self, dataset: Loader, tasks_of: Callable[[Batch], Sequence[Task]]) -> Loader:
        """`dataset` itself: a call's tasks are its own batch's, and nothing is opened ahead."""
        return dataset

    def close(self) -> None:
        """Nothing is in flight between calls."""

    def begin(self, snapshot: Snapshot, partition: DataPartition) -> None:
        """Nothing is published: the collector draws from the snapshot itself."""

    def entries(self, batch: Batch, tasks_of: Callable[[Batch], Sequence[Task]]) -> list[_Entry]:
        tasks = tuple(tasks_of(batch))
        entry = _Entry(self._serial, tasks, real_rows(batch, tasks))
        self._serial += 1
        return [entry]

    def acquires(self, partition: DataPartition) -> bool:
        """Every process: the draw is one program every process of the mesh enters."""
        return True

    def open(self, entry: _Entry, samples: int, snapshot: Snapshot) -> None:
        """Collect the entry's groups. A share's later reader enters the draw, one program for the
        share, and its collector returns nothing past it (`sessions.Collector`)."""
        # Every session was submitted when the collection began.
        began = time.perf_counter()
        # The entry's count of a looped model's passes the collector draws at (`Snapshot.loop_passes`).
        counted = dataclasses.replace(snapshot, loop_passes=entry.passes)
        collected = self.collector.collect(counted, entry.tasks, samples)
        if not collected:
            return
        for row, (task, sessions) in enumerate(zip(entry.tasks, collected, strict=True)):
            if len(sessions) != samples:
                raise ValueError(f"the collector drew {len(sessions)} sessions of task {task.id}, "
                                 f"not {samples}")
            entry.groups.append(_Group(task, f"{entry.serial}/{row}", [
                _Sample(index, 0, snapshot.updates, _done(session), began)
                for index, session in enumerate(sessions)], real=entry.real[row]))

    def redrawn(self, group: _Group, sample: _Sample, cause: str) -> None:
        """None: the draw was one program every process entered, which no process reruns alone."""
        return

    def waited(self, pending: Callable[[], Sequence[Future[Session]]]) -> None:
        """Return once `pending` gives none, at once: every collected session is finished."""
        while live := pending():
            wait(live, return_when=FIRST_COMPLETED)

    def cancel(self, samples: Sequence[_Sample]) -> None:
        """Nothing runs: every collected session is finished."""

    def stale(self, sample: _Sample, updates: int) -> bool:
        return False

    def after_rollout(self) -> None:
        """Nothing: the collector draws in the step's own process, on the step's devices."""


class Asynchronous:
    """Keeps rollouts from `source` in flight ahead of the trainer (the module docstring's
    asynchronous case), pushing the trainer's weights through `weights`.

    `width` and `rows` fix the packed batch shape; `rows` is this process's
    share of a multi-process trainer's batch. `objective` rescores the
    packed rows under the trainer's weights, the proximal policy, and a
    `max_lag` above 0 needs its `behavior_importance` (a TIS cap or an
    IcePop band); the constructor raises ValueError without it. With
    `require_initial_sync`, the first call pushes the trainer's weights whatever
    version the engines say they serve: engines launched from another
    checkpoint than the trainer's (a converted release, a stale directory)
    serve weights no version of the run names.
    """

    def __init__(self, source: SessionSource, weights: Publisher, objective: GRPOObjective, *,
                 width: int, rows: int, ahead: int = 1, max_lag: int = 1, sync_every: int = 1,
                 max_attempts: int = 3, require_initial_sync: bool = False):
        for name, value, least in (("width", width, 2), ("rows", rows, 1), ("ahead", ahead, 0),
                                   ("sync_every", sync_every, 1), ("max_lag", max_lag, 0),
                                   ("max_attempts", max_attempts, 1)):
            if type(value) is not int or value < least:
                raise ValueError(f"{name} must be an integer of at least {least}")
        if ahead + sync_every - 1 > max_lag:
            raise ValueError(
                f"ahead={ahead} and sync_every={sync_every} let a batch fall {ahead + sync_every - 1} "
                f"updates behind, past max_lag={max_lag}")
        if max_lag > 0 and objective.behavior_importance is None:
            raise ValueError(
                "stale rollouts need the objective's behavior_importance, a TIS cap or an IcePop band: "
                "the proximal-to-behavior importance weight is the off-policy correction"
            )
        self.source, self.weights, self.objective = source, weights, objective
        self.width, self._rows = width, rows
        self.ahead, self.lag, self.sync_every, self.max_attempts = ahead, max_lag, sync_every, max_attempts
        self._unsynced = require_initial_sync
        self._lock = threading.Lock()
        self._registered: deque[_Entry] = deque()
        self._serial = 0
        self._tasks_of: Callable[[Batch], Sequence[Task]] | None = None
        # The rollout key of the call in progress and its submissions so far.
        self._key: jax.Array = jax.random.key(0)
        self._submissions = 0

    def rows(self, tasks: int, samples: int) -> int:
        return self._rows

    def tasks(self, dataset: Loader, tasks_of: Callable[[Batch], Sequence[Task]]) -> Loader:
        """`dataset` with a training stream that registers each task batch ahead of the step.

        Opening the stream again, as a resume does, cancels every rollout
        the previous stream left in flight.
        """
        self._tasks_of = tasks_of
        opened = tapped(dataset.train, self._register)

        def train(partition: DataPartition) -> Iterator[Batch]:
            self.close()
            return opened(partition)

        return dataclasses.replace(dataset, train=train)

    def close(self) -> None:
        """Cancel every rollout in flight. The caller closes the source; this method does not."""
        with self._lock:
            entries = list(self._registered)
            self._registered.clear()
        self.cancel([sample for entry in entries for group in entry.groups for sample in group.live])

    def _register(self, batch: Batch) -> None:
        assert self._tasks_of is not None, "tasks() names the conversion before its stream opens"
        tasks = tuple(self._tasks_of(batch))
        with self._lock:
            self._registered.append(_Entry(self._serial, tasks, real_rows(batch, tasks)))
            self._serial += 1

    def begin(self, snapshot: Snapshot, partition: DataPartition) -> None:
        """Fold the call's key for the engines and push the weights where the served version is
        `sync_every` behind the trainer's, or ahead of it.

        The engines draw with JAX's default PRNG on devices of their own, so
        every word of the trainer's key, of whatever implementation, folds
        into an uncommitted default key, and this data share's index after
        them, so two shares' readers draw apart. A served version ahead of
        `updates` is out of date as well: a fit restored from an earlier
        checkpoint must not sample from weights newer than its own.
        """
        words = [int(word)
                 for word in np.asarray(jax.device_get(jax.random.key_data(snapshot.key))).reshape(-1)]
        self._key = functools.reduce(jax.random.fold_in, (*words, partition.index), jax.random.key(0))
        self._submissions = 0
        updates, served = snapshot.updates, self.weights.version
        if not self._unsynced and served >= 0 and 0 <= updates - served < self.sync_every:
            if isinstance(self.weights, VLLMGenerateServer):
                self.weights.launched()
            return
        self.weights.load(snapshot.variables, updates)
        if self.weights.version != updates:
            raise RuntimeError(f"the weights pushed at update {updates} did not take: the engines still "
                               f"serve version {self.weights.version}")
        self._unsynced = False

    def _finish_ahead(self) -> None:
        """Wait for whole sessions. A tool turn can still submit another draw."""
        with self._lock:
            pending = [sample.future for entry in self._registered for group in entry.groups
                       for sample in group.live if not sample.future.done()]
        if pending:
            wait(pending)

    def after_rollout(self) -> None:
        """Tell the publisher a call's rollouts are admitted, where it listens (`_AfterRollout`)."""
        if isinstance(self.weights, VLLMGenerateServer):
            self.weights.after_rollout(self._finish_ahead)
        elif isinstance(self.weights, _AfterRollout):
            self.weights.after_rollout()

    def entries(self, batch: Batch, tasks_of: Callable[[Batch], Sequence[Task]]) -> list[_Entry]:
        with self._lock:
            if not self._registered:
                raise ValueError(
                    "an asynchronous RolloutScheduler's batch comes from the stream of "
                    "RolloutScheduler.tasks(dataset)")
            entry = self._registered.popleft()
            upcoming = list(self._registered)[:self.ahead]
        if tuple(tasks_of(batch)) != entry.tasks:
            self.cancel([sample for group in entry.groups for sample in group.live])
            raise ValueError("the trainer's batch is not the next registered task batch")
        return [entry, *upcoming]

    def acquires(self, partition: DataPartition) -> bool:
        """The share's first reader: independent draws would hand its readers different rows."""
        return partition.reader == 0

    def open(self, entry: _Entry, samples: int, snapshot: Snapshot) -> None:
        """Submit the entry's groups, unless an earlier call opened them; the snapshot's weights
        reach the engines through `begin`."""
        if entry.groups:
            return
        for row, task in enumerate(entry.tasks):
            group = _Group(task, f"{entry.serial}/{row}", real=entry.real[row], passes=entry.passes)
            entry.groups.append(group)
            # A repeat that fills the batch out draws nothing: no process draws its rows with another.
            if group.real:
                self._submit(group, [(index, 0) for index in range(samples)])

    def _submit(self, group: _Group, samples: Sequence[tuple[int, int]]) -> None:
        """Submit `(index, attempt)` samples of one group under the served
        version, each submission of a call drawing its own fold of the call's key."""
        version = self.weights.version
        key = jax.random.fold_in(self._key, self._submissions)
        self._submissions += 1
        futures = self.source.submit(group.task, len(samples), version=version, key=key,
                                     **counted(self.source.submit, group.passes, "a session source's submit"))
        group.live.extend(_Sample(index, attempt, version, future)
                          for (index, attempt), future in zip(samples, futures, strict=True))

    def redrawn(self, group: _Group, sample: _Sample, cause: str) -> Callable[[], None] | None:
        """A resubmission under the weights being served; None once one sample has failed
        `max_attempts` times. A stale sample is not a failure."""
        if cause != "stale":
            group.failures[sample.index] += 1
            if group.failures[sample.index] >= self.max_attempts:
                return None
        return functools.partial(self._submit, group, [(sample.index, sample.attempt + 1)])

    def cancel(self, samples: Sequence[_Sample]) -> None:
        if samples:
            self.source.cancel([sample.future for sample in samples])

    def stale(self, sample: _Sample, updates: int) -> bool:
        source, oldest = self.source, sample.submitted
        if isinstance(source, DatedSessions):
            oldest = source.oldest_version(sample.future)
        return oldest is not None and updates - oldest > self.lag

    def waited(self, pending: Callable[[], Sequence[Future[Session]]]) -> None:
        """Return once `pending`, read afresh as rollouts finish, gives none. Every process calls it at
        each admission, a share's later reader with nothing pending: Dew's own server over a mesh of
        several processes is stepped there, by every process together (`NativeRolloutServer.waited`);
        any other source's rollouts finish on their own."""
        from dew.inference.rollouts import NativeRolloutServer

        if isinstance(self.weights, NativeRolloutServer):
            self.weights.waited(pending)
            return
        while live := pending():
            wait(live, return_when=FIRST_COMPLETED)

    def rescores_for(self, actor: GRPOObjective | None, *, support: bool = False, updates: int = 0) -> bool:
        """The packed rows are always rescored under the step's objective at its weights (`scored_rows`): a
        lagged collection's calls drew from earlier weights, so their likelihoods are the behavior
        policy's."""
        del actor, support, updates
        return True


def _by_chunk(score: Callable[[Mapping[str, np.ndarray]], tuple[np.ndarray, ...]],
              packed: Mapping[str, np.ndarray], chunk_rows: int | None,
              mesh: jax.sharding.Mesh | None) -> tuple[np.ndarray, ...]:
    """The columns `score` gives `packed`'s rows, scored `chunk_rows` at a time in their order, each written
    into its place in one column of every row; all at once where None or where the batch holds no more rows.
    Over `mesh` a chunk is whole rows on each of this process's row shards (`DataPartition.row_multiple`),
    `chunk_rows` rounded up to them. Every chunk is one shape, which one compiled program scores: the whole
    chunks are views of the rows, and a short last chunk is filled with copies of the last row training no
    token (`RESPONSE_MASK_KEY` zero), whose scores are dropped. The rows are this process's data share's, as
    many on every process, so a pool's processes score the same chunks in the same order, each chunk placed
    over the mesh as a batch of its own."""
    rows = rows_of(packed)
    if chunk_rows is not None and mesh is not None:
        shards = DataPartition.of(mesh).row_multiple
        chunk_rows = -(-chunk_rows // shards) * shards
    if chunk_rows is None or rows <= chunk_rows:
        return score(packed)
    scored: list[np.ndarray] = []

    def placed(start: int, chunk: tuple[np.ndarray, ...]) -> None:
        if not scored:
            scored.extend(np.empty((rows, *values.shape[1:]), values.dtype) for values in chunk)
        for column, values in zip(scored, chunk, strict=True):
            column[start:start + chunk_rows] = values[:rows - start]

    whole = rows - rows % chunk_rows
    for start in range(0, whole, chunk_rows):
        placed(start, score({name: column[start:start + chunk_rows] for name, column in packed.items()}))
    if whole < rows:
        filled = chunk_rows - (rows - whole)
        last = {name: np.concatenate([column[whole:], np.repeat(column[-1:], filled, axis=0)])
                for name, column in packed.items()}
        last[RESPONSE_MASK_KEY][rows - whole:] = 0
        placed(whole, score(last))
    return tuple(scored)

def scored_rows(objective: GRPOObjective, variables: Variables, packed: Mapping[str, np.ndarray],
                progress: Progress, *, subtree: str | None = None,
                chunk_rows: int | None = None) -> np.ndarray:
    """This process's packed rows' sampled ids' log-probabilities under `variables` (`packed_log_probs`)
    at the run's `progress`, over a mesh scored once over the pool's rows, placed as the step places the
    batch, in float32 or the scores' own wider dtype (a float64 truth's twin keeps its float64);
    `chunk_rows` of this process's rows at a time where given (`_by_chunk`)."""
    held = variables if subtree is None else part(variables, subtree)
    mesh = mesh_of(held)
    rescore = objective.program("packed log probs", objective.packed_log_probs)

    def score(rows: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
        placed = rows if mesh is None else shard_batch(mesh, dict(rows))
        scored = local_rows(rescore(held, placed, progress=progress))
        return (scored.astype(at_least_fp32(scored.dtype)) * rows[RESPONSE_MASK_KEY],)

    (scored,) = _by_chunk(score, packed, chunk_rows, mesh)
    return scored


def scored_rows_with_oprd(objective: GRPOObjective, variables: Variables, teacher_variables: Variables,
                          packed: Mapping[str, np.ndarray], progress: Progress, *, subtree: str | None = None,
                          chunk_rows: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`scored_rows` beside on-policy reverse distillation's columns (`GRPOObjective.proximal_and_oprd`):
    this process's packed rows' proximal log-probabilities, each trained token's student top ids
    (`DISTILLED_SUPPORT_KEY`) and the frozen teacher's log-probabilities over them (`TEACHER_LOG_PROBS_KEY`),
    from one student forward and one teacher forward, `chunk_rows` rows at a time where given
    (`_by_chunk`)."""
    held = variables if subtree is None else part(variables, subtree)
    teacher = teacher_variables if subtree is None else part(teacher_variables, subtree)
    mesh = mesh_of(held)
    rescore = objective.program(
        ("packed log probs with oprd", objective.oprd_top_k, objective.oprd_chunk_tokens,
         objective.oprd_teacher_passes),
        lambda student, frozen, rows, at: objective.proximal_and_oprd(student, frozen, rows, progress=at))

    def score(rows: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
        placed = rows if mesh is None else shard_batch(mesh, dict(rows))
        scored, top_ids, teacher_log_probs = rescore(held, teacher, placed, progress)
        scored = local_rows(scored)
        return (scored.astype(at_least_fp32(scored.dtype)) * rows[RESPONSE_MASK_KEY],
                np.asarray(local_rows(top_ids), np.int32),
                np.asarray(local_rows(teacher_log_probs), np.float32))

    scored, top_ids, teacher_log_probs = _by_chunk(score, packed, chunk_rows, mesh)
    return scored, top_ids, teacher_log_probs


def _within[T](mesh, phase: str, operation: Callable[[], T]) -> T:
    """`operation`, agreed across the processes of `mesh` (`dew._coordination.agreed`); a process
    without one runs it alone."""
    return operation() if mesh is None else agreed(phase, operation)


def _rollout_actor[L, E](objective: Scorer | Objective[L, E]) -> tuple[GRPOObjective | None, str | None]:
    """Resolve the underlying `GRPOObjective` policy actor and optional variable subtree key (`"policy"` for
    `PPOObjective`, None for direct `GRPOObjective`, row 17805)."""
    if isinstance(objective, GRPOObjective):
        return objective, None
    from .ppo import PPOObjective

    if isinstance(objective, PPOObjective):
        return objective.rollout_actor()
    return None, None


@runtime_checkable
class Scorer(Protocol):
    """The objective a rollout's packed rows train (`RolloutScheduler.scorer`): whether its model computes a
    prefix rows share as each row's own, in a training step (`TokenScorer.shares_prefixes`)."""

    def shares_prefixes(self, train: bool = False) -> bool: ...


def _objective_shares[L, E](objective: Scorer | Objective[L, E], fallback: bool) -> bool:
    """Resolve prefix sharing from the complete live objective (honoring both actor and critic on PPO)."""
    return objective.shares_prefixes(train=True) if isinstance(objective, Scorer) else fallback


def reads_reference[L, E](objective: Scorer | Objective[L, E], updates: int = 0) -> bool:
    """Whether a rollout for `objective` reads its reference, the frozen tree a run's `TrainState.ema`
    holds. The reward penalty and the teacher for on-policy distillation both read it,
    including when the actor is part of a PPO objective."""
    actor, _ = _rollout_actor(objective)
    return actor is not None and (actor.reward_kl > 0 or actor.distills_at(updates))


class RolloutScheduler:
    """Admits complete groups of rollouts from `acquisition` and packs them into the trainer's batches.

    The module docstring describes `groups`, `oversample`, `admit` and the
    two acquisitions. The other arguments:

    - `tasks` turns one batch into its tasks (`task_ids` for integer
      `task_id` rows, `prompt_tasks` for prompt rows).
    - `estimator`, `truncation` and `credit` are `pack`'s advantage family,
      truncation policy and credit (per session, or per turn from the step
      rewards still ahead), and `support_capacity` is its per-row support
      length, which a filtered-sampling source requires.
    - `log`, when given, receives a `SchedulerRecord` of this process's
      rollouts after each call. A process that is not the first reader of
      its share packs nothing and logs nothing.
    - `varied` is DAPO's dynamic sampling (the module docstring), and
      `overlong` its soft overlong punishment, `(L_max, L_cache)`
      (`sessions.overlong_penalty`). `generation_batches` is the most data
      batches a call admits groups from, its step's and those it draws
      further (`further`, the trainer's read of its stream).
    - Each call's reward pays the step's objective's reward-side reference penalty
      where it states one (`GRPOObjective.reward_kl`, `reads_reference`) before the
      estimator compares returns: the packed rows are scored under its reference,
      the state's frozen starting policy, and priced by `sessions.SampledCalls`.
    - `scorer` is the objective that trains on the packed rows: where its model computes a shared prefix
      as each chain's own, as each call packs them (`shares_prefixes(train=True)`), the prompt a group's
      chains begin with is packed once (`pack`'s `share`); None packs each chain whole. `sampled`,
      `served` and `episodes` name their objective, `PPORollout` its own.
    - `rescore_chunk` is the rows of this process's a call scores at a time wherever it scores its packed
      rows: the proximal rescoring and the reward's reference penalty, the last chunk filled to one shape;
      over a mesh a chunk splits over the process's devices as a batch does, whole rows on each
      (`_by_chunk`). None scores the rows at once. Where the step's objective distills its reference on
      its own top ids (`GRPOObjective.oprd_lambda` and `oprd_top_k`), the teacher's scores ride the same
      chunks (`scored_rows_with_oprd`).
    - `on_group_complete(task, sessions, passes)` is called with each group's admitted sessions, and the
      count of a looped model's passes they were drawn at (None where none), as the group completes,
      before a varied or uniform group is told apart: a run's own record of what it drew.

    `metrics` holds the latest call's numbers, which the trainer logs as
    `rollout/<name>`.
    """

    shown: ClassVar[dict[str, Shown]] = {
        "reward/mean": Shown(better="higher"),
        "lag/mean": Shown(better="lower"),
        "pack/fill": Shown(better="higher", percent=True),
        **{f"status/{status.value}": Shown(percent=True) for status in Status},
    }

    def __init__(self, acquisition: Synchronous | Asynchronous, *,
                 tasks: Callable[[Batch], Sequence[Task]] = task_ids, groups: int = 4, oversample: int = 0,
                 admit: int | None = None, estimator: str = "group", truncation: str = "mask",
                 credit: str = "session", support_capacity: int | None = None,
                 log: Callable[[SchedulerRecord], None] | None = None, varied: bool = False,
                 overlong: tuple[int, int] | None = None, generation_batches: int = 1,
                 scorer: Scorer | None = None, estimates_advantages: bool = True,
                 rescore_chunk: int | None = None,
                 on_group_complete: Callable[[Task, Sequence[Session], int | None], None] | None = None):
        for name, value, least in (("groups", groups, 2), ("oversample", oversample, 0),
                                   ("generation_batches", generation_batches, 1)):
            if type(value) is not int or value < least:
                raise ValueError(f"{name} must be an integer of at least {least}")
        check_truncation(truncation)
        check_credit(credit)
        check_estimator(estimator)
        if admit is not None and (type(admit) is not int or admit < 1):
            raise ValueError("admit must be a positive number of groups, or None to admit every task")
        if rescore_chunk is not None and (type(rescore_chunk) is not int or rescore_chunk < 1):
            raise ValueError("rescore_chunk must be a positive number of rows, or None to score them at once")
        self.acquisition, self.tasks_of = acquisition, tasks
        self.groups, self.oversample, self.admit = groups, oversample, admit
        self.estimator, self.truncation, self.credit, self.log = estimator, truncation, credit, log
        self.support_capacity = support_capacity
        self.varied = varied
        if overlong is not None and not (len(overlong) == 2 and 0 < overlong[1] <= overlong[0]):
            raise ValueError("overlong is (L_max, L_cache), a positive cache within the budget")
        self.overlong = overlong
        self.generation_batches = generation_batches
        self._draw: Callable[[int], int] | None = None
        """The run's count of a looped model's passes at a step (`draws_passes`), None where it draws none."""
        if (isinstance(acquisition, Synchronous) and isinstance(acquisition.collector, EpisodeCollector)
                and scorer is None):
            raise ValueError("an episode collector draws from a policy bound when it was built; name the "
                             "objective that policy was made for (scorer=), which a step training another is "
                             "refused against, or collect through a PolicyCollector, which draws from each "
                             "step's own")
        self.scorer = scorer
        self.estimates_advantages = estimates_advantages
        self.rescore_chunk = rescore_chunk
        self.on_group_complete = on_group_complete
        self.metrics: dict[str, float] = {}
        self._branch: str | None = None
        self._full_depth: int | None = None
        self._capacity: RoutingEntries | None = None
        self._routing: RoutingEntries | None = None
        """The stack layer each entry of the routing record of the policy the call trains runs
        (`dew.nn.protocols.RoutingEntries`), each admitted rollout's records read so (`_settle`); None where
        its model states none."""
        self._owned: tuple[Callable[[], None], ...] = ()
        """What it built itself and closes at its end (`served`'s source and server)."""

    def _own_policy[LossT, EffectsT](self, objective: Objective[LossT, EffectsT]) -> None:
        """Refuse a step's `objective` other than the one the acquisition's policy was made for, where that
        policy is its own, fixed when it was built: an asynchronous source's server's
        (`Asynchronous.objective`), or an episode collector's bound one (`scorer`, which such a scheduler
        names, `EpisodeCollector.policy`). A `PolicyCollector` draws from each call's objective, and a
        scripted collector from none. Its rows would otherwise train under a policy that did not draw them
        (`own_objective`)."""
        if isinstance(self.acquisition, Asynchronous):
            served = self.acquisition.objective
            weights = self.acquisition.weights
            if isinstance(weights, VLLMGenerateServer) and weights.switches_passes:
                # Static phases have their own objective. Bind the server to
                # the original actor and run the step's actual depth below.
                source = objective._phase_source
                root = objective if source is None or source[0]() is not objective else source[1]()
                if root is not None:
                    actor, _ = _rollout_actor(root)
                    if actor is served:
                        return
            own_objective(type(self).__name__, served, objective)
        elif isinstance(self.acquisition.collector, EpisodeCollector):
            own_objective(type(self).__name__, self.scorer, objective)

    @property
    def draws_further(self) -> bool:
        """Whether a call may draw data batches past its step's (`generation_batches`), which the trainer
        hands it a read of (`dew.training.rollout.Rollout`)."""
        return self.generation_batches > 1

    @property
    def splits_rows(self) -> bool:
        """True: every array `pack` lays, and every one a call adds to them, holds one entry a packed row, a
        chain and its engine records whole in its row, each loss term weighed by its own tokens
        (`dew.training.rollout.RowSplit`)."""
        return True

    @classmethod
    def sampled(cls, objective: TokenScorer, reward: Reward, *,
                decode: Callable[[Sequence[int]], str] = lambda ids: " ".join(str(token) for token in ids),
                groups: int = 4, max_new_tokens: int = 32, estimator: str = "group",
                truncation: str = "score", sampling: Sampling | None = None,
                log: Callable[[SchedulerRecord], None] | None = None, varied: bool = False,
                overlong: tuple[int, int] | None = None, admit: int | None = None,
                generation_batches: int = 1, rescore_chunk: int | None = None) -> RolloutScheduler:
        """Draw `groups` completions of each prompt row from `objective`'s policy at every call and
        train on them (`PolicyCollector` over `prompt_tasks`; GRPO's synchronous loop). A completion
        that runs out of `max_new_tokens` trains on its reward, as `truncation='score'` says. A reward-side
        reference penalty (`GRPOObjective.reward_kl`) is `objective`'s own (`reference`). Its calls score
        their packed rows `rescore_chunk` at a time where given (`RolloutScheduler`).

        The calls' raw likelihoods are the proximal policy's, the policy at temperature 1 over the whole
        vocabulary; a GRPO objective whose ratio reads its policy at another `sampling_temperature` has
        its packed rows rescored at the step's weights (`Synchronous`'s `rescores`), as an asynchronous
        collection's are, so its unchanged weights give a ratio of 1."""
        collector = PolicyCollector(objective, reward, decode, max_new_tokens,
                                    Sampling() if sampling is None else sampling)
        return cls(Synchronous(collector),
                   tasks=prompt_tasks, groups=groups, estimator=estimator, truncation=truncation, log=log,
                   varied=varied, overlong=overlong, admit=admit, generation_batches=generation_batches,
                   scorer=objective, rescore_chunk=rescore_chunk)

    @classmethod
    def served(cls, objective: GRPOObjective, reward: Reward, *, tasks: int, slots: int,
               decode: Callable[[Sequence[int]], str] = lambda ids: " ".join(str(token) for token in ids),
               groups: int = 4, max_new_tokens: int = 32, estimator: str = "group", truncation: str = "score",
               sampling: Sampling | None = None, ahead: int = 1, max_lag: int = 1, sync_every: int = 1,
               page_size: PageSize = None, pages: int | None = None,
               log: Callable[[SchedulerRecord], None] | None = None, varied: bool = False,
               overlong: tuple[int, int] | None = None, admit: int | None = None,
               generation_batches: int = 1, rescore_chunk: int | None = None) -> RolloutScheduler:
        """Draw `groups` completions of each of a batch's `tasks` prompt rows ahead of the trainer from
        Dew's own server over `objective`'s policy, `slots` rows decoding at once, and train on them
        (`Asynchronous` over a `PromptSource` of a `NativeRolloutServer`, its first weights the run's
        first snapshot's): `ahead` batches submitted before the trainer reads them, a rollout at most
        `max_lag` updates behind it, the weights pushed every `sync_every` updates, each version drawn
        at the run's progress at its updates (`LMObjective.policy`). The proximal policy is rescored
        under the trainer's weights, so a `max_lag` above 0 needs `objective.behavior_importance`. A
        reward-side reference penalty (`GRPOObjective.reward_kl`) is `objective`'s own, as `sampled`'s.
        The server pages its cache in pages of `page_size` slots, keeps each row's cache whole for
        'whole', and by default pages it for prompts a group's samples repeat (`Server.from_task`'s
        'shared'), in pages that keep a prefix cache wherever they serve the policy as it draws, so a
        group's samples of one prompt prefill it once (`dew.inference.pages.Pages.waits`). Its pool holds
        `pages` of them, by default as many as its rows could come to or two thirds of the devices' room
        beside the run's state (`PagedKV.pages`): name them where the trainer's steps need more of it. A run
        over several processes serves from one server over its mesh, each process's rows seated on its own
        devices, which every process steps together as it admits each call's groups and reloads at each
        push (`NativeRolloutServer.waited`): its draws run between the trainer's steps, not beside them.
        Its calls score their packed rows `rescore_chunk` at a time where given (`RolloutScheduler`)."""
        from dew.inference.rollouts import NativeRolloutServer
        from dew.inference.serving import Server
        from dew.inference.serving_caches import named_cache

        from .sources import PromptSource

        drawing = objective.sampled(Sampling() if sampling is None else sampling)
        width = objective.seq_len + 1

        def built(variables: Variables, version: int) -> Server:
            return Server.from_task(
                objective.policy(variables, drawing, Progress(jnp.asarray(version, jnp.int32))),
                slots=slots, capacity=width, cache=named_cache(page_size, pages))

        server = NativeRolloutServer.deferred(built, drawing)
        source = PromptSource(server, reward, decode=decode, max_new_tokens=max_new_tokens)
        acquisition = Asynchronous(source, server, objective, width=width, rows=tasks * groups, ahead=ahead,
                                   max_lag=max_lag, sync_every=sync_every)
        scheduler = cls(acquisition, tasks=prompt_tasks, groups=groups, estimator=estimator,
                        truncation=truncation, log=log, varied=varied, overlong=overlong, admit=admit,
                        generation_batches=generation_batches, scorer=objective, rescore_chunk=rescore_chunk)
        # The source and the server it built end with it: the reward pool, then the engine.
        scheduler._owned = (source.close, server.close)
        return scheduler

    @classmethod
    def episodes(cls, policy: EpisodeInference, environment: EnvironmentFactory, verifier: Verifier, *,
                 objective: Scorer, max_prompt_tokens: int, max_new_tokens: int, max_turns: int,
                 sampling: Sampling, groups: int = 2, credit: str = "session",
                 record: EpisodeRecorder | None = None, journal: EpisodeJournal | None = None,
                 log: Callable[[SchedulerRecord], None] | None = None,
                 page_size: PageSize = None) -> RolloutScheduler:
        """Collect `groups` tool episodes of each `task_id` row at every call, in lock step under the
        step's variables, and train `objective` on them (`EpisodeCollector`; truncated episodes are
        masked), a group's prompt packed once where it shares (`scorer`). A `TextGeneration` policy serves
        its cohort's turns over a paged cache (`EpisodeCollector.cache`) in pages of `page_size` slots,
        and where none is named wherever a server over pages shares its turns' histories ('shared',
        `served_layout`, one row a prompt):
        each turn prefills only what follows its row's history, where the policy drawn whole ('whole')
        prefills every turn's history again (row 5374)."""
        from dew.inference.serving_caches import PagedKV, named_cache, served_layout
        from dew.inference.tasks import TextGeneration

        if not isinstance(policy, TextGeneration) and page_size not in (None, "whole"):
            raise TypeError(f"a cohort served over pages of {page_size} slots serves a TextGeneration "
                            f"policy, not a {type(policy).__name__}")
        # A served cohort draws one row a prompt (`EpisodeCollector.cache`); a policy drawing more is
        # drawn whole where no page size is named. Its turns draw under the collector's `sampling`
        # (`_ServedTurns.over`), whose strategy the layout serves, not the policy's own (the review of
        # API02b: a speculative collector was laid on shared pages its policy's sampler took).
        drawn = (dataclasses.replace(policy, sampling=sampling.with_defaults_of(policy.sampling))
                 if isinstance(policy, TextGeneration) else policy)
        layout = (served_layout(drawn, max_prompt_tokens + max_new_tokens, named_cache(page_size))
                  if isinstance(drawn, TextGeneration) and (drawn.n == 1 or page_size is not None)
                  else None)
        # A cohort over whole rows draws its policy whole; one over pages is served over the layout laid,
        # exactly (`PagedKV.layout`).
        cache = PagedKV(layout=layout) if layout is not None and layout.page_size is not None else None
        collector = EpisodeCollector(policy, environment, verifier, max_prompt_tokens, max_new_tokens,
                                     max_turns, sampling, record, journal, cache=cache)
        return cls(Synchronous(collector), groups=groups, credit=credit,
                   log=log, scorer=objective)

    @property
    def share(self) -> bool:
        """Whether this call packs a group's prompt once (`scorer`'s `shares_prefixes(train=True)`)."""
        return self.scorer is not None and self.scorer.shares_prefixes(train=True)

    def tasks(self, dataset: Loader) -> Loader:
        """`dataset` as the acquisition reads it: asynchronously, a stream that registers each task
        batch ahead of the step; synchronously, `dataset` itself."""
        return self.acquisition.tasks(dataset, self.tasks_of)

    def cancel(self) -> None:
        """Cancel every rollout in flight, as a branch's end does; what it serves from stays up."""
        self.acquisition.close()

    def close(self) -> None:
        """Cancel every rollout in flight, and end what it built itself (`served`'s source and server);
        a source its caller built, its caller closes."""
        self.cancel()
        for close in self._owned:
            close()

    @contextlib.contextmanager
    def branch(self, name: str) -> Iterator[None]:
        """The calls of the cooldown branch `name` (`dew.training.rollout`): drawn under the branch's
        states, on its own branch of a collector's records (`Snapshot.branch`: an `EpisodeJournal`'s
        cohorts, which a resumed branch reads back as its own), its records reach no `log`, and the
        run's latest `metrics` stand after it. The run closes its own stream for the branch and opens
        it again at its position after (`Trainer.fit`), and an asynchronous acquisition's stream
        cancels the rollouts in flight as it opens (`tasks`): the run's as the branch's opens, which
        the branch's weights would otherwise finish, and the branch's, cancelled here, as it ends. The
        engines serve the branch's weights meanwhile, and the run's again from its next call
        (`Asynchronous.begin`: a served version ahead of the run's updates is out of date)."""
        metrics, log, branch = self.metrics, self.log, self._branch
        self.log, self._branch = None, name
        try:
            yield
        except BaseException as failure:
            # The branch's failure stays the one raised; a cancellation's is noted on it.
            attempted([("cancelling the branch's rollouts", self.cancel)], primary=failure)
            raise
        else:
            self.cancel()
        finally:
            self.metrics, self.log, self._branch = metrics, log, branch

    def _replace(self, group: _Group, sample: _Sample, cause: str, tally: _Tally) -> None:
        """Draw a sample that cannot join its group again, or abandon the group where the
        acquisition may not (`Asynchronous.redrawn`, `Synchronous.redrawn`)."""
        redraw = self.acquisition.redrawn(group, sample, cause)
        if redraw is None:
            group.abandoned = True
            tally.abandoned += 1
            tally.cancelled += len(group.live)
            self.acquisition.cancel(group.live)
            group.live.clear()
            return
        if len(group.done) + len(group.live) >= self.groups:
            return  # an over-sampled spare takes its place
        tally.resubmitted[cause] += 1
        redraw()

    def _harvest(self, entry: _Entry, group: _Group, updates: int, tally: _Tally, *,
                 share: bool) -> None:
        """Move one group's finished rollouts into it, replacing what cannot be admitted.

        A group stops taking rollouts once it is full or abandoned; its
        remaining samples are left for `_admit`'s final cancel.
        """
        stale = [sample for sample in group.live
                 if not sample.future.done() and self.acquisition.stale(sample, updates)]
        if stale:
            tally.cancelled += len(stale)
            self.acquisition.cancel(stale)
            group.live = [sample for sample in group.live if sample not in stale]
        finished = [(sample, None) for sample in group.live if sample.future.done()]
        for sample, cause in [*finished, *((sample, "stale") for sample in stale)]:
            if group.abandoned or len(group.done) >= self.groups:
                return
            if cause is not None:
                self._replace(group, sample, cause, tally)
                continue
            group.live.remove(sample)
            if sample.future.cancelled():
                self._replace(group, sample, "cancelled", tally)
            else:
                self._settle(entry, group, sample, sample.future.result(), updates, tally, share=share)

    def _settle(self, entry: _Entry, group: _Group, sample: _Sample, rollout: Session, updates: int,
                tally: _Tally, *, share: bool) -> None:
        """Admit one finished rollout into its group, or replace it."""
        if rollout.status in (Status.INFRA_ERROR, Status.CANCELLED):
            self._replace(group, sample, rollout.status.value, tally)
            return
        if rollout.status is Status.TRUNCATED and rollout.reward is None and self.truncation == "score":
            self._replace(group, sample, "unscored", tally)
            return
        versions = [call.version for call in rollout.calls]
        latest = max(versions, default=sample.submitted)
        if latest > updates:
            raise ValueError(f"the rollout reports weight version {latest} after update {updates}")
        if updates - min(versions, default=sample.submitted) > self.acquisition.lag:
            self._replace(group, sample, "stale", tally)
            return
        expected = entry.depth or 1
        for call in rollout.calls:
            if call.loop_passes is not None and call.loop_passes != expected:
                raise ValueError(f"the session drew at {call.loop_passes} passes, expected {expected}")
        # Its routing records read as the policy replays them before its group plans its rows (row 19904).
        if self._routing is not None:
            rollout = per_entry_routing(rollout, self._routing, entry.passes, capacity=self._capacity)
        group.done.append(dataclasses.replace(rollout, task=group.task.id, group=group.label,
                                              sample=sample.index, attempt=sample.attempt))
        # The future is done; its callback may still be on the resolving thread.
        finished = sample.finished[0] if sample.finished else time.perf_counter()
        group.latencies.append(finished - sample.started)
        if len(group.done) == self.groups:
            self._fit(entry, group, tally, share=share)

    def _fit(self, entry: _Entry, group: _Group, tally: _Tally, *, share: bool) -> None:
        """Admit a complete group when its chains fit the batch's rows beside those admitted before
        it; cut it otherwise.

        A group that cannot fit the rows on its own is refused with a
        ValueError: the rows are too few for the run, not for this batch.

        A session whose calls do not extend each other packs as one chain
        per call, so the rows a group needs are known only once it is done.
        """
        home = entry.packs or entry
        width, rows = self.acquisition.width, self.acquisition.rows(len(home.tasks), self.groups)
        # Read once: each admission plans the rows from the groups' plans, never their chains again.
        plan = planned(group.done, width, truncation=self.truncation, share=share,
                       first=sum(len(held.lengths) for held in home.plans))
        alone = planned_rows([plan], width)
        if alone > rows:
            raise ValueError(
                f"one group of task {group.task.id} needs {alone} rows of {width} ids, "
                f"more than rows={rows}; size rows for sessions whose calls split into chains"
            )
        if self.on_group_complete is not None:
            self.on_group_complete(group.task, tuple(group.done), entry.passes)
        if self.varied and not varies(group.done, truncation=self.truncation, credit=self.credit,
                                      overlong=self.overlong):
            tally.uniform += 1
            return
        if planned_rows([*home.plans, plan], width) <= rows:
            home.complete.append(group)
            home.plans.append(plan)
            return
        tally.cut += 1
        tally.cancelled += len(group.live)
        self.acquisition.cancel(group.live)
        group.live.clear()

    def _target(self, home: _Entry) -> int:
        """The groups a call admits: `admit`, or every task of its step's batch (`home`), of those that
        come of its real rows (`real_rows`)."""
        real = sum(group.real for group in home.groups)
        return real if self.admit is None else min(self.admit, real)

    def _admit(self, entry: _Entry, updates: int, tally: _Tally, *, share: bool) -> None:
        """Wait until the call's first entry holds its `_target` complete groups that fit, or `entry`
        has none left to complete, then cancel the rest of `entry`'s."""
        home = entry.packs or entry
        target = self._target(home)

        def pending() -> list[Future[Session]]:
            # The futures the admission waits on, none once it holds its target or has nothing to complete.
            pending = [group for group in entry.groups
                       if group.real and not group.abandoned and len(group.done) < self.groups]
            for group in pending:
                self._harvest(entry, group, updates, tally, share=share)
            pending = [group for group in pending if not group.abandoned and len(group.done) < self.groups]
            if len(home.complete) >= target or not pending:
                return []
            return [sample.future for group in pending for sample in group.live]

        try:
            self.acquisition.waited(pending)
        finally:
            # A repeat's samples, drawn with the batch's real rows where a collection draws them all, count
            # as none of its draws.
            leftover = [sample for group in entry.groups if group.real for sample in group.live]
            tally.cancelled += len(leftover)
            self.acquisition.cancel(leftover)
            for group in entry.groups:
                group.live.clear()

    def _counted(self, entries: Sequence[_Entry], step: int) -> None:
        """`entries`, the stream's next batches in order from the one training at `step`, each at the run's
        count of a looped model's passes at the step it trains at (`draws_passes`), where the run draws one
        (row 17616: a batch opened ahead as a further draw moved it drew at every pass)."""
        for offset, entry in enumerate(entries):
            self._drawn_at(entry, None if self._draw is None else self._draw(step + offset))

    def _drawn_at(self, entry: _Entry, passes: int | None) -> None:
        """`entry` drawn at `passes` (`_Entry.passes`): one an earlier call opened at another count (a batch
        opened ahead of a step a further draw has since moved) has its groups cancelled, drawn again at
        this count where it is opened."""
        depth = self._full_depth if passes is None else passes
        if entry.depth != depth:
            self.acquisition.cancel([sample for group in entry.groups for sample in group.live])
            entry.groups.clear()
        entry.passes, entry.depth = passes, depth

    def _admitted_groups(self, home: _Entry, tally: _Tally, drawn: int) -> list[_Group]:
        """The call's admitted groups, its first `_target` complete ones, none for a batch of no real row
        (a pool's share whose stream ran out); refused where none completed."""
        if not self._target(home):
            return []
        if not home.complete and tally.uniform:
            raise RuntimeError(
                f"no group of batch {home.serial} varied: the members of each of the {tally.uniform} "
                f"complete groups of the {drawn} batches it drew earned one return (varied); a batch of "
                "more tasks than admit=, or generation_batches= above 1, draws the groups that replace "
                "them")
        if not home.complete:
            raise RuntimeError(f"no group of batch {home.serial} completed: every one was abandoned")
        return home.complete[:self._target(home)]

    def draws_passes(self, draw: Callable[[int], int] | None) -> None:
        """Draw each batch at the fit's count of a looped model's passes at the step it trains at (`draw`,
        `dew.training.rollout.PassDrawing`): every group of it, a batch drawn further for it among them, and
        its rows' scoring, the rescoring and the step's microbatches at that count (`LOOP_PASSES`); at every
        pass where None, a fit that draws none."""
        self._draw = draw

    def reads_reference[LossT, EffectsT](self, objective: Objective[LossT, EffectsT],
                                       updates: int = 0) -> bool:
        """Whether a call for `objective` reads its reference (`reads_reference`, the average a run's state
        holds), which the trainer copies onto the devices it samples on for it alone
        (`dew.training.rollout.Referenced`)."""
        return reads_reference(objective, updates)

    def __call__[LossT, EffectsT](self, state: TrainState, batch: Batch, key: jax.Array,
                                  further: Callable[[], Batch | None] | None = None, *,
                                  objective: Objective[LossT, EffectsT]) -> dict[str, np.ndarray]:
        """The call's packed rollouts, drawn from `objective`, the one the step trains (its phase's,
        `dew.training.phase_passes`), which every use of a policy in the call reads: the collection, the
        proximal rescoring and the reward-side penalty, both a GRPO objective's. One update's further
        draws (`further`) read it too, the first read's phase."""
        if self.draws_further and further is None:
            raise ValueError("generation_batches above 1 draws further batches through the trainer's read of "
                             "its stream (further=), and this call was handed none")
        self._own_policy(objective)
        actor, subtree = _rollout_actor(objective)
        model = None if actor is None else actor.model
        self._routing = model if isinstance(model, RoutingEntries) else None
        engine = self.acquisition.objective.model if isinstance(self.acquisition, Asynchronous) else model
        self._capacity = engine if isinstance(engine, RoutingEntries) else None
        loop = model.loop if isinstance(model, Looped) else None
        self._full_depth = None if loop is None else loop.steps
        share = _objective_shares(objective, self.share)
        # Only the reward penalty changes advantages. The teacher also reads the reference
        # while scoring, without changing rewards.
        penalized = actor is not None and actor.reward_kl > 0
        mesh = mesh_of(state.variables)
        partition = DataPartition() if mesh is None else DataPartition.of(mesh)
        policy = (part(state.variables, subtree) if subtree is not None
                  and isinstance(self.acquisition, Asynchronous) else state.variables)
        snapshot = Snapshot(policy, int(state.step), int(state.updates), key, self._branch, objective)
        self.acquisition.begin(snapshot, partition)
        entries = _within(mesh, "rollout preparation", lambda: self.acquisition.entries(batch, self.tasks_of))
        # The call's batch and each opened ahead of it (`Asynchronous.entries`) at the step it trains at.
        self._counted(entries, snapshot.step)
        acquiring = self.acquisition.acquires(partition)
        rollouts, latencies, groups, tally, waited, drawn = self._admitted(
            mesh, entries, snapshot, partition, acquiring, further, share=share)
        self.acquisition.after_rollout()
        sampling = partition.reader == 0
        mine = rollouts if sampling else []
        # Estimate advantages once: skip during pack when `_penalized` or an outer estimator (PPO GAE)
        # owns the final advantages (row 19005).
        estimate_at_pack = self.estimates_advantages and not penalized
        whitening = (self._whitening(mesh, mine, None)
                     if self.estimator == "global" and estimate_at_pack else None)
        # A share's packing that fails (a support past its capacity) fails every process, not one.
        packed = _within(mesh, "rollout packing",
                         lambda: self._packed(entries[0], rollouts, whitening=whitening,
                                              share=share, estimate=estimate_at_pack) if sampling else {})
        if mesh is not None:
            packed = first_reader_batch(mesh, agreed_records(packed, self.support_capacity))
        # Decide proximal scoring once at the agreed packed-batch boundary so mixed multi-share batches
        # (e.g. one share with top-p support and one without) keep identical schemas across every rank.
        rescores = self.acquisition.rescores_for(actor, support=SUPPORT_KEY in packed,
                                                 updates=snapshot.updates)
        if rescores and actor is None:
            raise TypeError("the call rescores its rows, a policy objective's, and the step trains a "
                            f"{type(objective).__name__}")
        if rescores and actor is not None:
            packed.update(self._rescored(state, actor, packed, subtree))
        else:
            packed = _within(mesh, "rollout packing", lambda: (
                {**packed, OLD_LOG_PROBS_KEY: sampled_values(
                    packed, lambda index, call: _recorded(rollouts[index], call))}
                if sampling else packed))
            if mesh is not None:
                packed = first_reader_batch(mesh, packed)
        if actor is not None and actor.distills_at(0) and not actor.distills_at(snapshot.updates):
            # An expired teacher and missing training data are distinct.
            shape = (*packed[RESPONSE_MASK_KEY].shape, 0)
            packed[DISTILLED_SUPPORT_KEY] = np.empty(shape, np.int32)
            packed[TEACHER_LOG_PROBS_KEY] = np.empty(shape, np.float32)
        if penalized and actor is not None:
            packed = self._penalized(state, mesh, mine if sampling else None, packed, actor, subtree=subtree)
        if sampling:
            updates = snapshot.updates
            versions = [call.version for rollout in rollouts for call in rollout.calls]
            oldest = min(versions, default=updates)
            metrics = session_metrics(rollouts, packed, latencies=latencies, version=updates,
                                      truncation=self.truncation)
            record = SchedulerRecord(updates, oldest, updates - oldest, groups, dict(tally.resubmitted),
                                     tally.cancelled, tally.abandoned, tally.cut, waited, metrics)
            self.metrics = {**metrics, "lag": float(record.lag), "groups": float(groups),
                            "resubmitted": float(sum(record.resubmitted.values())),
                            "waited_seconds": waited, "uniform_groups": float(tally.uniform),
                            "generation_batches": float(drawn)}
            if self.log is not None:
                self.log(record)
        return packed

    def _rescored(self, state: TrainState, actor: GRPOObjective, packed: Mapping[str, np.ndarray],
                  subtree: str | None) -> dict[str, np.ndarray]:
        """The packed rows' proximal column under the step's weights, at the updates its loss reads its
        policy at (`Objective.progress`), `rescore_chunk` rows at a time; where the step distills its
        reference on its own top ids (`GRPOObjective.distills_at`), the reverse distillation's columns
        beside it, the frozen reference's scores over the student's top ids (`scored_rows_with_oprd`)."""
        progress = Progress(state.updates)
        if not actor.distills_at(int(state.updates)):
            return {OLD_LOG_PROBS_KEY: scored_rows(actor, state.variables, packed, progress, subtree=subtree,
                                                   chunk_rows=self.rescore_chunk)}
        if state.ema is None:
            raise ValueError("reverse distillation requires the frozen starting policy in the train state")
        teacher = state.averaged
        scored, top_ids, teacher_log_probs = scored_rows_with_oprd(
            actor, state.variables, teacher, packed, progress, subtree=subtree, chunk_rows=self.rescore_chunk)
        return {OLD_LOG_PROBS_KEY: scored, DISTILLED_SUPPORT_KEY: top_ids,
                TEACHER_LOG_PROBS_KEY: teacher_log_probs}

    def _admitted(self, mesh, entries: Sequence[_Entry], snapshot: Snapshot, partition: DataPartition,
                  acquiring: bool, further: Callable[[], Batch | None] | None, *, share: bool
                  ) -> tuple[list[Session], list[float], int, _Tally, float, int]:
        """This process's admitted rollouts for the call, their latencies, the group count, the tally,
        the wait and the data batches drawn. The call's first entry is its step's batch, whose rows
        every admitted group packs into; while its first reader is short of groups on some share, every
        process draws the stream's next batch (`further`), up to `generation_batches` in all, and admits
        from it too. A share's later reader opens what the first does and admits nothing: it trains on
        the first reader's rows."""
        home, tally, drawn = entries[0], _Tally(), 1
        acquisition = self.acquisition
        controlled = False
        if (isinstance(acquisition, Asynchronous) and isinstance(acquisition.weights, VLLMGenerateServer)
                and acquisition.weights.switches_passes):
            acquisition.weights.cohort(home.depth or 1, acquisition._finish_ahead)
            controlled = True
        admitting = acquiring and partition.reader == 0
        # The wait counts a synchronous collection, which opening an entry runs.
        began = time.perf_counter()

        def admitted(opened: Sequence[_Entry], drawn: int) -> None:
            # A batch drawn further samples from its own key, apart from the step's batch's draws.
            keyed = snapshot if drawn == 1 else dataclasses.replace(
                snapshot, key=jax.random.fold_in(snapshot.key, drawn - 1))
            for pending in opened:
                if controlled and pending.depth != home.depth:
                    break
                self.acquisition.open(pending, self.groups + self.oversample, keyed)
            if admitting:
                self._admit(opened[0], snapshot.updates, tally, share=share)
            else:
                self.acquisition.waited(list)

        def short() -> bool:
            return admitting and len(home.complete) < self._target(home)

        def drawn_entries(batch: Batch) -> list[_Entry]:
            opened = self.acquisition.entries(batch, self.tasks_of)
            opened[0].packs = home
            # Its rows train at its home's count, and each batch opened ahead of it a step sooner than an
            # earlier draw placed it, this one drawn into the call's step: each drawn so before any opens.
            self._drawn_at(opened[0], home.passes)
            self._counted(opened[1:], snapshot.step + 1)
            return opened

        opened: Sequence[_Entry] = entries
        while True:
            # A share's later reader admits nothing, and waits with every process on a server they step
            # together (`Asynchronous.waited`).
            admission = (functools.partial(admitted, opened, drawn) if acquiring
                         else functools.partial(self.acquisition.waited, list))
            _within(mesh, "rollout admission", admission)
            if drawn == self.generation_batches or not agreed_count("rollout draw", short, bool)[1]:
                break
            assert further is not None
            batch = further()
            if batch is None:
                break
            drawn += 1
            opened = _within(mesh, "rollout preparation", functools.partial(drawn_entries, batch))
        groups = _within(mesh, "rollout admission",
                         lambda: self._admitted_groups(home, tally, drawn) if admitting else [])
        if not admitting:
            return [], [], 0, _Tally(), time.perf_counter() - began, drawn
        waited = time.perf_counter() - began
        return ([rollout for group in groups for rollout in group.done[:self.groups]],
                [latency for group in groups for latency in group.latencies[:self.groups]],
                len(groups), tally, waited, drawn)

    def _whitening(self, mesh, rollouts: Sequence[Session], shaping: Mapping[int, Sequence[float]] | None
                   ) -> tuple[float, float]:
        """The `global` estimator's mean and deviation over the step's whole batch: this share's
        `centred_moments` pooled with every other share's, a later reader's counting none. Over a mesh
        every process calls it, in the order of its other coordination rounds."""
        moments = centred_moments(rollouts, truncation=self.truncation, credit=self.credit,
                                  overlong=self.overlong, shaping=shaping)
        if mesh is None:
            return pooled([moments])
        return pooled([Moments(**share) for share in from_every_process(dataclasses.asdict(moments))])

    def _penalized(self, state: TrainState, mesh, rollouts: Sequence[Session] | None,
                   packed: dict[str, np.ndarray], objective: GRPOObjective, *,
                   subtree: str | None = None) -> dict[str, np.ndarray]:
        """Score the frozen reference across the pool. Only first readers own sessions
        and write new advantages and KL-penalized token rewards (for both GRPO and PPO GAE, row 17805)."""
        if state.ema is None:
            raise ValueError("the rewards' reference penalty reads the frozen starting policy, and the "
                             "state holds none; build it from the objective that names the penalty")
        frozen = state.averaged
        # At the progress the proximal column is read at, so the penalty is nil where the weights are alike.
        reference = scored_rows(objective, frozen, packed, Progress(state.updates), subtree=subtree,
                                chunk_rows=self.rescore_chunk)

        def priced(rollouts: Sequence[Session], calls: SampledCalls, ratios: np.ndarray
                   ) -> dict[str, np.ndarray]:
            updated = dict(packed)
            if self.estimates_advantages:
                values = advantages(rollouts, self.estimator, truncation=self.truncation,
                                    credit=self.credit, overlong=self.overlong, shaping=shaping,
                                    whitening=whitening)
                updated[ADVANTAGES_KEY] = calls.placed(values)
            if TOKEN_REWARDS_KEY in packed:
                rewards = np.array(packed[TOKEN_REWARDS_KEY], np.float32, copy=True)
                rewards[calls.sampled] -= (objective.reward_kl * ratios).astype(np.float32)
                updated[TOKEN_REWARDS_KEY] = rewards
            return updated

        def kept() -> dict[str, np.ndarray]:
            return packed

        # A first reader prices the calls it owns; a later one owns none, and joins every round alike.
        shaping: Mapping[int, Sequence[float]] | None = None
        price: Callable[[], dict[str, np.ndarray]] = kept
        if rollouts is not None:
            calls = SampledCalls(packed)
            ratios = calls.sampled_ratios(reference)
            price = functools.partial(priced, rollouts, calls, ratios)
            if self.estimates_advantages:
                shaping = calls.penalties(rollouts, ratios, objective.reward_kl)
        whitening = (self._whitening(mesh, rollouts or [], shaping)
                     if self.estimates_advantages and self.estimator == "global" else None)
        packed = _within(mesh, "reference penalty", price)
        return packed if mesh is None else first_reader_batch(mesh, packed)

    def _packed(self, entry: _Entry, rollouts: Sequence[Session], *,
                whitening: tuple[float, float] | None = None,
                share: bool | None = None,
                estimate: bool = True) -> dict[str, np.ndarray]:
        """The admitted rollouts packed into this call's rows; proximal likelihoods are attached
        uniformly after cross-rank schema agreement (`sampled`)."""
        packed = pack(rollouts, self.acquisition.width,
                      rows=self.acquisition.rows(len(entry.tasks), self.groups),
                      estimator=self.estimator, truncation=self.truncation, credit=self.credit,
                      support_capacity=self.support_capacity, overlong=self.overlong, whitening=whitening,
                      share=self.share if share is None else share, estimate=estimate)
        if entry.passes is not None:
            # Every row at the count its groups drew at, which its scoring and its step's microbatches read.
            packed[LOOP_PASSES] = np.full(rows_of(packed), entry.passes, np.int32)
        return packed


def _recorded(rollout: Session, call: int) -> tuple[float, ...]:
    """The raw likelihoods call `call` of `rollout` recorded."""
    likelihoods = rollout.calls[call].raw_log_probs
    if likelihoods is None:
        raise ValueError(f"call {call} of {rollout.task}/{rollout.group}/{rollout.sample} recorded no raw "
                         "likelihoods, which a synchronous collection's proximal policy reads")
    return likelihoods


__all__ = ["Asynchronous", "Publisher", "RolloutScheduler", "SchedulerRecord", "Synchronous",
           "task_ids"]
