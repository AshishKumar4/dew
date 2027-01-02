"""What a fit sums between its logs and between its checkpoints.

Every step adds its loss, its finiteness, its analytical work and its
optimizer commit to counters that stay on the devices, in one dispatch, so
the step loop never waits on a number. At its logging cadence the loop takes
a log (`Taken`) and reads it once the next step is dispatched, and restarts
the counters each cadence owns.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import math
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew._coordination import Produced
from dew.batch import CONSUMED_COUNT, TOKENS, TRAINING_FLOPS, Batch, ConsumedCount, Settled
from dew.checkpoints._step_records import (
    COMMITTED_TOKENS,
    CONSUMED_COMMITTED,
    CONSUMED_EXAMPLES,
    DISPATCHED_MICROBATCHES,
)
from dew.data.dataset import rows_of
from dew.nn.kernels.generation import gpu_target
from dew.nn.kernels.options import program
from dew.nn.precision import at_least_fp32
from dew.optim_schedules import learning_rate
from dew.state import Count, TrainState
from dew.telemetry.instrumentation import (
    CountedFlops,
    StepFlops,
    compilation_cache_counts,
    model_flops_utilization,
    summed_flops,
)
from dew.training.diloco import rated
from dew.training.display import EXAMPLES_CONSUMED_SCALAR, TrainingDisplay
from dew.training.inspection import Summaries, logged
from dew.training.transaction import Committed

if TYPE_CHECKING:
    from jax.sharding import Mesh

# Consecutive non-finite losses that stop a run.
BAD_LOSS_STEPS = 5


def committed_tokens(control: Mapping) -> int:
    """Read a phase boundary without consuming the interval's clock. Legacy `tokens` includes
    rejected attempts and partial updates and cannot supply this value."""
    if "tokens" in control:
        raise ValueError("this checkpoint counts every step's tokens under 'tokens', a field runs wrote "
                         f"before they counted their committed updates' ({COMMITTED_TOKENS!r}); resume it "
                         "under the Dew release that wrote it, or train afresh from its weights")
    return int(control.get(COMMITTED_TOKENS, 0))


class Streak(NamedTuple):
    """What steps that were not finite left since a check (`Interval.streak`): `counts`, the longest run of
    them, the first layer a backward walk met a gradient not finite at (-1 for none), the first such step's
    place among the steps since the check (from 1, 0 for none) and those steps' count; `values`, that step's
    loss and gradient norm."""

    counts: jax.Array
    values: jax.Array


class Book(NamedTuple):
    """The loop's device-side counters.

    `loss` sums the loss since the last checkpoint. `bad_run` is the current
    streak of non-finite losses and `worst_bad_run` the longest since the last
    check. `tokens` sums real tokens committed since the fit began. `training`,
    `norms` and `commits` sum the analytical FLOPs, gradient norms and commit
    count since the last log. `scored` sums the real tokens every step
    since the last log scored, committed or not: the steps' share of the tokens
    they computed (`Interval.computed`) is that.
    """

    loss: jax.Array
    bad_run: jax.Array
    worst_bad_run: jax.Array
    training: jax.Array
    tokens: jax.Array
    norms: jax.Array
    commits: jax.Array
    scored: jax.Array
    unfinite_layer: jax.Array
    """The first layer the latest step updating in its backward met a gradient not finite at in its walk
    (`dew.training.transaction.Applied.unfinite_layer`), since the last check, -1 for none."""
    stepped: jax.Array
    """The steps counted since the last check."""
    first_bad: jax.Array
    """The first step since the last check whose loss or gradient norm was not finite, by its place among
    them (`stepped`, from 1), 0 for none."""
    bad_loss: jax.Array
    bad_norm: jax.Array
    """That step's loss and gradient norm, which the check names (`checked_finite`)."""
    broken: jax.Array
    """The first step since the last check whose committed state holds a value not finite (a scaled step's
    update overflowed it, `Committed.unfinite_state`), by its place among them, 0 for none."""
    broken_state: jax.Array
    """That step's first such leaf and their count (`unfinite_state`), -1 and 0 for none."""
    closed: jax.Array
    """The last step since the last log that committed an update, by its place among them (`stepped`, from
    1), 0 for none; beside it the commits, the work and the real tokens scored (`commits`, `training`,
    `scored`) through it, which a log of a run whose update pools several steps rates (`Taken.closed`)."""
    closed_commits: jax.Array
    closed_training: jax.Array
    closed_scored: jax.Array
    rejected: jax.Array
    """The first step since the last check rejected by post-`DeviceStep` learner admission
    (`Committed.admitted`, row 18804), by its place among them (`stepped`, from 1), 0 for none."""
    stated: jax.Array
    """The steps since the last checkpoint whose loss `loss` sums: those that state one (`Committed.stated`),
    every step but a tick before its commit of a window that defers its forwards."""


def _zeros(loss: jax.Array | jax.ShapeDtypeStruct) -> tuple[np.ndarray, ...]:
    """A fresh interval's counters (`Book`'s fields) for a step whose loss is `loss`, on the host."""
    dtype = at_least_fp32(loss.dtype)
    return (np.zeros((), dtype), np.zeros((), np.int32), np.zeros((), np.int32), np.zeros((), dtype),
            np.zeros((2,), np.uint32), np.zeros((), dtype), np.zeros((), np.int32), np.zeros((2,), np.uint32),
            np.full((), -1, np.int32), np.zeros((), np.int32), np.zeros((), np.int32), np.zeros((), dtype),
            np.zeros((), dtype), np.zeros((), np.int32), np.array([-1, 0], np.int32), np.zeros((), np.int32),
            np.zeros((), np.int32), np.zeros((), dtype), np.zeros((2,), np.uint32), np.zeros((), np.int32),
            np.zeros((), np.int32))


def fresh_book(loss: jax.Array) -> Book:
    """Return the counters a fresh logging interval starts from, on the device the step returns `loss` on.

    Counters on any other device would move to the step's devices at every count,
    and `bookkeep` would compile again.
    """
    return Book(*jax.device_put(_zeros(loss), loss.sharding))


def book_shapes(loss: jax.ShapeDtypeStruct) -> Book:
    """`fresh_book`'s counters as shapes, for a step whose loss is the shape `loss`: what a run compiled
    ahead compiles `bookkeep` over (`dew.training.ahead.started`)."""
    return Book(*jax.tree.map(
        lambda zero: jax.ShapeDtypeStruct(zero.shape, zero.dtype, sharding=loss.sharding), _zeros(loss)))


def booked(book: Book, fresh: Book, loss: jax.Array, finite: jax.Array, committed: Committed | None,
           aux: Mapping[str, jax.Array]) -> tuple:
    """`bookkeep`'s arguments for a step's results, its counters `book` and those of a fresh interval
    `fresh`: a run's tokens are its committed updates' (`Committed.tokens`); a step of one's own
    (`Trainer(step=)`), which reports no commit, is its own update."""
    tokens = aux.get(TOKENS, fresh.tokens) if committed is None else committed.tokens
    return (book, loss, finite, committed, aux.get(TRAINING_FLOPS, fresh.training), tokens,
            aux.get(TOKENS, fresh.scored))


@program
def streak_of(book: Book) -> Streak:
    """What `book`'s steps that were not finite left (`Streak`), on the devices, one program: a run's start
    compiled ahead holds it (`dew.training.ahead`), so its first check compiles nothing."""
    return Streak(jnp.stack([book.worst_bad_run, book.unfinite_layer, book.first_bad, book.stepped,
                             book.broken, *book.broken_state, book.rejected]),
                  jnp.stack([book.bad_loss, book.bad_norm]))


@program
def bookkeep(book: Book, loss: jax.Array, finite: jax.Array, committed: Committed | None, training=0.0,
             tokens=(0, 0), scored=(0, 0)) -> Book:
    """Advance the loop's counters for one step in a single dispatch.

    Loss counters and commit telemetry advance together, without reading
    either on the host between logging ticks.
    """
    bad_run = jnp.where(finite, 0, book.bad_run + 1)
    dtype = at_least_fp32(loss.dtype)
    norms, commits, layer = book.norms, book.commits, book.unfinite_layer
    norm = jnp.full((), jnp.nan, dtype)
    if committed is not None:
        commits = commits + committed.count
        if committed.norm is not None:  # A custom step's own update states none (`Committed.norm`).
            norm = committed.norm.astype(dtype)
            norms = norms + norm
        if committed.unfinite_layer is not None:
            layer = jnp.where(committed.unfinite_layer >= 0, committed.unfinite_layer, layer)
    # The first step not finite since the last check, by its place, and what it read (`checked_finite`).
    stepped = book.stepped + 1
    first = ~finite & (book.first_bad == 0)
    # The first step that left its state not finite, and which of it (`Committed.unfinite_state`).
    held = None if committed is None else committed.unfinite_state
    broke = jnp.asarray(a=False) if held is None else (held[1] > 0) & (book.broken == 0)
    work, read = book.training + training, Count.add(book.scored, scored)
    # The counts through the latest step that committed an update (`Book.closed`).
    commit = jnp.asarray(a=False) if committed is None else committed.count > 0
    rejected = (jnp.asarray(a=False) if committed is None or committed.admitted is None
                else (~committed.admitted) & (book.rejected == 0))
    stated = jnp.asarray(a=True) if committed is None or committed.stated is None else committed.stated
    return Book(book.loss + jnp.where(stated, loss.astype(dtype), 0), bad_run,
                jnp.maximum(book.worst_bad_run, bad_run),
                work, Count.add(book.tokens, tokens), norms, commits, read, layer.astype(jnp.int32),
                stepped, jnp.where(first, stepped, book.first_bad),
                jnp.where(first, loss.astype(dtype), book.bad_loss), jnp.where(first, norm, book.bad_norm),
                jnp.where(broke, stepped, book.broken),
                book.broken_state if held is None else jnp.where(broke, held, book.broken_state),
                jnp.where(commit, stepped, book.closed),
                jnp.where(commit, commits, book.closed_commits).astype(book.closed_commits.dtype),
                jnp.where(commit, work, book.closed_training).astype(book.closed_training.dtype),
                jnp.where(commit, read, book.closed_scored),
                jnp.where(rejected, stepped, book.rejected),
                book.stated + stated.astype(book.stated.dtype))


class _Watch:
    """How far an interval's watching thread has noted the steps handed to it (`Interval.noted`), and the
    condition a log's read waits on for it (`Interval.awaited`)."""

    def __init__(self) -> None:
        self.through = -1
        # The latest step handed to the thread (`Interval.watched_step`), which a log's take snapshots.
        self.handed = -1
        self.turned = threading.Condition()


type Counted = collections.Counter[CountedFlops]
"""Steps' work as the calls of each counted program they ran (`Interval.flops`)."""


@dataclasses.dataclass
class Interval:
    """What `fit` sums between logs and between checkpoints.

    `book` holds the device-side counters (`Book`). They move together in one
    dispatch; the host reads them at the logging cadence, once the step after
    the log is queued (`Taken`), never blocking the step loop on a result.
    The first step places them where its loss is, and `fresh` keeps them at
    zero there, for a counter's restart to reuse rather than build again.
    `tokens_before_log` is the real tokens of the runs before this fit.
    `book.tokens` counts the fit's commits across intervals. `logged_tokens`
    holds that count at the previous log, so no log dispatches a sum.
    `steps` counts since the last checkpoint, the rest since the last log.
    The records and FLOPs are summed per step rather than taken off the
    dataset's batch, so a ramped interval reports the records it read and
    their FLOPs. `model_counted` and `tokens_counted` say whether a step
    since the last log reported its analytical work and real tokens, and
    `normed` whether one stated its commit's gradient norm (`Committed.norm`).
    `rollout_seconds` is the time spent sampling, logged under
    train/rollout_seconds when a rollout is set, and `rollout_copied` the bytes its
    rollouts copied of the run's host-held weights onto a device (`rollout.on_devices`), logged
    under train/rollout_copied_gib where they copied any (a run whose devices hold its weights copies
    none). `waited` is the time the
    loop spent waiting on its next batch and `compiling` the time it spent
    compiling the step for a shape it had not met, both in seconds, since
    the last log. `compiles` counts StepCompiled records over the whole fit,
    so logging and checkpointing never reset it."""

    last_log_time: float
    last_saved: int | None
    tokens_before_log: int = 0
    resumable: int | None = None
    """The step of the last checkpoint a resume can read, its whole state (`Checkpoints.latest`, a local
    copy's too), where `last_saved`, the persistent store's last, may be a save of weights alone."""
    logged_tokens: jax.Array | None = None
    book: Book | None = None
    fresh: Book | None = None
    steps: int = 0
    since_log: int = 0
    samples: int = 0
    computed: int | None = 0
    """The tokens the steps since the last log computed, each its rows' (`Objective.row_tokens`, read from
    the batch's shape), padding included; None where a step's rows declare none."""
    flops: Counted | None = dataclasses.field(default_factory=collections.Counter)
    """The calls of each counted program the steps since the last log ran (`CountedFlops`), which the log sums
    (`summed_flops`); None once a step's work was unknown."""
    model_counted: bool = False
    tokens_counted: bool = False
    normed: bool = False
    rollout_seconds: float = 0.0
    rollout_copied: int = 0
    kept_paths: tuple[str, ...] = ()
    """The leaves of the run's kept state (`dew.nn.finite.checked`) by their paths, in their
    order, by which a stop names one not finite (`checked_finite`)."""
    skips_nonfinite: bool = False
    """Whether the run drops a step that is not finite, stopping only after `BAD_LOSS_STEPS` in a row: one
    that skips such steps (`Trainer(skip_nonfinite=True)`) or holds a dynamic loss scale, whose
    overflowing steps back it off; one that takes such a step as formed stops at the first
    (`checked_finite`)."""
    waited: float = 0.0
    compiling: float = 0.0
    compiles: int = 0
    step_misses: int | None = None
    """The programs this fit's host steps compiled past their startup passes (`HostRun`), every HostRun the
    fit steps on counted (a phase planned afresh among them); None for a fit whose steps are no host's,
    which logs none."""
    inspected: tuple[jax.Array, Summaries] | None = None
    """The latest sampled commit's count and summaries since the last log (`Committed.inspected`)."""
    stated: jax.Array | None = None
    """Whether the latest step stated its loss and metrics (`Committed.stated`), None where every step
    does."""
    consumed: int = 0
    """The examples the run's dispatched batches consumed, the runs before this fit's included, as the host
    counted each batch (`dew.batch.ConsumedCount`): what its cadences and pause of examples read, the
    same as its state's clock (`TrainState.consumed`) without a read off the devices."""
    microbatches: int | None = None
    """The microbatches the run dispatched, the runs before this fit's included, rejected attempts among
    them, as the host counted them: the global position of the next, which a run drawing its looped model's
    pass count per microbatch draws at (`dew.training.phase_passes.SampledPasses`); None where it draws
    none, or a checkpoint counted none."""
    consumed_before: int = 0
    """`consumed` before the latest step."""
    consumed_committed: int = 0
    """`consumed` at the run's last update boundary (`FitRun.committed_examples`)."""
    watched: collections.deque[tuple[int, Settled]] = dataclasses.field(default_factory=collections.deque)
    """The taken steps whose loss was not computed at their take, in order, which the loop looks at as it
    steps until it sees each done (`seen`)."""
    finished: dict[int, float] = dataclasses.field(default_factory=dict)
    """When the loop first saw each watched step done, until its log's read takes it (`Taken.read`)."""
    read_through: int = -1
    """The step of the last log the writer read, whose watched steps need no time (`seen`)."""
    noting: threading.Lock = dataclasses.field(default_factory=threading.Lock, repr=False, compare=False)
    """Held by the loop as it notes a step done (`seen`) and by the writer's reader as it ends a log's
    interval (`retired`), so a step is noted before its log's read ends the interval or not at all."""
    watching: Callable[[int, Settled], None] | None = dataclasses.field(default=None, repr=False,
                                                                          compare=False)
    """Where each watched step is handed as the loop watches it (`LogWriter.watch`): a thread that waits on
    each in order and notes when it finished (`noted`), so no commit finishes unseen between the loop's last
    look and its log's read (row 15784); None where nothing watches."""
    watch: _Watch = dataclasses.field(default_factory=_Watch, repr=False, compare=False)
    """How far that thread has noted the steps handed to it, shared by every copy of the interval."""
    window: int = 1
    """The steps an update pools (its accumulation times its split). Past one, the loop watches every step
    (`seen`) and keeps each step's counts since the last log (`tallies`), so a log rates whole update
    windows alone (`Taken.closed`, row 15749)."""
    tallies: list[Tally] = dataclasses.field(default_factory=list)
    """The host's counts since the last log through each of its steps, where an update pools several."""

    def seen(self, through: int = -1) -> None:
        """Note when the loop first sees each watched step done (`watched`, `finished`): a look at the
        earliest, which never waits, then at each after it, as the devices finish steps in order; each
        step `through` a step seen done is done with it."""
        while self.watched and (self.watched[0][0] <= through or self.watched[0][1].is_ready()):
            step, _ = self.watched.popleft()
            self._finished_at(step, time.time())

    def _finished_at(self, step: int, when: float) -> None:
        """Note `step` finished by `when`, the earliest time any look saw it (the loop's, `seen`, or the
        watching thread's, `noted`), unless its log's read ended its interval first (`retired`)."""
        with self.noting:
            if step > self.read_through:
                self.finished[step] = min(when, self.finished.get(step, when))

    def noted(self, step: int, when: float) -> None:
        """Note that watched `step` finished at `when` (`watching`'s thread), the earlier of it and the
        loop's own look (`seen`)."""
        self._finished_at(step, when)
        with self.watch.turned:
            self.watch.through = max(self.watch.through, step)
            self.watch.turned.notify_all()

    def awaited(self, step: int) -> None:
        """Wait until the watching thread has noted watched `step` (`noted`); at once where nothing
        watches."""
        if self.watching is not None:
            with self.watch.turned:
                self.watch.turned.wait_for(lambda: self.watch.through >= step)

    def watched_step(self, step: int, loss: Settled) -> None:
        """Watch `step`, its loss not computed at its take: the loop looks at it as it steps (`seen`) and
        the watching thread waits on it (`watching`)."""
        self.watched.append((step, loss))
        if self.watching is not None:
            self.watch.handed = step
            self.watching(step, loss)

    def retired(self, step: int) -> tuple[float, dict[int, float]]:
        """When the log of `step`, read on the writer's reader, ends its interval: now, or where the loop
        first saw its step done (`seen`), whichever came first; no later step is noted for it after. Beside
        it, when the loop first saw each earlier step done, which it noted since the last read."""
        with self.noting:
            self.read_through = step
            seen = self.finished.pop(step, None)
            earlier = {at: when for at, when in self.finished.items() if at < step}
            for at in earlier:
                del self.finished[at]
            return time.time() if seen is None else min(time.time(), seen), earlier

    def count(self, batch: Batch, flops: CountedFlops | None, loss: jax.Array, finite: jax.Array,
              committed: Committed | None, aux: Mapping[str, jax.Array] | None = None,
              computed: int | None = None, step: int = 0) -> None:
        """Add one step, `step`: its records, its FLOPs, its loss, its optimizer commit, its consumed
        examples and the tokens it `computed` (`TokenClock.stepped`), None where its rows declare none; where
        an update pools several steps, its counts since the last log kept (`tallies`) and its loss watched,
        so a log sees where it finished (`seen`)."""
        held = batch.get(CONSUMED_COUNT)
        self.consumed_before = self.consumed
        self.consumed += held.examples if isinstance(held, ConsumedCount) else 0
        self.since_log += 1
        self.steps += 1
        self.samples += rows_of(batch)
        self.computed = None if self.computed is None or computed is None else self.computed + computed
        # The loop's own counter, counted in place: a log takes it whole and starts another (`take`), and a
        # pooled update's tally holds a copy of it through its step (row 20837).
        if flops is None:
            self.flops = None
        elif self.flops is not None:
            self.flops[flops] += 1
        if self.book is None:
            self.book = self.fresh = fresh_book(loss)
        aux = {} if aux is None else aux
        self.model_counted |= TRAINING_FLOPS in aux
        self.tokens_counted |= TOKENS in aux
        self.normed |= committed is not None and committed.norm is not None
        self.stated = None if committed is None else committed.stated
        assert self.fresh is not None
        if committed is not None and committed.inspected is not None:
            # The latest sample that committed: a sampled step whose window did not commit holds zeros,
            # which keep the one before, chosen on the device, the whole vector at once.
            sampled = (committed.count, committed.inspected)
            self.inspected = sampled if self.inspected is None else latest(sampled, self.inspected)
        self.book = bookkeep(*booked(self.book, self.fresh, loss, finite, committed, aux))
        if self.window > 1 and committed is not None:
            self.tallies.append(Tally(self.since_log, self.samples, self.computed,
                                      None if self.flops is None else collections.Counter(self.flops),
                                      self.waited, self.compiling))
            if isinstance(loss, Settled):
                self.watched_step(step, loss)
            self.seen()

    def streak(self) -> Streak | None:
        """What steps that were not finite since the last call left, on the devices (`Streak`), and start it
        over; None before the first step."""
        if self.book is None or self.fresh is None:
            return None
        book, fresh = self.book, self.fresh
        self.book = book._replace(worst_bad_run=fresh.worst_bad_run, unfinite_layer=fresh.unfinite_layer,
                                  first_bad=fresh.first_bad, stepped=fresh.stepped, broken=fresh.broken,
                                  broken_state=fresh.broken_state, rejected=fresh.rejected)
        return streak_of(book)

    def check_finite(self, step: int, display: TrainingDisplay) -> None:
        """Check the steps since the last check now (`checked_finite`): the loop checks at its logging
        cadence as it reads a log (`Taken`), and this is the check at the end of a run."""
        streak = self.streak()
        if streak is not None:
            checked_finite(on_host(streak, step), step, display, skips=self.skips_nonfinite,
                           kept=self.kept_paths)

    def branched(self) -> Interval:
        """A fresh interval for a branch off the run (a cooldown's), its tokens before its log this one's and
        its dispatched microbatches this one's, which a sampled pass count draws on from."""
        return Interval(time.time(), None, tokens_before_log=self.real_tokens, microbatches=self.microbatches)

    @classmethod
    def resumed(cls, control: dict, *, last_saved: int | None, resumable: int | None,
                skips_nonfinite: bool = False, kept_paths: tuple[str, ...] = (), window: int = 1) -> Interval:
        """Take the saved clocks, leaving the stop rule's state in `control`: `resumable` the step the run
        continues, `last_saved` it where the persistent store holds it (a local copy alone, None)."""
        tokens = committed_tokens(control)
        control.pop(COMMITTED_TOKENS, None)
        consumed = int(control.pop(CONSUMED_EXAMPLES, 0))
        committed = int(control.pop(CONSUMED_COMMITTED, consumed))
        dispatched = control.pop(DISPATCHED_MICROBATCHES, None)
        return cls(time.time(), last_saved=last_saved, tokens_before_log=tokens,
                   resumable=resumable, consumed=consumed, consumed_before=consumed,
                   consumed_committed=committed, skips_nonfinite=skips_nonfinite, kept_paths=kept_paths,
                   microbatches=None if dispatched is None else int(dispatched), window=window)

    def consumption(self, examples: int | None) -> dict[str, float]:
        """The examples a run on the examples clock (bounded to `examples`) has consumed, as its log
        reports them beside its committed tokens (`train/examples_consumed`); none for another run."""
        return {} if examples is None else {EXAMPLES_CONSUMED_SCALAR: float(self.consumed)}

    @property
    def token_control(self) -> dict[str, int]:
        """The clocks a checkpoint keeps (`Checkpoints.control`): the committed updates' real tokens, the
        examples consumed where the run counts them, and the microbatches dispatched where it draws a pass
        count per microbatch."""
        consumed = ({CONSUMED_EXAMPLES: self.consumed, CONSUMED_COMMITTED: self.consumed_committed}
                    if self.consumed else {})
        dispatched = {} if self.microbatches is None else {DISPATCHED_MICROBATCHES: self.microbatches}
        return {COMMITTED_TOKENS: self.real_tokens, **consumed, **dispatched}

    @property
    def real_tokens(self) -> int:
        """Lifetime real tokens: the runs before this fit's, its logged
        intervals' and the current interval's, read from the devices."""
        return self.clocked(None)[0]

    def clocked(self, pending: jax.Array | None) -> tuple[int, int]:
        """The lifetime real tokens (`real_tokens`) and the tokens an update's open window holds
        (`pending`, `TrainState.pending_tokens`; 0 for none), in one read off the devices."""
        counted = self.book.tokens if self.tokens_counted and self.book is not None else self.logged_tokens
        read, held = jax.device_get((counted, pending))
        return (self.tokens_before_log + (0 if read is None else Count.host(read)),
                0 if held is None else Count.host(held))

    def take(self, step: int, loss: jax.Array, aux: Mapping[str, jax.Array], accepted: jax.Array,
             copies: tuple[jax.Array | None, jax.Array | None],
             rollout: Mapping[str, Number | float], statistics: Mapping[str, float]) -> Taken:
        """Take the log of the interval ending at `step` without waiting on
        the devices, and start the next interval's counts; `copies` are the
        learning rate and loss scale, copied off the state the next step
        donates (`held`), and `statistics` the data's, read on the host as
        they stand at the step."""
        streak, book = self.streak(), self.book
        rate, scale = copies
        counted = book if self.tokens_counted else None
        reading = Reading(loss, aux, accepted, streak, rate, scale, rollout,
                          None if book is None else (book.norms if self.normed else None, book.commits),
                          book.training if self.model_counted and book is not None else None,
                          None if counted is None else (counted.tokens, self.logged_tokens),
                          statistics, self.inspected, None if counted is None else counted.scored,
                          (book.closed, book.closed_commits, book.closed_training, book.closed_scored)
                          if self.tallies and book is not None else None, self.stated)
        # The copies to the host begin now, so the log's read waits on nothing but the step itself.
        for leaf in jax.tree.leaves(reading):
            if isinstance(leaf, jax.Array):
                leaf.copy_to_host_async()
        self.seen()
        done = None
        if isinstance(loss, Settled):
            if loss.is_ready():
                # Every watched step before it finished first, noted no later than it.
                self.seen(through=step)
                done = time.time()
            elif not self.watched or self.watched[-1][0] != step:
                self.watched_step(step, loss)
        taken = Taken(step, self, dataclasses.replace(self), reading, done, tuple(self.tallies),
                      self.watch.handed if self.watching is not None else -1)
        self.tallies = []
        if counted is not None:
            self.logged_tokens = counted.tokens
        self.since_log, self.samples, self.computed = 0, 0, 0
        self.flops, self.rollout_seconds, self.waited, self.compiling = collections.Counter(), 0.0, 0.0, 0.0
        self.rollout_copied = 0
        self.model_counted = self.tokens_counted = self.normed = False
        self.inspected = None
        if book is not None and self.fresh is not None:
            fresh = self.fresh
            self.book = book._replace(training=fresh.training, norms=fresh.norms,
                                      commits=fresh.commits, scored=fresh.scored, closed=fresh.closed,
                                      closed_commits=fresh.closed_commits,
                                      closed_training=fresh.closed_training,
                                      closed_scored=fresh.closed_scored)
        return taken

    def saved(self, step: int, *, resumable: bool = True) -> None:
        """Start the next checkpoint interval after the one saved at `step`, a step a resume can read
        where `resumable`."""
        self.last_saved = step
        if resumable:
            self.resumable = step
        self.counted_afresh()

    def counted_afresh(self) -> None:
        """Count the next checkpoint's steps and loss from here (`saved`)."""
        self.steps = 0
        if self.book is not None and self.fresh is not None:
            self.book = self.book._replace(loss=self.fresh.loss, stated=self.fresh.stated)


@dataclasses.dataclass
class TokenClock:
    """The committed-token clock as a fit's loop reads it (`dew.training._fit.FitPlan.committed`): `read`,
    the count at its last read off the devices (`Interval.clocked`), and `bound`, above any count the
    steps since can have brought it to, so the loop reads it again only where that reaches what a
    budget, a cadence or a schedule reads next, and otherwise dispatches each step without waiting on
    the last.

    Committed tokens grow only by what an update's window held: `held` is the tokens the window open at
    the last read held then, read with the count (`Accumulation.tokens`), and the most each step since
    can add, its rows' tokens (`Objective.row_tokens`). So the bound holds however the windows fall, a
    resumed run's restored window, a ramp's or a schedule's dropped one included. A step of no declared
    tokens leaves it unknown (None) until the next read."""

    read: int = 0
    held: int | None = 0
    """The most the window open at the last read and the steps since can commit; None where unknown."""

    @property
    def bound(self) -> int | None:
        """The most the committed tokens can be after the latest step, or None where unknown."""
        return None if self.held is None else self.read + self.held

    def stepped(self, per_row: int | None, rows: int) -> int | None:
        """Count a step of `rows` rows, each committing at most `per_row` tokens, None where they declare
        none; the tokens the step computes, those rows' (`Interval.count`), or None."""
        computed = None if per_row is None else per_row * rows
        self.held = None if self.held is None or computed is None else self.held + computed
        return computed

    def reread(self, read: int, pending: int) -> None:
        """Take `read`, the committed tokens off the devices after the latest step, and `pending`, those
        of the window then open."""
        self.read, self.held = read, pending


@program
def latest(sampled: tuple[jax.Array, Summaries], kept: tuple[jax.Array, Summaries]
           ) -> tuple[jax.Array, Summaries]:
    """The latest sample that committed, as a commit count and its summaries: `sampled`, a step's, where
    its window committed, else `kept`, the one before, chosen on the device, the whole vector at once."""
    fresh = sampled[0] > 0
    return jax.tree.map(lambda new, old: jnp.where(fresh, new, old), sampled, kept)


@functools.partial(program, static_argnames="grouped")
def held(rate: jax.typing.ArrayLike | None, scale: jax.Array | None,
         grouped: bool = False) -> tuple[jax.Array | None, jax.Array | None]:
    """Copies, in device memory, of the learning rate and the loss scale a
    log reads from the state, the first group's rate of a run whose groups
    each hold theirs (`grouped`, DiLoCo's), every group's alike. The next
    step donates that state, and a donated buffer is gone once the step is
    dispatched, however long the log waits to be read."""
    def copied(leaf: jax.typing.ArrayLike) -> jax.Array:
        return jnp.copy(jax.device_put(jnp.asarray(leaf), jax.memory.Space.Device))
    if grouped and rate is not None:
        rate = jnp.asarray(rate)[0]
    return None if rate is None else copied(rate), None if scale is None else copied(scale)


def copied(state: TrainState) -> tuple[jax.Array | None, jax.Array | None]:
    """`held`'s copies of the learning rate `state`'s optimizer state holds
    (`dew.optim_schedules.learning_rate`, under DiLoCo its groups') and its loss scale, which a log reads:
    the run's call and a run compiled ahead's alike (`dew.training.ahead.started`)."""
    rate, scale = learning_rate(rated(state)), None if state.scale is None else state.scale.scale
    if rate is None and scale is None:
        return None, None
    return held(rate, scale, grouped=state.inner is not None)


Number = jax.Array | np.ndarray
"""One number a log reads: on the devices until the read, on the host after it."""


class Reading(NamedTuple):
    """What a log reads from the devices, as they stood at its step: the
    step's loss, aux and acceptance, the longest non-finite streak, the rate
    and loss scale, the rollout's report, the interval's committed gradient
    norms and commits, analytical work and real tokens, and the data's
    statistics, already on the host."""

    loss: Number
    aux: Mapping[str, Number]
    accepted: Number
    streak: Streak | None
    """What steps that were not finite left since the last check (`Interval.streak`)."""
    rate: Number | None
    scale: Number | None
    rollout: Mapping[str, Number | float]
    committed: tuple[Number | None, Number] | None
    """The interval's committed gradient norms, None where its steps state none (`Interval.normed`), and its
    commits; None before any step."""
    training: Number | None
    tokens: tuple[Number, Number | None] | None
    """The fit's committed counts at this log and its predecessor, absent before the first."""
    statistics: Mapping[str, float]
    inspected: tuple[Number, Summaries] | None = None
    """The latest sampled commit since the last log, its commit count and summaries, or None."""
    scored: Number | None = None
    """The real tokens every step since the last log scored, committed or not (`Book.scored`), or None."""
    closed: tuple[Number, Number, Number, Number] | None = None
    """Where an update pools several steps, the last of the log's steps that committed one and the commits,
    work and tokens scored through it (`Book.closed`); None on another run."""
    stated: Number | None = None
    """Whether the log's step stated its loss and metrics (`Committed.stated`), None where every step does: a
    step that states none logs neither, no value standing in for them."""


class Taken(NamedTuple):
    """One logging interval, taken at its last step, `step`, and read on the
    host by the run's log writer (`LogWriter`), off the step loop.

    Reading a step's numbers waits for that step, and read before the next
    step was dispatched, the wait left the devices idle while the host
    logged, read its next batch and dispatched: 22 ms of each 652 ms step of
    Qwen3.5-0.8B on an A100 at log_every=1 (docs/performance.md). Read one
    step late on the loop, as MaxText's metric logger writes its metrics, the
    host still waited on the step before it. So the copies to the host begin
    at the take and a writer thread reads and reports the log while the loop
    steps on, never waiting (row 2313); the loop waits for the writer only
    where it waits on the devices anyway or ends: before a compile, an
    evaluation or a checkpoint, and at the run's end.

    `counts` is the live `interval` as it stood at the take. `done` is when
    the host first saw the step finished: at the take if it already was,
    else where the loop first saw it done as it stepped (`Interval.seen`),
    or at the read, which waits for it, whichever came first. The read ends
    the interval's clock there, and the next interval's clock starts there
    (`LogWriter.since`).
    """

    step: int
    interval: Interval
    counts: Interval
    reading: Reading
    done: float | None
    tallies: tuple[Tally, ...] = ()
    """The host's counts through each of its steps, where an update pools several (`Interval.tallies`)."""
    watched: int = -1
    """The latest of its steps handed to the watching thread as it took the log (`Interval.watched_step`): its
    read waits for the thread to note it before it ends its interval, whatever the loop saw done since, so
    no finish the thread saw is noted after the interval ended (row 15857)."""

    def ready(self) -> bool:
        """Whether the read would not wait on the devices."""
        return all(leaf.is_ready() for leaf in jax.tree.leaves(self.reading) if isinstance(leaf, Settled))

    def read(self, display: TrainingDisplay, since: float | None
             ) -> tuple[Reading, float, float, Closed | None]:
        """The reading on the host, its steps' finiteness checked (`checked_finite`) at the step it read, the
        interval's seconds since `since`, the previous log's `done` (the interval's own start for the first),
        its `done`, and where an update pools several steps the last of its steps that committed one, where
        the loop saw that step done (`closed`)."""
        # Every step handed to the watching thread through its take noted first, so none finished unseen and
        # the earliest finish of each is noted before its interval ends.
        self.interval.awaited(self.watched)
        read = on_host(self.reading, self.step)
        # Its step was done when the read returned at the latest, or where the loop first saw it done as it
        # stepped (`Interval.retired`): a reader that runs late, after the loop took the next log, would
        # otherwise end this interval past the next one's `done`, leaving that one no seconds and no rates.
        retired, earlier = self.interval.retired(self.step)
        # Taken done, its step was done when the loop took it, or earlier where the watcher saw it finish.
        done = retired if self.done is None else min(retired, self.done)
        # A log read late is done no earlier than the one read before it.
        begun = self.counts.last_log_time if since is None else since
        done = max(done, since or 0.0)
        if read.streak is not None:
            checked_finite(read.streak, self.step, display, skips=self.interval.skips_nonfinite,
                           kept=self.interval.kept_paths)
        return read, done - begun, done, self.closed(read, done, earlier)

    def closed(self, read: Reading, done: float, earlier: Mapping[int, float]) -> Closed | None:
        """The last of its steps that committed an update (`Reading.closed`), its counts through it and where
        the devices finished it: its own `done` where it is the log's step, else where the loop first saw it
        done as it stepped (`Interval.seen`) or the writer's watcher saw it finish (`LogWriter.watch`),
        `earlier`. None where
        none committed, or where no one saw the step that committed finish: those steps' seconds are rated
        with the next commit seen to finish, never another step's (review of row 15749); a fit's last log
        rates none of them, no report rather than a wrong one."""
        if read.closed is None or not (place := int(read.closed[0])):
            return None
        at = done if place == len(self.tallies) else earlier.get(self.step - len(self.tallies) + place)
        if at is None:
            return None
        _, commits, work, scored = read.closed
        return Closed(self.tallies[place - 1], at, float(commits), float(work), Count.host(scored))


class Tally(NamedTuple):
    """The host's counts of a log's steps through one of them (`Interval.tallies`): steps, records, tokens
    computed (None once a step's rows declared none), FLOPs, wait and compile seconds."""

    steps: int
    samples: int
    computed: int | None
    flops: Counted | None
    waited: float
    compiling: float


class Closed(NamedTuple):
    """The last of a log's steps that committed an update (`Taken.closed`): the host's counts through it,
    where the devices finished it, and the commits, work and real tokens scored through it."""

    tally: Tally
    done: float
    commits: float
    work: float
    scored: int


def _plus(left, right):
    return None if left is None or right is None else left + right


def _less(left, right):
    return None if left is None or right is None else left - right


class Span(NamedTuple):
    """Steps a log rates together, or holds until the update they belong to commits (`windowed`): where the
    devices finished the step before them (`begun`), the host's counts of them (`Tally`'s), and the
    devices': their commits, analytical work and real tokens scored, each count None once a step counted
    none."""

    begun: float
    steps: int
    samples: int
    computed: int | None
    flops: Counted | None
    waited: float
    compiling: float
    commits: float
    work: float | None
    scored: int | None

    def joined(self, later: Span) -> Span:
        """These steps and the `later` ones after them, begun as these began."""
        return Span(self.begun, self.steps + later.steps, self.samples + later.samples,
                    _plus(self.computed, later.computed), _plus(self.flops, later.flops),
                    self.waited + later.waited, self.compiling + later.compiling,
                    self.commits + later.commits,
                    _plus(self.work, later.work), _plus(self.scored, later.scored))

    def past(self, first: Span, begun: float) -> Span:
        """These steps past the `first` of them, begun at `begun`, where `first` ended."""
        return Span(begun, self.steps - first.steps, self.samples - first.samples,
                    _less(self.computed, first.computed), _less(self.flops, first.flops),
                    self.waited - first.waited, self.compiling - first.compiling,
                    self.commits - first.commits,
                    _less(self.work, first.work), _less(self.scored, first.scored))


def windowed(begun: float, counts: Interval, read: Reading, closed: Closed | None,
             held: Span | None) -> tuple[tuple[Span, float] | None, Span]:
    """What a log of a run whose update pools several steps rates (row 15749), its interval begun at
    `begun` with `counts` and `read`: the steps `held` before it with its own through the last that
    committed an update the loop saw done (`closed`), and where that step finished; None where it saw none.
    Beside it, the steps it holds after it."""
    work = None if read.training is None else float(read.training)
    scored = None if read.scored is None else Count.host(read.scored)
    whole = Span(begun, counts.since_log, counts.samples, counts.computed, counts.flops, counts.waited,
                 counts.compiling, 0.0 if read.committed is None else float(read.committed[1]), work, scored)
    if closed is None:
        return None, whole if held is None else held.joined(whole)
    through = Span(begun, *closed.tally, closed.commits, None if work is None else closed.work,
                   None if scored is None else closed.scored)
    return (through if held is None else held.joined(through), closed.done), whole.past(through, closed.done)


def logged_scalars(read: Reading, counts: Interval, elapsed: float, mesh: Mesh, *,
                   rollout: bool, update_flops: float | None = None, pooled: bool = False,
                   rated: tuple[Span, float] | None = None) -> dict[str, float]:
    """One logging interval's scalars, as a run logs them, from its reading on the host.

    Loss and objective aux metrics are the logged step's values, absent where it states none
    (`Reading.stated`). train/grad_norm is instead the mean
    over admitted optimizer commits since the last log: bookkeep sums each window's native gradient
    norm and its commit count on device, independently of the checkpoint loss sum. A tick with no
    commit omits it, as one whose commits state no norm does (a custom step's,
    `Committed.norm`). train/compiles counts this fit's StepCompiled records; persistent-cache counts
    span all jitted programs in this process, as compilation_cache_counts describes. The optimizer
    state supplies the last applied update's rate (`learning_rate`): a rejected attempt leaves it, and
    an accumulation window moves it only when its update commits. The latest sampled commit's
    summaries go under `inspect/` (`dew.training.inspection`), where one committed. `update_flops` is one
    update's optimizer work beyond the model's (`OptimConfig.update_flops`), counted once for each update
    the interval committed.

    On a run whose update pools several steps (`pooled`) the host sees an update's steps done only as the
    devices finish the step that commits it, so a step's own seconds read a few milliseconds inside the
    window and the whole window's at its commit (row 15749). Its log rates whole windows alone: the steps
    `rated` (`windowed`) over the seconds from where they began to where their last commit finished, their
    work, tokens and fill (train/real_token_share) all of that one span; a log that rates none reports its
    counts and its compile seconds, no rates and no fill."""
    from dew.training.memory import local_devices, peak_memory_gib

    # A work count a process refused (`_counted_batch`) is NaN here, and train/mfu absent.
    work = None if read.training is None else float(read.training)
    scored = None if read.scored is None else Count.host(read.scored)
    commits = None if read.committed is None else float(read.committed[1])
    own = Span(0.0, counts.since_log, counts.samples, counts.computed, counts.flops, counts.waited,
               counts.compiling, commits or 0.0, work, scored)
    # A pooled log that rates none reports its counts over no seconds: no rates, and no fill.
    span, seconds = ((own, 0.0 if pooled else elapsed) if rated is None
                     else (rated[0], rated[1] - rated[0].begun))
    measured = throughput(seconds, span.steps, span.samples, summed_flops(span.flops), mesh,
                          waited=span.waited, compiling=span.compiling, training_flops=span.work,
                          update_flops=None if update_flops is None or commits is None
                          else update_flops * span.commits, tokens=span.scored)
    # The compile seconds each log's own, whatever steps it rates.
    measured.pop("train/compile_s", None)
    stated = ({"train/loss": float(read.loss), **{f"train/{k}": float(v) for k, v in read.aux.items()}}
              if read.stated is None or read.stated else {})
    scalars = {**stated, **measured,
               **({"train/compile_s": counts.compiling} if counts.compiling > 0 else {}),
               **({} if pooled and rated is None else real_token_share(span.scored, span.computed))}
    if read.tokens is not None:
        # The tokens the interval's committed updates trained on, a token budget's count: an interval that
        # cuts an accumulation window holds a share of its commits' tokens that its steps did not read
        # alone, so the steps' rates read the tokens they scored (`throughput`).
        end, start = read.tokens
        committed = Count.host(end) - (0 if start is None else Count.host(start))
        scalars["train/committed_tokens"] = float(committed)
    scalars["train/accepted"] = float(read.accepted)
    if read.committed is not None:
        norms, commits = read.committed
        if commits and norms is not None:
            scalars['train/grad_norm'] = float(norms / commits)
    scalars['train/compiles'] = float(counts.compiles)
    scalars.update(compilation_cache_counts())
    if counts.step_misses is not None:
        scalars['train/step_misses'] = float(counts.step_misses)
    peak = peak_memory_gib(local_devices(mesh))
    if peak is not None:
        scalars['train/peak_memory_gib'] = peak
    if read.rate is not None:
        scalars["train/learning_rate"] = float(read.rate)
    if read.scale is not None:
        scalars["train/loss_scale"] = float(read.scale)
    if rollout:
        scalars["train/rollout_seconds"] = counts.rollout_seconds
        if counts.rollout_copied:
            scalars["train/rollout_copied_gib"] = counts.rollout_copied / 2 ** 30
        scalars.update({f"rollout/{name}": float(value) for name, value in read.rollout.items()})
    if read.inspected is not None and int(read.inspected[0]):
        scalars.update(logged(read.inspected[1]))
    scalars.update(read.statistics)
    return scalars


class LogWriter:
    """A fit's logs written off its step loop (row 2313): each one the loop takes (`Taken`) is read on the
    host by one daemon thread and reported by another, in the order taken, while the loop steps on; the
    copies to the host began at the take (`Interval.take`). The reader only waits on the devices, so a
    log's clock (`since`, the last read's `done`) is the devices', whatever a slow tracker holds of the
    reporter. A write's failure, a tracker's or a losses' streak, is kept for the loop to raise at a
    point every process reaches alike (`raise_failure`), where it agrees on it, never on these threads."""

    def __init__(self) -> None:
        self._reads: queue.SimpleQueue[
            tuple[Callable[[], Any], Callable[[Any], None], Produced, Produced] | None]
        self._reads = queue.SimpleQueue()
        self._reports: queue.SimpleQueue[tuple[Any, Callable[[Any], None], Produced] | None]
        self._reports = queue.SimpleQueue()
        self._threads: tuple[threading.Thread, ...] = ()
        self._writes: collections.deque[tuple[Produced, Callable[[], bool]]] = collections.deque()
        # Each read's verdict on its steps' finiteness, delivered apart from its report (row 9022).
        self._verdicts: collections.deque[tuple[Produced, Callable[[], bool]]] = collections.deque()
        self.unchecked = 0
        """Writes handed over since the loop last waited on every one: alike on every process."""
        self.since: float | None = None
        self.held: Span | None = None
        """The logged steps past the last that committed an update the loop saw done, on a run whose update
        pools several, held for the log that rates them (`windowed`), which the reporter alone moves."""
        self._watching: queue.SimpleQueue[tuple[int, Any, Callable[[int, float], None]] | None]
        self._watching = queue.SimpleQueue()
        self._watcher: threading.Thread | None = None
        # The last step handed to the watcher (`watch`): the devices finish steps in order, so where it is
        # done every step handed is, and the watcher ends at once (`close`).
        self._last_watched = None

    def submit[ValueT](self, read: Callable[[], ValueT], report: Callable[[ValueT], None],
                       ready: Callable[[], bool]) -> None:
        """Hand `read`, then `report` of what it read, to the threads; `ready` says whether the read
        waits on no device."""
        if not self._threads:
            self._threads = (threading.Thread(target=self._read, name="dew-log-reader", daemon=True),
                             threading.Thread(target=self._report, name="dew-log-reporter", daemon=True))
            for thread in self._threads:
                thread.start()
        written, verdict = Produced(), Produced()
        self._reads.put((read, report, written, verdict))
        self._writes.append((written, ready))
        self._verdicts.append((verdict, ready))
        self.unchecked += 1

    def _read(self) -> None:
        while (handed := self._reads.get()) is not None:
            read, report, written, verdict = handed
            try:
                value = read()
            except BaseException as error:
                # Raised once, through its verdict, which every path settles first (`raise_failure`).
                verdict.set_exception(error)
                written.set_result(None)
                continue
            verdict.set_result(None)
            self._reports.put((value, report, written))
        self._reports.put(None)

    def _report(self) -> None:
        while (handed := self._reports.get()) is not None:
            value, report, written = handed
            try:
                written.set_result(report(value))
            except BaseException as error:
                written.set_exception(error)

    def raise_failure(self, *, wait: bool, ready_only: bool = False) -> None:
        """Raise the first failed write's error among those done, or, where `wait`, among every write,
        waiting for each; `ready_only` waits only for writes that wait on no device (a failed run's
        cleanup, whose devices or peers may never finish a step). The reads' verdicts on their steps'
        finiteness first, apart from their reports, which a slow tracker holds (row 9022: a verdict known
        sat behind an older report while the loop stepped on): each read's but the newest waited on at
        every tick, so no step passes more than one interval unchecked."""
        self._settled(self._verdicts, wait=wait, ready_only=ready_only, keep=1)
        self._settled(self._writes, wait=wait, ready_only=ready_only)
        if wait:
            self.unchecked = 0

    @staticmethod
    def _settled(pending: collections.deque[tuple[Produced, Callable[[], bool]]], *, wait: bool,
                 ready_only: bool, keep: int | None = None) -> None:
        """Raise the first failure among `pending`'s done futures, in order, and drop them: waiting for every
        one where `wait`, else for each but the newest `keep` where it states that many, only for one that
        waits on no device where `ready_only`."""
        while pending and (pending[0][0].done() or ((wait or (keep is not None and len(pending) > keep))
                                                    and (not ready_only or pending[0][1]()))):
            pending.popleft()[0].result()

    def watch(self, step: int, loss, noted: Callable[[int, float], None]) -> None:
        """Hand watched `step` (its loss not computed at its take, `Interval.watched_step`) to a thread of
        its own, which waits on each it is handed in order and notes when it finished (`noted`): a step the
        loop's looks and its log's read both found done when they came is seen finish all the same."""
        if self._watcher is None:
            self._watcher = threading.Thread(target=self._watch, name="dew-step-watcher", daemon=True)
            self._watcher.start()
        self._last_watched = loss
        self._watching.put((step, loss, noted))

    def _watch(self) -> None:
        while (handed := self._watching.get()) is not None:
            step, loss, noted = handed
            # A step that failed on the devices: its log's read raises it on the loop's thread (`on_host`),
            # and it and the steps after it are noted still, so no read waits on this thread for ever.
            with contextlib.suppress(jax.errors.JaxRuntimeError):
                jax.block_until_ready(loss)
            noted(step, time.time())

    def close(self) -> None:
        """Stop the threads once they have written what they hold, and wait for them: a thread still in
        JAX's runtime as the interpreter exits aborts the process. A failed run whose writes wait on a
        step that never ends (its peers gone) leaves the threads, daemons, rather than wait on them; the
        step watcher (`watch`) alike, waited on where the last step handed to it is done."""
        if self._watcher is not None:
            self._watching.put(None)
            if self._last_watched is None or self._last_watched.is_ready():
                self._watcher.join()
        if not self._threads:
            return
        self._reads.put(None)
        if all(written.done() or ready() for written, ready in self._writes):
            for thread in self._threads:
                thread.join()


def on_host[TreeT](counters: TreeT, step: int) -> TreeT:
    """`counters` on the host, in one read.

    The loss counters read every step's loss, so a step that failed on the
    devices surfaces at their read, under the counters' program.
    """
    try:
        return jax.device_get(counters)
    except jax.errors.JaxRuntimeError as error:
        raise RuntimeError(f"a training step before step {step} failed on the devices; JAX reports it "
                           "at the loss counters that read its loss (jit_bookkeep)") from error


def leaf_paths(tree) -> tuple[str, ...]:
    """`tree`'s leaves by their paths, in its order, by which a stop names one (`Interval.kept_paths`)."""
    return tuple(jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(tree))


def checked_finite(streak: Streak, step: int, display: TrainingDisplay, *, skips: bool,
                   kept: Sequence[str] = ()) -> None:
    """Stop the run (RuntimeError) at the first step since the last check, ending at `step`, whose loss or
    gradient norm was not finite, naming it and them, as torchtitan stops: its update was taken as it was
    formed, so the run cannot go on from it, and no save writes it (`refuse_non_finite`). A run that `skips`
    such steps (`Trainer(skip_nonfinite=True)`) stops once BAD_LOSS_STEPS of them come in a row, and
    notes a shorter run. A step whose committed state holds a value not finite (a scaled step accepted on its
    finite gradient whose update overflowed it) stops the run whatever it skips, naming the first leaf by its
    path (`kept`): no back-off of the scale brings it back, and a moment gone to infinity stops its parameter
    with every later loss and gradient finite (row 6748). Checked at the logging cadence so the
    step loop never synchronises; detection is late by at most that many steps, never missed."""
    worst, layer, first, stepped, broken, leaf, leaves, rejected = (int(value) for value in streak.counts)
    if rejected:
        raise ValueError(
            f"step {step - stepped + rejected} failed objective admission after DeviceStep: "
            "centered sampler heads must hold finite mass, no NaN/+inf entries, and ids within "
            "scored output_vocab")
    if broken:
        named = kept[leaf] if 0 <= leaf < len(kept) else f"leaf {leaf}"
        raise RuntimeError(f"step {step - stepped + broken}'s update left {leaves} leaf(s) of its state not "
                           f"finite, the first {named}: no back-off of the loss scale recovers it: stopping")
    loss, norm = (float(value) for value in streak.values)
    # A step updating in its backward moved the layers its walk reached before a gradient not finite.
    walked = (f"; its backward walk first met a gradient not finite in the scanned slot topped by layer "
              f"{layer} (the layer itself, or a repeated period's), the layers above it updated"
              if layer >= 0 else "")
    if first and not skips:
        raise RuntimeError(f"step {step - stepped + first}'s loss is {loss} and its gradient norm {norm}, "
                           f"not finite: stopping{walked} (Trainer(skip_nonfinite=True) skips such a "
                           "step)")
    if worst >= BAD_LOSS_STEPS:
        raise RuntimeError(f"Loss has been non-finite for {worst} consecutive steps ending near step {step}, "
                           f"stopping{walked}")
    if worst:
        display.note(f"Non-finite loss for {worst} step(s) before {step}{walked}", style="red")


def real_token_share(scored: int | None, computed: int | None) -> dict[str, float]:
    """train/real_token_share: of the tokens an interval's steps computed (`computed`, each its rows'
    `Objective.row_tokens`, padding and a batch's filler rows included), the share their loss scored
    (`scored`, `Objective.scored_tokens`, committed or not), so the MFU a run's padding costs reads off
    the log: real-token MFU over that share is the MFU of every token computed. None where the steps
    count no tokens or their rows declare none."""
    if scored is None or not computed:
        return {}
    return {"train/real_token_share": scored / computed}


def throughput(elapsed: float, steps: int, samples: int, flops: StepFlops | None, mesh: Mesh, *,
               waited: float = 0.0, compiling: float = 0.0, training_flops: float | None = None,
               tokens: float | None = None, update_flops: float | None = None) -> dict[str, float]:
    """Compute the interval's rates from the records it read and its FLOPs, on `mesh`, each device's
    dense peak its kind's bf16 peak (`model_flops_utilization`).

    The FLOPs are the ones the compiler measured for each step's own
    shape; `flops` is None when a shape's measurement was unavailable.
    train/flops is the objective's analytical training work on real rows a
    step, over the whole mesh, on any device: 3*forward for full FT,
    explicit frozen/trainable matrix work for PEFT. train/mfu is that work
    over the whole mesh's peak, where the device's peak is known. `update_flops` is the interval's
    optimizer work beyond the model's (`OptimConfig.update_flops`: Muon's Newton-Schulz products, once an
    update), reported as its pair, train/update_flops a step and train/update_mfu over the same peak: the
    two shares, train/mfu and train/update_mfu, add to the step's counted work over peak, and train/mfu
    stays the model's, as a run of any optimizer reports it. train/hfu keeps hardware HLO
    work including remat; train/hlo_flops_util is the former HLO model
    count with recomputation removed (`StepFlops.utilizations`). No HLO
    count substitutes for MFU.

    `compiling` is the seconds the interval spent compiling the step for
    shapes it met for the first time (a bucket length, a ramp's stage).
    The rates are over the rest of `elapsed`, so a step that compiled
    does not read as a slow step, and the compile is reported on its own
    as train/compile_s. `waited` is the seconds the loop waited on its
    next batch, reported per step as train/data_wait_ms. The loop
    dispatches steps ahead of the device, so a wait the device's queued
    work covers costs no device time; a wait near the step time is a
    stalled input.

    The counts (tokens, work, compile and waits) are reported whatever the
    interval's seconds; the rates only over seconds the steps took. A log
    the writer reads no later than the one before it was done
    (`Taken.read`) has none, and its steps still committed their tokens.
    """
    if steps <= 0:
        return {}
    scalars = {"train/data_wait_ms": waited / steps * 1000}
    if compiling > 0:
        scalars["train/compile_s"] = compiling
    if tokens is not None:
        scalars["train/tokens"] = float(tokens) / steps
    # A batch whose work could not be counted carries NaN (`_counted_batch`),
    # so an interval holding one, on any process, reports no train/flops or train/mfu.
    work = training_flops if training_flops is not None and math.isfinite(training_flops) else None
    if work is not None:
        scalars["train/flops"] = float(work) / steps
    if update_flops is not None:
        scalars["train/update_flops"] = float(update_flops) / steps
    stepping = elapsed - compiling
    if stepping <= 0:
        return scalars
    step_time = stepping / steps
    scalars.update({"train/step_time_ms": step_time * 1000, "train/samples_per_sec": samples / stepping})
    if tokens is not None:
        scalars["train/tokens_per_s"] = float(tokens) / stepping
    peak = gpu_target(mesh.devices.flat[0].device_kind).bf16_peak
    if work is not None:
        per_device = float(work) / mesh.devices.size
        utilization = model_flops_utilization(per_device / steps, step_time, peak)
        if utilization is not None:
            scalars["train/mfu"] = utilization
    if update_flops is not None:
        utilization = model_flops_utilization(float(update_flops) / mesh.devices.size / steps, step_time,
                                              peak)
        if utilization is not None:
            scalars["train/update_mfu"] = utilization
    return scalars if flops is None else {**scalars, **flops.utilizations(steps, step_time, peak)}
