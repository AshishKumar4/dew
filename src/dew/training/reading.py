"""Keep an automatic training read to the workers its measured step needs.

Where a read can reopen exactly, start it in one worker. Time the steps past the first compiles,
draining each before the next read so its wait overlaps no step. If the worker keeps the prefetch
queue full and its slowest sample fits the step, it stays. Otherwise `Loading.kept_up` sizes the
read for that step. A pool votes together and reopens together at the consumed position if any
count changes and every process has a position. A read that cannot reopen keeps its initial sizing.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
import time
from typing import TYPE_CHECKING

from dew import _position
from dew._coordination import from_every_process
from dew.data.dataset import SAMPLED_BATCHES
from dew.telemetry.records import ReadTimed

if TYPE_CHECKING:
    from dew._position import Place
    from dew.data.dataset import Loader
    from dew.training._fit import FitPlan, FitRun
    from dew.training.trainer import Trainer

UNTIMED = math.inf
"""The step a fit's read is opened for before the fit has timed its step (`DataPartition.step`): one
worker's read."""

TIMED_AFTER = 2
"""The steps a fit runs before it times its step: its first compiles the step, its second may compile again
(a donated state's layout)."""

TIMED_STEPS = 8
"""The steps a fit times its step over, the median of them its step, a step that compiles among them none."""


@dataclasses.dataclass
class Timing:
    """A fit's timing of its step (`retimed`): the step it votes at, none where no process's read may take
    another count; the clocks at the step it last drained (seconds, data waits, other work), and each
    step's seconds."""

    votes: int | None
    last: tuple[float, float, float] | None = None
    seconds: list[float] = dataclasses.field(default_factory=list)

    def drained(self, now: tuple[float, float, float]) -> None:
        """Note the clocks at a step drained (`now`: seconds, data waits, other work): the step since the one
        drained last took the seconds between them less what it waited on its batch and spent on other work,
        so a read slower than the step counts none of its time in it."""
        last, self.last = self.last, now
        if last is not None:
            wall, waited, other = (now[index] - last[index] for index in range(3))
            self.seconds.append(max(wall - waited - other, 1e-6))


def retimed[L, E](trainer: Trainer[L, E], plan: FitPlan, run: FitRun, place: Place) -> None:
    """Time the steps feeding the automatic read. Reopen at `place` only on a change agreed by the pool."""
    partition = run.partition
    if partition is None or partition.step != UNTIMED or run.train is None or run.loss is None:
        return
    if run.timed is None:
        # Agreed once: a pool times its steps alike, or none of them, so each votes at one step.
        timed = any(from_every_process(bool(_changes(plan.dataset, None, 0))))
        run.timed = Timing(run.current + TIMED_AFTER + TIMED_STEPS if timed else None)
        return
    timing = run.timed
    if timing.votes is None or run.current < timing.votes - TIMED_STEPS:
        return
    # Each step drained before the next batch is read, so its wait on that batch waited on no step.
    run.loss.block_until_ready()
    timing.drained((time.perf_counter(), run.waits, run.other))
    if run.current < timing.votes:
        return
    timing.votes = None
    step = statistics.median(timing.seconds)
    changed = _changes(plan.dataset, step, run.train.full_reads)
    votes = from_every_process((bool(changed), place is not None))
    if not any(change for change, _ in votes) or not all(saved for _, saved in votes):
        return
    stored = _position.stored(place)
    # The read of most workers, its count and its Python together: this process's (none changed: its one).
    workers, python = max(changed, default=(1, 0.0))
    run.partition = dataclasses.replace(partition, step=step) if changed else partition
    trainer._display.note(
        f"The training read reopens at step {run.current} in {workers} workers, as many as keep up with "
        f"its {step * 1e3:.1f} ms step at {python * 1e3:.1f} ms of Python a batch, where it read in one")
    from dew.training._fit import stream_reopened

    run.train.close()
    run.ahead = None
    run.train = trainer._prefetched(plan, run, stream_reopened(run, plan.dataset, run.partition), stored)
    trainer._report(ReadTimed(run.current, step, python, workers), run.current)


def reopenable(loader: Loader) -> bool:
    """Whether a fit's read of `loader` can reopen exactly where it stands (`retimed`), decided before it
    opens: every plan it reads one an exact resume reads (a relaxed read of records with no content identity
    is none) whose rows a second reader reads again (no volatile step). A read that cannot keeps the workers
    automatic loading sized it, never the one an untimed read starts."""
    return all(read.plan is None or (read.plan.manifest.exact and not read.plan.volatile)
               for read in (loader, *loader.phases))


def _changes(loader: Loader, step: float | None, full: int) -> list[tuple[int, float]]:
    """Automatic workers and Python seconds where the count can change (step None) or will change.
    A phase yet to open has proved nothing by the current phase's queue."""
    changed: list[tuple[int, float]] = []
    for phase in loader.phases or (loader,):
        read = phase.reading
        if read is None or read.written or (sample := read.loading.sized) is None:
            continue
        if (not loader.phases and step is not None and full >= TIMED_STEPS
                and sample.sampled == SAMPLED_BATCHES and sample.slowest <= step):
            continue
        if (workers := read.kept(step)) != read.kept(UNTIMED):
            changed.append((workers, sample.python))
    return changed
