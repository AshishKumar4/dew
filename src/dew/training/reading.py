"""A fit's training read kept to the step it feeds.

Automatic loading sizes a read's workers as it opens, before any step runs (`dew.data.Loading.resolved`),
for a step of no time, so a slow step is read by many more workers than keep up with it, each a process.
So a fit whose read can reopen exactly (`reopenable`) opens it in one worker (`DataPartition.step` of
`UNTIMED`, `Trainer._stream_partition`), times `TIMED_STEPS` of its steps once its first compiles are past
(`TIMED_AFTER`), each drained before the next is read, so the wait on its batch overlaps no step, and
reopens the read at its position in as many workers as keep up with that step
(`dew.data.explained.TrainingRead.kept`), exactly where it stood, as a resume restores it
(`Trainer._prefetched`). A read that cannot reopen opens in the workers automatic loading sized. The pool
times its step only where any of its processes' reads may take another count, and every process votes at
the same step: the pool reopens where any of them keeps another count and every one holds its position,
since each reopen agrees its streams across the pool. The reopen is said and reported (`ReadTimed`)."""

from __future__ import annotations

import dataclasses
import math
import statistics
import time
from typing import TYPE_CHECKING

import jax

from dew import _position
from dew.telemetry.records import ReadTimed

if TYPE_CHECKING:
    from dew._position import Place
    from dew.data.dataset import Loader
    from dew.data.explained import TrainingRead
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
    """After the run's step, where its read waits on a timed step (`UNTIMED`): time its steps and, at the
    step every process votes at, reopen its training read at `place` in the automatic workers that keep up
    with them, the run's partition naming its step from then on."""
    partition = run.partition
    if partition is None or partition.step != UNTIMED or run.train is None or run.loss is None:
        return
    if run.timed is None:
        # Agreed once: a pool times its steps alike, or none of them, so each votes at one step.
        timed = any(reading.kept(None) > 1 for reading in _readings(plan.dataset))
        if jax.process_count() > 1:
            from dew._coordination import from_every_process
            timed = any(from_every_process(timed))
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
    run.partition = dataclasses.replace(partition, step=step)
    # Each read whose count changes, its count and the Python a batch of it takes.
    changed = [(reading.kept(step), reading.loading.sized.python) for reading in _readings(plan.dataset)
               if reading.kept(step) != reading.kept(UNTIMED) and reading.loading.sized is not None]
    stored = _position.stored(place)
    votes = [(bool(changed), stored is not None)]
    if jax.process_count() > 1:
        from dew._coordination import from_every_process
        votes = from_every_process((bool(changed), stored is not None))
    if not any(vote[0] for vote in votes) or not all(vote[1] for vote in votes) or stored is None:
        return
    # The read of most workers, its count and its Python together: this process's (none changed: its one).
    workers, python = max(changed, default=(1, 0.0))
    trainer._display.note(
        f"The training read reopens at step {run.current} in {workers} workers, as many as keep up with "
        f"its {step * 1e3:.1f} ms step at {python * 1e3:.1f} ms of Python a batch, where it read in one")
    run.train.close()
    run.ahead = None
    run.train = trainer._prefetched(plan, run, plan.dataset.train(run.partition), stored)
    trainer._report(ReadTimed(run.current, step, python, workers), run.current)


def reopenable(loader: Loader) -> bool:
    """Whether a fit's read of `loader` can reopen exactly where it stands (`retimed`), decided before it
    opens: every plan it reads one an exact resume reads (a relaxed read of records with no content identity
    is none) whose rows a second reader reads again (no volatile step). A read that cannot keeps the workers
    automatic loading sized it, never the one an untimed read starts."""
    return all(read.plan is None or (read.plan.manifest.exact and not read.plan.volatile)
               for read in (loader, *loader.phases))


def _readings(loader: Loader) -> list[TrainingRead]:
    """The training reads `loader` opens whose workers automatic loading sized and their chain does not
    write (`TrainingRead.kept`): each of its phases', else its own."""
    readings = [phase.reading for phase in loader.phases] if loader.phases else [loader.reading]
    return [reading for reading in readings
            if reading is not None and reading.loading.sized is not None and not reading.written]
