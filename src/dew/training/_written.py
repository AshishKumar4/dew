"""A run's writes off its step loop (`dew.training.trainer.Trainer`): its checkpoints, each with the envelope
every tier saves and its report, and its logging intervals, read on the host and reported on the run's
writer, and the run's outcome reported as its fit ends."""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import jax

from dew import _position
from dew._coordination import agree_process_phase, agreed, from_every_process
from dew.checkpoints import Checkpoints, Envelope, Ranking, _Laid
from dew.checkpoints._published import generation
from dew.checkpoints._step_records import (
    CONSUMED_EXAMPLES,
    DISPATCHED_MICROBATCHES,
    WINDOW_ACCUMULATION,
    WINDOW_COLLECTIONS,
    WINDOW_FROM,
    WINDOW_ROWS,
)
from dew.data.dataset import DataPartition
from dew.state import TrainState, local_count, occupied, replays_window
from dew.telemetry.profile import region
from dew.telemetry.records import CheckpointRequested, CheckpointSkipped, FitEnded
from dew.training._fit import FitRun, _rollout_saved
from dew.training._lowering import Lowered
from dew.training.display import goodput
from dew.training.interval import Closed, Interval, Reading, Taken, logged_scalars, windowed
from dew.training.phase_passes import numerics_record
from dew.training.profiling import reported_window

if TYPE_CHECKING:
    from dew.training.trainer import Trainer

_input_log = logging.getLogger("dew.training.input")
"""Where a run says what its input costs its steps, once (`written`)."""


def saved_checkpoint[L, E](
    trainer: Trainer[L, E],
    checkpoints: Checkpoints,
    step: int,
    state: TrainState,
    position: _position.Place,
    interval: Interval,
    *,
    scores: Mapping[str, float] | None = None,
    ranking: Sequence[Ranking] = (),
    training_best: bool = True,
    run: FitRun,
    weights_only: bool = False,
    provisional: bool = False,
    persistent: bool = True,
    local: bool = False,
    linked: str | None = None,
) -> float:
    """Hold prefetch once for a step's writes. Both tiers use the same gathered cursor,
    rollout and checked state unless the persistent write keeps only weights. A persistent write of a step
    whose local copy another save wrote is one save with that copy, under its save id (`linked`,
    `Checkpoints.local_save`), the copy as it stands, the scores it carries published for both."""
    began = time.perf_counter()
    trainer._display.status("writing a checkpoint" if persistent else "writing a local checkpoint")
    metadata = dict(scores or {})
    if persistent and interval.steps and interval.book is not None:
        metadata.setdefault("train/loss", float(jax.device_get(interval.book.loss) / interval.steps))
        if not ranking and training_best:
            ranking = (Ranking("train/loss", metadata["train/loss"], implicit=True),)
    with run.outside_window(), run.held():
        envelope = checkpoint_envelope(trainer, state, position, interval, run,
                                        weights_only=weights_only and not local)
        # Both tiers' writes of the step are one save, the scores published for it each's, a persistent one
        # beside the step's local copy another save wrote under that copy's id; a write alone is its own (rows
        # 16520, 17772).
        paired = linked if linked is not None else generation() if persistent and local else None

        def write() -> None:
            if local and not weights_only:
                laid = envelope["_laid"]
                snapshot = checkpoints._stage_item(step, envelope["state"], envelope["saved"],
                                                   envelope["share"], envelope["rollout"], laid)
                envelope["_laid"] = dataclasses.replace(laid, snapshot=snapshot)
            durable: Envelope = {**envelope, "rollout": None} if weights_only else envelope
            checkpoints.save(step, metrics=metadata, ranking=ranking, weights_only=weights_only,
                             tokenizer=trainer.objective.run_tokenizer(), provisional=provisional,
                             _save=paired, **durable)

        if persistent:
            saved: list[bool] = []
            # A directory short of room for the save recovers as the checkpointer's faults say
            # (`Checkpoints.written`): a run's last save, its stream closed (`Trainer._wind_down`), waits for
            # room where a step mid-run is skipped, as a save in flight before it that landed short is.
            trainer._report(CheckpointRequested(checkpoints.directory), step, lambda: saved.append(
                checkpoints.written(step, write, final=run.train is None, say=trainer._display.note)))
            for skipped in checkpoints.unsaid():
                skip = CheckpointSkipped(checkpoints.directory, skipped, checkpoints.needed[skipped])
                trainer._report(skip, step)
            if saved == [True]:
                interval.saved(step, resumable=not weights_only)
            if saved == [True] and linked is not None and scores:
                # The evaluation the save carries is published for its generation as a late one is, which a
                # read of the local copy written before it merges (`Checkpoints.control`; row 17772's review).
                checkpoints.scored(step, metadata, ranking, run.stop_control)
        if local:
            event = CheckpointRequested(str(checkpoints.local_directory), local=True)
            trainer._report(event, step,
                            functools.partial(checkpoints.save_local, step, _save=paired, **envelope))
            run.last_local_saved = step
    trainer._display.status("")
    return time.perf_counter() - began


def checkpoint_envelope[L, E](trainer: Trainer[L, E], state: TrainState,
                              position: _position.Place, interval: Interval, run: FitRun, *,
                              weights_only: bool = False) -> Envelope:
    """What a checkpoint of `state` holds on every tier, each tier's save adding its own metadata: one
    envelope a persistent and a local save submit (row 4126)."""
    if not weights_only and trainer.rollout is None:
        state, position, clocks = window_started(run, state, position, interval, trainer.accumulation)
    else:
        clocks = interval.token_control
    control, share = {**run.stop_control, **clocks}, DataPartition.of(trainer.device_mesh)
    # The rung beside the layout's host fields, which a resume lays out alike (`resumed_layout`).
    laid = _Laid(rung={**trainer._compiler.checkpoint_rung(), "host": list(trainer.layout.host)},
                 training={**trainer.phase_passes.training_record(trainer.objective,
                                                                  trained=trainer.phase_passes.trained),
                           **trainer.phase_passes.drawn_record(run.passes_words),
                           **numerics_record()},
                 boxed=trainer.objective.parameter_axes, held_apart=trainer._staging.apart,
                 staging=trainer._staging, frozen_ema=trainer.objective.ema_is_reference)
    # A stream's place typed after each batch (`dew.data.dataset.Cursored`), encoded here, where it is stored.
    saved = _position.stored(position)
    return {"state": state, "saved": saved, "share": share, "control": control,
            "artifact": trainer._artifact(),
            "rollout": None if weights_only else _rollout_saved(trainer.rollout), "_laid": laid}


def window_started(run: FitRun, state: TrainState, position: _position.Place, interval: Interval,
                   accumulation: int) -> tuple[TrainState, _position.Place, dict]:
    """`state`, its data `position` and the clocks a checkpoint keeps (`Interval.token_control`) as a save
    inside an update writes them: the state as it stands, a reader of its model's reads it so, with no window
    but the fields its microbatches advanced as its first found them (`TrainState.began`), and the data and
    clocks as they stood where the update began (`FitRun.places`), from which its resume replays the update's
    steps to the step saved (`WINDOW_FROM`, `dew.state.rolled_back`): no gradient sum, a trainable-size
    float32 tree, beside the state (a lab's 175 GB step wrote 291 GB, its retention running its disk out).
    As they are where its window is empty, or where the update's start is not known or not replayable: a
    window an earlier save wrote whole (`WindowStart.step` below 0), DiLoCo's groups' windows, an optimizer
    holding updates back (its sum in its own state), a stream that states no position or an update begun
    before the fit (no place noted)."""
    window, clocks = state.window, interval.token_control
    if (window is None or window.started is None or not replays_window(state)
            or not occupied(window, phase="checkpoint window")):
        return state, position, clocks
    began = window.started
    step = local_count(began.step)
    place = run.places.get(step)
    if step < 0 or place is None or place[0] is None:
        return state, position, clocks
    at, consumed, microbatches, _ = place
    rows = [run.places[after][3] for after in range(step + 1, run.current + 1) if after in run.places]
    held = dataclasses.replace(state, accumulation=None, began=began)
    # The committed clocks a commit alone moves stand as they are; those each step moves, as they began.
    moved = {CONSUMED_EXAMPLES: consumed} if CONSUMED_EXAMPLES in clocks else {}
    if microbatches is not None:
        moved[DISPATCHED_MICROBATCHES] = microbatches
    return held, at, {**clocks, **moved, WINDOW_FROM: step, WINDOW_ACCUMULATION: accumulation,
                      WINDOW_ROWS: rows, WINDOW_COLLECTIONS: sorted(began.mutable or ())}


def read_taken[L, E](trainer: Trainer[L, E], run: FitRun, *, agree: bool = True, wait: bool = True) -> None:
    """Hand the log the loop took (`Taken`) to the run's writer, which reads it on the host and reports
    one logging interval off the step loop (`LogWriter`, `_written`), and raise a write's failure: of
    every write, waiting for each, where `wait`, as before a compile, an evaluation, a save or the end,
    which read the run's state anyway; else of those done, as each logging tick does, which never waits.

    The failures are agreed here, on the loop, at a point every process reaches alike, so a tracker that
    failed on rank zero, or a losses' streak, stops its peers here rather than at their next collective;
    a failed run's cleanup raises without agreeing, waiting only on writes that wait on no device, since
    its peers may never agree and its steps never end."""
    taken, run.taken = run.taken, None
    if taken is not None:
        run.writer.submit(functools.partial(read_log, trainer, run, taken),
                          functools.partial(written, trainer, run, taken), taken.ready)
    elif not (wait and run.writer.unchecked):
        return
    check = functools.partial(run.writer.raise_failure, wait=wait, ready_only=not agree)
    with region("log"):
        if agree:
            agreed("training reporting", check)
        else:
            check()


def read_log[L, E](trainer: Trainer[L, E], run: FitRun,
                   taken: Taken) -> tuple[Reading, float, float, Closed | None]:
    """`taken` on the host, its losses checked, its interval's seconds and its `done`, and its last commit
    the loop saw done (`Taken.read`), on the writer's reader thread (`LogWriter`), whose clock it moves."""
    read, elapsed, run.writer.since, closed = taken.read(trainer._display, run.writer.since)
    return read, elapsed, run.writer.since, closed


def written[L, E](trainer: Trainer[L, E], run: FitRun, taken: Taken,
                  reading: tuple[Reading, float, float, Closed | None]) -> None:
    """Report `taken`'s interval's scalars (`logged_scalars`) on rank zero, on the writer's reporter
    thread (`read_taken`), a run whose update pools several steps rating its whole windows alone
    (`windowed`); every other rank has nothing to report."""
    if jax.process_index() != 0:
        return
    read, elapsed, done, closed = reading
    pooled, rated = taken.interval.window > 1 and bool(taken.tallies), None
    if pooled:
        rated, run.writer.held = windowed(done - elapsed, taken.counts, read, closed, run.writer.held)
    scalars = {**logged_scalars(read, taken.counts, elapsed, trainer.device_mesh.devices.size,
                                rollout=trainer.rollout is not None, update_flops=run.update_flops,
                                pooled=pooled, rated=rated),
               **run.startup.scalars()}
    if run.unworked and elapsed > 0 and taken.counts.waited > elapsed / 2:
        # Said once: a per-share stream read in the process starves the step.
        run.unworked = False
        _input_log.warning("the step waits on its input for more than half its time, read by a per-share "
                           "stream in the training process: state its loading workers (.workers(n)), or "
                           "read it .elastic(), whose order any count of workers keeps")
    trainer._display.interval(taken.step, scalars)
    if trainer.tracker is not None:
        trainer.tracker.log(scalars, taken.step)


def reported_outcome[L, E](trainer: Trainer[L, E], error: BaseException | None,
                           run: FitRun) -> BaseException | None:
    """Agree the run's cleanup, report its goodput and its outcome.

    Every rank reaches the cleanup agreement, so a rank that failed alone
    is heard here. Goodput is only reported for a run that reached this
    point without an error, since its numbers describe a run that ran.
    """
    try:
        agree_process_phase(error, phase="fit cleanup")
    except BaseException as failure:
        if error is None:
            error = failure
    unexported = run.unexported
    if error is None and jax.process_count() > 1:
        # Each process's export waited on its own exporters alone: the root reports any's failure (the
        # review of row 16180: a failure on another rank was reported as a profile written whole).
        unexported = next((f"process {rank}: {why}" for rank, why in enumerate(from_every_process(unexported))
                           if why is not None), None)
    error = reported_window(trainer._report, trainer._display.note, run.profiled, error, unexported)
    if error is None:
        def report_goodput() -> None:
            if jax.process_index() == 0:
                wall = time.perf_counter() - run.started
                # A run that logged no step reports its start here (`Startup.scalars`).
                scalars = {**goodput(wall, run.first_step, run.other),
                           **run.startup.scalars(), **run.startup.warm.scalars(run.startup.began)}
                trainer._display.summary(run.current, wall, scalars,
                                      None if run.loss is None else float(jax.device_get(run.loss)))
                if trainer.tracker is not None:
                    trainer.tracker.log(scalars, run.current)

        try:
            agreed("goodput reporting", report_goodput)
        except BaseException as failure:
            error = failure
    try:
        outcome = FitEnded.outcome(time.perf_counter() - run.started, error,
                                   preempted=run.preempted is not None,
                                   lowered=isinstance(error, Lowered),
                                   evaluations_failed=tuple(run.evaluation_failures))
        trainer._report(outcome, run.current)
    except BaseException as failure:
        if error is None:
            error = failure
        else:
            error.add_note(f'Reporting fit outcome failed: {failure!r}')
    return error
