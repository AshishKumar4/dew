"""A run's writes off its step loop (`dew.training.trainer.Trainer`): its checkpoints, each with the envelope
every tier saves and its report, and its logging intervals, read on the host and reported on the run's
writer, and the run's outcome reported as its fit ends."""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax

from dew import _position
from dew._coordination import agree_process_phase, agreed, by_rank, from_every_process
from dew._records import JSON
from dew.checkpoints import Checkpoints, Envelope, Ranking, _Laid
from dew.checkpoints._laid import stored_form
from dew.checkpoints._published import generation
from dew.data.dataset import DataPartition
from dew.state import TrainState
from dew.telemetry.profile import region
from dew.telemetry.records import CheckpointRequested, FitEnded, StepLaunched
from dew.training._fit import FitRun, _rollout_saved
from dew.training._lowering import Lowered
from dew.training.contest import settle_for_save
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
    `Checkpoints.local_save`), the copy as it stands, the scores it carries published for both; one of a step
    the run wrote there before is that save again, under its id (`FitRun.save_id`)."""
    began = time.perf_counter()
    trainer._display.status("writing a checkpoint" if persistent else "writing a local checkpoint")
    metadata = dict(scores or {})
    if persistent and interval.steps and interval.book is not None:
        # The mean over the steps that state their loss (`Book.stated`), which a window deferring its
        # forwards leaves none of between its commits.
        total, stated = jax.device_get((interval.book.loss, interval.book.stated))
        if stated:
            metadata.setdefault("train/loss", float(total / stated))
        if not ranking and training_best and "train/loss" in metadata:
            ranking = (Ranking("train/loss", metadata["train/loss"], implicit=True),)
    with run.outside_window(), run.held():
        envelope = checkpoint_envelope(trainer, state, position, interval, run,
                                        weights_only=weights_only and not local)
        # One id across every attempt at the step's persistent save, so a retry finds a commit whose landing
        # failed past it (`_room.landed_held`), and its local copy's, so the scores published for it reach
        # both tiers; a local write alone is its own save.
        paired = None
        if persistent:
            if run.save_id is not None and run.save_id[0] == step:
                linked = run.save_id[1]
            paired = linked or generation()
            run.save_id = step, paired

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

        def saved_local() -> None:
            event = CheckpointRequested(str(checkpoints.local_directory), local=True)
            trainer._report(event, step,
                            functools.partial(checkpoints.save_local, step, _save=paired, **envelope))
            run.last_local_saved = step

        if persistent:
            saved: list[bool] = []
            # A save its storage fails recovers (`Checkpoints.written`): a run's last save, its stream closed
            # (`Trainer._wind_down`), is tried again, its trained state held, where a step mid-run is skipped,
            # as a save in flight before it that failed is. One its wait ended unsaved writes the run's
            # local copy first, where it keeps one, so the weights it trained stand on each host's disk
            # as the storage's failure is raised (row 21655).
            def copied() -> None:
                saved_local()
                checkpoints.wait()

            rescue = copied if checkpoints.local_directory is not None else None
            trainer._report(CheckpointRequested(checkpoints.directory), step, lambda: saved.append(
                checkpoints.written(step, write, final=run.train is None, say=trainer._display.note,
                                    local=rescue)))
            if saved == [True]:
                interval.saved(step, resumable=not weights_only)
            if saved == [True] and linked is not None and scores:
                # The evaluation the save carries is published for its generation as a late one is, which a
                # read of the local copy written before it merges (`Checkpoints.control`; row 17772's review).
                checkpoints.scored(step, metadata, ranking, run.stop_control)
        if local:
            saved_local()
        skips_reported(trainer, checkpoints, step)
    trainer._display.status("")
    return time.perf_counter() - began


def skips_reported[L, E](trainer: Trainer[L, E], checkpoints: Checkpoints, step: int) -> None:
    """Each save skipped that no report has told yet (`Checkpoints.unsaid`), reported at `step`."""
    for skipped in checkpoints.unsaid():
        trainer._report(skipped, step)


def saves_landed[L, E](trainer: Trainer[L, E], checkpoints: Checkpoints, step: int) -> None:
    """Every save in flight landed (`Checkpoints.wait`), one skipped, known as it lands, reported."""
    checkpoints.wait()
    skips_reported(trainer, checkpoints, step)


def saved_programs(state: TrainState) -> None:
    """The programs a save of a run's `state` runs (`saved_checkpoint`), compiled over its shapes where
    programs are collected (`options.collecting`): its refusal's check (`first_non_finite`) and its form's
    cut of what it holds (`stored_form`), its window left out as a save leaves it out. A run compiling its own
    compiles them as its first step ends (`Trainer._warmed`), and a build compiled ahead with its step
    (`dew.training.ahead`), so no save compiles on the loop."""
    from dew.nn.finite import first_non_finite

    first_non_finite(state)
    stored_form(state.with_window(None))


def checkpoint_envelope[L, E](trainer: Trainer[L, E], state: TrainState,
                              position: _position.Place, interval: Interval, run: FitRun, *,
                              weights_only: bool = False) -> Envelope:
    """What a checkpoint of `state` holds on every tier, each tier's save adding its own metadata: one
    envelope a persistent and a local save submit (row 4126)."""
    control = {**run.stop_control, **interval.token_control}
    share = DataPartition.of(trainer.device_mesh)
    # The plan the save states is the one the run goes on with, the state laid out for it.
    state = settle_for_save(run, state)
    # The rung beside the layout's host fields, which a resume lays out alike (`resumed_layout`).
    laid = _Laid(rung={**trainer._compiler.checkpoint_rung(), "host": list(trainer.layout.host)},
                 training={**trainer.phase_passes.training_record(trainer.objective,
                                                                  trained=trainer.phase_passes.trained),
                           **trainer.phase_passes.drawn_record(run.passes_words),
                           **numerics_record()},
                 boxed=trainer.objective.parameter_axes, frozen_ema=trainer.objective.ema_is_reference)
    # A stream's place typed after each batch (`dew.data.dataset.Cursored`), encoded here, where it is stored.
    saved = _position.stored(position)
    return {"state": state, "saved": saved, "share": share, "control": control,
            "artifact": trainer._artifact(),
            "rollout": None if weights_only else _rollout_saved(trainer.rollout), "_laid": laid}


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
    scalars = {**logged_scalars(read, taken.counts, elapsed, trainer.device_mesh,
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


def _window_exchanges[L, E](trainer: Trainer[L, E], run: FitRun) -> JSON:
    """What the step the profile window last ran exchanges (`LaunchedStep.exchanges`), for a window that
    exports its reports over several devices: a large step's module takes seconds to read, which no other
    run's end waits for. Process zero reads it, whose tracker records it, and every process agrees on that
    read before any reports the window."""
    if trainer.profile is None or not trainer.profile.reports or trainer.device_mesh.size == 1:
        return None
    assert run.profiled is not None, "a window reported is one that stopped"
    program = run.profiled[3]

    def read() -> JSON:
        if jax.process_index() != 0:
            return None
        return next((launched.exchanges(trainer.device_mesh) for key, launched in run.launched.items()
                     if run.signatures.get(key) == program), None)

    return agreed("profile exchanges", read)


def reported_outcome[L, E](trainer: Trainer[L, E], error: BaseException | None, run: FitRun,
                           best: Callable[[], None] | None) -> BaseException | None:
    """Agree the run's cleanup, read the `best` model it returns where it asks for one, report its goodput
    and its outcome.

    Every rank reaches the cleanup agreement, so a rank that failed alone
    is heard here, whatever failed there: its loop, a write its plans began
    (`StepCompiler.kept_after`) or its cleanup. The best model's restore, which
    every rank takes part in, begins past it, on all of them or none. Goodput
    is only reported for a run that reached this point without an error, since
    its numbers describe a run that ran.
    """
    try:
        agree_process_phase(error, phase="fit cleanup")
        if best is not None and run.preempted is None:
            agreed("best model", best)
    except BaseException as failure:
        if error is None:
            error = failure
    unexported = run.unexported
    if error is None and jax.process_count() > 1:
        # Each process's export waited on its own exporters alone: the root reports any's failure (the
        # review of row 16180: a failure on another rank was reported as a profile written whole).
        unexported = next((f"process {rank}: {why}" for rank, why in by_rank(from_every_process(
            unexported)).items() if why is not None), None)
    error = reported_window(trainer._report, trainer._display.note, run.profiled, error, unexported,
                            exchanges=lambda: _window_exchanges(trainer, run))
    if error is None:
        def report_goodput() -> None:
            if jax.process_index() == 0:
                wall = time.perf_counter() - run.started
                # A run that logged no step reports its start here (`Startup.scalars`).
                scalars = {**goodput(wall, run.first_step, run.other),
                           **run.startup.scalars(), **run.startup.warm.scalars(run.startup.began)}
                trainer._display.summary(run.current, wall, scalars,
                                      None if run.loss is None or not run.states()
                                      else float(jax.device_get(run.loss)))
                if trainer.tracker is not None:
                    trainer.tracker.log(scalars, run.current)

        try:
            agreed("goodput reporting", report_goodput)
        except BaseException as failure:
            error = failure
    if error is None:
        try:
            # What each step it compiled launched, read beside its FLOP count, which its build waited for.
            # A step whose launches are unread (no module states them) records none: its plan's candidates
            # stand.
            for signature, launched in run.launched.items():
                if (report := launched.report()) is not None:
                    trainer._report(StepLaunched(run.signatures[signature], report.record()), run.current)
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
