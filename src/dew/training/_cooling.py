"""A run's cooldown branch (`dew.training.cooldown`), trained from the run's state on its own batches at its
decayed rates and scored beside it, then discarded (`cooled`), and run again where a preemption cut one short
(`branch_resumed`): the run's own compiled steps, through the trainer that runs it."""

from __future__ import annotations

import dataclasses
import functools
import time
from typing import TYPE_CHECKING

import jax
import numpy as np

from dew import _position
from dew._coordination import agreed
from dew.data.dataset import Position, closed
from dew.distributed.host import released, snapshot
from dew.distributed.placement import Placement
from dew.optim_schedules import held_rates, scaled_rates
from dew.state import TrainState, apart, together
from dew.training._fit import FitPlan, FitRun, counted_step, read_batch, stream_reopened
from dew.training.contest import branching
from dew.training.cooldown import Pending, decay, resolved, schedule_ended
from dew.training.diloco import rated, rates_set
from dew.training.interval import Interval, TokenClock
from dew.training.rollout import _branched

if TYPE_CHECKING:
    from dew.training.trainer import Trainer


def branch_resumed[L, E](trainer: Trainer[L, E], plan: FitPlan, run: FitRun, interval: Interval,
                         state: TrainState, shardings: Placement[TrainState], position
                         ) -> tuple[bool, TrainState, Position]:
    """The cooldown branch a preemption cut short (`FitRun.cooling`), run again where the run stands on
    its step: at its start, or at the run's last step after its final save (`Trainer._wind_down`). Whether a
    preemption cut it short again, and the place."""
    if run.cooling is None or plan.ended(run.current, run.clock.read, interval.consumed):
        return False, state, position
    with run.outside_window():
        state, cut = cooled(trainer, plan, run, interval, state, shardings, position, run.cooling)
    run.preempted = run.current if cut else run.preempted
    return cut, state, position


def cooled[L, E](trainer: Trainer[L, E], plan: FitPlan, run: FitRun, interval: Interval, state: TrainState,
                 shardings: Placement[TrainState], position: _position.Place, pending: Pending
                 ) -> tuple[TrainState, bool]:
    """Train the cooldown branch `pending` from `state`, on the run's batches from its data `position`,
    by the run's own compiled steps at the rates its state holds times the branch's decay
    (`scaled_rates`); score every suite on it as `cooldown/<split>` at the run's step, and discard
    it. The run's moving state waits on the host and its stream is closed meanwhile, so the devices
    hold one state and one prefetcher, as the run's plan sized them (`Trials`). Returns the run's
    state, and whether a preemption cut the branch short: then it stays pending beside the
    checkpoints (`Checkpoints.cooldown`), and a resume from this step runs it first."""
    run.wait_for_evaluation(interval)
    (steps, shape), checkpoints = resolved(pending, trainer.accumulation), trainer.checkpoints
    # Its bytes, which the branch's stream and the run's again reopen from (`_position.stored`).
    if (position := _position.stored(position)) is None:
        raise ValueError("a cooldown branch reads on from the run's data position, and this stream "
                         "keeps none")
    assert run.partition is not None
    began, at, held = time.perf_counter(), state.step, held_rates(rated(state))
    trainer._display.note(f"Cooldown branch from step {run.current}: {steps} steps")
    moving, frozen = apart(state)
    restore, step_at = snapshot(moving), jax.device_put(np.asarray(int(at), at.dtype), at.sharding)
    reading, run.ahead = run.train is not None, None
    if run.train is not None:
        run.train.close()
    # The branch draws its pass counts as its run does: a step it compiles is the run's (row 17806).
    branched = FitRun(run.started, run.startup, current=run.current, partition=run.partition,
                      reads=run.reads, compiled=run.compiled, splits=run.splits, programs=run.programs,
                      marked=run.marked, passes_words=run.passes_words)
    # The branch's own clock of committed tokens, from the run's (`_scheduled`, `FitPlan.committed`).
    counted = interval.branched()
    branched.clock = TokenClock(*counted.clocked(state.pending_tokens))
    starts = trainer._shape.stage_starts
    cooled, done, cut = state, 0, False
    # A rollout run's branch draws from its own states named by its step (`rollout._branched`); its steps run
    # apart from every contest the run's steps hold (`branching`).
    with _branched(trainer.rollout, f"cooldown-{run.current}"), branching():
        opened = stream_reopened(run, plan.dataset, run.partition)
        branched.train = trainer._prefetched(plan, branched, opened, position)
        try:
            ends = plan.dataset.token_ends
            while done < steps:
                # Only a schedule's stages and its end read the branch's committed tokens (`_scheduled`).
                if ends is not None:
                    plan.committed(counted, branched.clock, cooled)
                if schedule_ended(ends, lambda: branched.clock.read) or (cut := run.boundary()):
                    break
                trainer._scheduled(plan, branched)
                read = read_batch(branched, counted, cooled, trainer.rollout, trainer.device_mesh, run.marked,
                                  trainer._shape.examples, agree=branched.agrees(first=not done),
                                  phase="cooldown read", branch=True, objective=trainer._step_objective,
                                  device_steps=trainer.phase_passes.steps)
                if read is None:
                    break
                (batch, device, _), read = read, None
                trainer.phase_passes.at(batch)
                step, _, cooled = trainer._compiled_for(run.compiled, cooled, device, branched, counted,
                                                     reported=run.current)
                factor = decay(shape, done // trainer.accumulation, steps // trainer.accumulation)
                cooled, loss, aux, finite, _, committed = trainer._run_step(
                    step, rates_set(cooled, functools.partial(scaled_rates, held=held, factor=factor)),
                    device, branched.current, sampled=False)
                counted_step(counted, branched, trainer.objective.row_tokens, batch, device, None, loss,
                             finite, committed, aux)
                done, branched.current = done + 1, branched.current + 1
        finally:
            trainer._shape = dataclasses.replace(trainer._shape, stage_starts=starts)
            if branched.train is not None:
                branched.train.close()
            if branched.source is not None:  # a stage's stream not yet handed on (`_scheduled`)
                closed(branched.source)
    counted.check_finite(branched.current, trainer._display)
    run.cooling = pending if cut else None
    run.branched = None if cut else run.current
    if cut:
        trainer._display.note(f"Preempted inside the cooldown from step {run.current}, which a resume runs")
    elif done < steps:
        trainer._display.note(f"The training data ran out {done} steps into the cooldown from step "
                           f"{run.current}, which records no score")
    else:
        cooled = trainer._evaluator().cooled(run, dataclasses.replace(plan, summaries=()),
                                          dataclasses.replace(cooled, step=step_at), shardings,
                                          trainer._compiler.links(trainer.device_mesh),
                                          examples=trainer._consumed(interval, counted))
    if checkpoints is not None and not cut:
        agreed("cooldown record", lambda: checkpoints.cooling(None))
    released(apart(cooled)[0])
    restored = together(restore(), frozen)
    if reading:
        opened = stream_reopened(run, plan.dataset, run.partition)
        run.train = trainer._prefetched(plan, run, opened, position)
    run.other += time.perf_counter() - began
    return restored, cut
