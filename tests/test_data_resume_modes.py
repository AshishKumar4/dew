"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import dataclasses

import numpy as np
import pytest
from recording import RecordingTracker
from test_run_budgets import BATCH, PEAK, Pulled, records

from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.optim import OptimConfig
from dew.training import Checkpoints, Trainer, TrainerAdvanced


def _fit(directory, seed: int, steps: int, *, data_resume: str = "relaxed"):
    """`Pulled` trained over a shuffle of seed `seed` of one corpus to `steps`, checkpointed in `directory`
    at every step, and what its run reported."""
    (x,) = records(0)
    chain = Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)
    tracker = RecordingTracker()
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker,
                      advanced=TrainerAdvanced(data_resume=data_resume))
    state = trainer.fit(chain, steps=steps, log_every=1, checkpoint_every=1)
    return state, tracker



def test_a_step_compiled_ahead_over_a_resume_opens_its_shares_stream_once(tmp_path):
    """The batch a step compiled ahead of a resume starts on (`first_step_batch`) is read from its share's
    training stream opened once, its data resume decided, its position restored and its first batch read
    on that one stream (`dew.training._fit.resumed_first`), where a read to decide the resume and another
    to read the batch each opened and restored it (product audit, 2026-12-03): the batch the run reads on
    to, its third over unchanged data resumed at step 2, and over data shuffled otherwise the new order's
    first, as the run starts its data again."""
    from dew.data.compile import compile
    from dew.training.ahead import first_step_batch

    _fit(tmp_path, seed=1, steps=2)
    (x,) = records(0)
    for seed, at in ((1, 2), (2, 0)):
        loader, opened = compile(Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)), []

        def train(partition, loader=loader, opened=opened):
            opened.append(partition)
            return loader.train(partition)

        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)))
        batch = first_step_batch(trainer, dataclasses.replace(loader, train=train), steps=4)
        assert len(opened) == 1, opened
        stream = loader.train(opened[0])
        for _ in range(at):
            next(stream)
        np.testing.assert_array_equal(batch["x"], next(stream)["x"])


RAMP_RESUMES = {"8 records a step then 32, under one no step of which ends there": ((8, 24, 8), (16, 16, 32)),
                "8 records a step then 32, under one a step of which ends there, its next another":
                    ((8, 24, 8), (8, 8, 24)),
                "no ramp, under one a step of which ends there, its next another": (None, (8, 8, 48))}
"""Ramps a run is saved under at its first step's position and resumed under (each its start, increment and
samples; None, none): one ramping from 8 records a step to 32 at once, at 8 records, resumed from 16, and from
8 by 8, its next step 16 records; one of no ramp, at 32 records, resumed from 8 by 8 over 48, a step of which
ends at 32 and its next reads 24."""


@pytest.mark.parametrize("ramps", list(RAMP_RESUMES))
def test_a_ramped_run_resumed_under_another_ramp_restarts_or_is_refused(tmp_path, ramps):
    """A run of batches of 32 under a ramp or none, checkpointed at its first step, resumed under another ramp
    (`RAMP_RESUMES`): one no step of which ends at its position, or one a step of which does, whose next step
    reads other records than the run's would: a relaxed resume starts its data again and trains on to its
    steps, an exact one refuses the position as another plan's (`PlanChanged`, row 17437: the ramp's refusal
    was no plan's, which ended the relaxed resume too; row 17581: a ramp ending a step there resumed into its
    own steps, its plan stating none of them, and its review: a run of no ramp stated none, read as a position
    an earlier Dew saved); under its own, an exact resume trains on."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)

    def fit(ramp: tuple[int, int, int] | None, steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        loader = read if ramp is None else ramped(read, Ramp(*ramp))
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    saved, other = RAMP_RESUMES[ramps]
    fit(saved, 1, "relaxed")
    with pytest.raises(PlanChanged):
        fit(other, 3, "exact")
    assert int(fit(saved, 2, "exact").step) == 2
    assert int(fit(other, 3, "relaxed").step) == 3


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


def test_a_ramped_position_saved_before_plans_stated_its_steps_restarts_or_is_refused(tmp_path, monkeypatch):
    """A run of batches of 32 ramping from 8 records a step to 32 at once, checkpointed at its first step's 8
    records by a Dew before plans stated a ramp's steps (`RAMP_STEPS`), resumed under a ramp from 8 by 8, a
    step of which ends there, its next another: nothing the position holds states the ramp that saved it, so
    an exact resume is refused, under its own ramp too, and a relaxed one starts its data again and trains on
    to its steps (row 17581's review: it resumed into the other ramp's steps, on a warning)."""
    import importlib

    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import RAMP_STEPS, PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)
    compiled = importlib.import_module("dew.data.compile")
    made = compiled._training_plan

    def earlier(*args, **kwargs):
        plan = made(*args, **kwargs)
        return dataclasses.replace(plan, derived={name: fact for name, fact in plan.derived.items()
                                                  if name != RAMP_STEPS})

    def fit(ramp: tuple[int, int, int], steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(ramped(read, Ramp(*ramp)), steps=steps, log_every=1, checkpoint_every=1)

    with monkeypatch.context() as patched:
        patched.setattr(compiled, "_training_plan", earlier)
        fit((8, 24, 8), 1, "relaxed")
    for ramp in ((8, 8, 24), (8, 24, 8)):
        with pytest.raises(PlanChanged):
            fit(ramp, 3, "exact")
    assert int(fit((8, 8, 24), 3, "relaxed").step) == 3


def test_a_run_over_a_global_order_resumed_over_an_elastic_read_restarts_or_is_refused(tmp_path):
    """A run over a corpus's global order, checkpointed at its first step, resumed over the same corpus read
    elastically (`Pipeline.elastic`), with no ramp: its position is another lowering's, which a relaxed
    resume starts the data again past, training on to its steps, and an exact one refuses (`PlanChanged`,
    row 17475's review: the elastic read took the global position for a damaged share's)."""
    from dew.data.compile import compile
    from dew.data.plan import PlanChanged

    (x,) = records(0)

    def fit(chain, steps: int, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(compile(chain, resume=data_resume), steps=steps, log_every=1, checkpoint_every=1)

    fit(Pipeline(Memory({"x": x})).repeat().batch(32), 1, "relaxed")
    elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
    with pytest.raises(PlanChanged):
        fit(elastic, 3, "exact")
    assert int(fit(elastic, 3, "relaxed").step) == 3


@pytest.mark.parametrize("saved", ["a ramp over an elastic read", "a per-share read", "arrays handed whole"])
def test_a_ramped_run_over_another_read_resumed_over_a_global_order_restarts_or_is_refused(tmp_path, saved):
    """A run whose position is another read's, checkpointed at its first step: its ramp's over an elastic read
    (`Pipeline.elastic`), a per-share read's own, its bare cursor (`read="streamed"`), or a run's handed its
    arrays whole, its count of steps (`dew.data.handed`), resumed with a ramp over the corpus's global order:
    its position is another lowering's, which a relaxed resume starts the data again past, training on to
    its steps, and an exact one refuses (`PlanChanged`, row 17437: the global ramp read the elastic one's
    position as a global count and refused it plainly; row 17579 and its review: it took a per-share read's,
    and a handed batch's count, for damaged bytes, a hard error a relaxed resume ended at too)."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)
    ramp = Ramp(start=8, increment=24, samples=8)

    def fit(loader, steps: int, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    if saved == "a per-share read":
        fit(compile(Pipeline(Memory({"x": x})).repeat().batch(32), read="streamed"), 1, "relaxed")
    elif saved == "arrays handed whole":
        fit({"x": x[:32]}, 1, "relaxed")
    else:
        elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
        fit(ramped(compile(elastic, resume="relaxed"), ramp), 1, "relaxed")
    globally = Pipeline(Memory({"x": x})).repeat().batch(32)
    with pytest.raises(PlanChanged):
        fit(ramped(compile(globally, resume="exact"), ramp), 3, "exact")
    assert int(fit(ramped(compile(globally, resume="relaxed"), ramp), 3, "relaxed").step) == 3
