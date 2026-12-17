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





OTHER_RAMPS = {"no step of which ends at its position": (16, 16, 32),
               "a step of which ends there, its next another": (8, 8, 24)}
"""Ramps a run ramped from 8 records a step to 32 at once is resumed under at its first step's position (each
its start, increment and samples): from 16, and from 8 by 8, its next step 16 records."""


@pytest.mark.parametrize("other", list(OTHER_RAMPS))
def test_a_ramped_run_resumed_under_another_ramp_restarts_or_is_refused(tmp_path, other):
    """A run of batches of 32 whose ramp starts at 8 records a step, checkpointed at its first step's 8
    records, resumed under another ramp (`OTHER_RAMPS`): one no step of which ends there, or one a step of
    which does, whose next step reads other records than the run's would: a relaxed resume starts its data
    again and trains on to its steps, an exact one refuses the position as another plan's (`PlanChanged`, row
    17437: the ramp's refusal was no plan's, which ended the relaxed resume too; row 17581: a ramp ending a
    step there resumed into its own steps, its plan stating none of them); under its own ramp, an exact
    resume trains on."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)

    def fit(ramp: Ramp, steps: int, data_resume: str):
        loader = ramped(compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32),
                                resume=data_resume), ramp)
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    own = Ramp(start=8, increment=24, samples=8)
    fit(own, 1, "relaxed")
    start, increment, samples = OTHER_RAMPS[other]
    resumed = Ramp(start=start, increment=increment, samples=samples)
    with pytest.raises(PlanChanged):
        fit(resumed, 3, "exact")
    assert int(fit(own, 2, "exact").step) == 2
    assert int(fit(resumed, 3, "relaxed").step) == 3


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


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


@pytest.mark.parametrize("saved", ["a ramp over an elastic read", "a per-share read"])
def test_a_ramped_run_over_another_read_resumed_over_a_global_order_restarts_or_is_refused(tmp_path, saved):
    """A run whose position is another read's, checkpointed at its first step: its ramp's over an elastic read
    (`Pipeline.elastic`), or a per-share read's own, its bare cursor (`read="streamed"`), resumed with a ramp
    over the corpus's global order: its position is another lowering's, which a relaxed resume starts the
    data again past, training on to its steps, and an exact one refuses (`PlanChanged`, row 17437: the global
    ramp read the elastic one's position as a global count and refused it plainly; row 17579: it took a
    per-share read's for damaged bytes, a hard error a relaxed resume ended at too)."""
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
    else:
        elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
        fit(ramped(compile(elastic, resume="relaxed"), ramp), 1, "relaxed")
    globally = Pipeline(Memory({"x": x})).repeat().batch(32)
    with pytest.raises(PlanChanged):
        fit(ramped(compile(globally, resume="exact"), ramp), 3, "exact")
    assert int(fit(ramped(compile(globally, resume="relaxed"), ramp), 3, "relaxed").step) == 3
