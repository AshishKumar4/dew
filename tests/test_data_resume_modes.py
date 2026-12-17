"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import dataclasses

import numpy as np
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





def test_a_ramped_run_resumed_under_a_ramp_no_step_of_which_ends_at_its_position_restarts_or_is_refused(
        tmp_path):
    """A run of batches of 32 whose ramp starts at 8 records a step, checkpointed at its first step's 8
    records, resumed under a ramp from 16, no step of which ends there: a relaxed resume starts its data
    again and trains on to its steps, an exact one refuses the position as another plan's (`PlanChanged`, row
    17437: the ramp's refusal was no plan's, which ended the relaxed resume too)."""
    import pytest

    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)

    def fit(ramp: Ramp, steps: int, data_resume: str):
        loader = ramped(compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32)), ramp)
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    fit(Ramp(start=8, increment=24, samples=8), 1, "relaxed")
    other = Ramp(start=16, increment=16, samples=32)
    with pytest.raises(PlanChanged):
        fit(other, 3, "exact")
    assert int(fit(other, 3, "relaxed").step) == 3
