"""`Trainer.fit(observe=Observe(every, call))`: values of the state taken inside one fit, at a
cadence of their own and at the run's last step, in place of a fit called once per stage.

An observation is copied home before the next step donates the state it was taken from, so the
EMA tree a call returns is a snapshot. A resumed fit drops what a failed run observed past its
restored step, and a fit that finds the run complete observes its final state once.
"""

import jax
import numpy as np
import optax
import pytest
from affine_run import Regression, dataset
from recording import preempting

from dew.training import Checkpoints, Layout, Observe, Trainer, TrainerAdvanced
from dew.training.runtime import Preempted


def trainer(directory=None, tracker=None) -> Trainer:
    return Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0),
                   advanced=TrainerAdvanced(layout=Layout(min_shard=1)),
                   checkpoints=None if directory is None else Checkpoints(str(directory)), tracker=tracker)


def averaged(state):
    return state.averaged


def kernels(observe: Observe) -> dict[int, np.ndarray]:
    return {step: value["params"]["Dense_0"]["kernel"] for step, value in observe.values}


def kernel(state) -> np.ndarray:
    return np.asarray(state.averaged["params"]["Dense_0"]["kernel"])


def test_a_resumed_fit_continues_its_observers_ledger_and_a_complete_run_is_observed_once(tmp_path):
    """A fit resumed at step 4 drops what a failed run observed past it, steps it will not observe
    again among them, and observes on; a fit that finds the run complete calls the observer once
    for its final state, and not again when asked again."""
    observe = Observe(2, averaged)
    trainer(tmp_path / "run").fit(dataset(), steps=4, log_every=1, checkpoint_every=2, observe=observe)
    assert [step for step, _ in observe.values] == [2, 4]
    stale = jax.tree.map(np.zeros_like, observe.values[-1][1])
    observe.values += [(5, stale), (7, stale)]
    resumed = trainer(tmp_path / "run").fit(dataset(), steps=6, log_every=1, checkpoint_every=2,
                                            observe=observe)
    assert [step for step, _ in observe.values] == [2, 4, 6]
    np.testing.assert_array_equal(kernels(observe)[6], kernel(resumed))

    calls = []
    fresh = Observe(2, lambda state: calls.append(int(state.step)) or averaged(state))
    for _ in range(2):
        trainer(tmp_path / "run").fit(dataset(), steps=6, log_every=1, observe=fresh)
    assert calls == [6] and [step for step, _ in fresh.values] == [6]
    np.testing.assert_array_equal(kernels(fresh)[6], kernels(observe)[6])


def test_a_preempted_fit_observes_the_step_it_stopped_at(tmp_path):
    """A preemption stops the run off the cadence, after step 4: that step, the one its
    checkpoint holds, is the run's last and is observed before fit raises."""
    observe = preempting(3, every=10, call=averaged)
    with pytest.raises(Preempted):
        trainer(tmp_path / "run").fit(dataset(), steps=20, log_every=1, observe=observe)
    assert [step for step, _ in observe.values] == [4]
    assert Checkpoints(str(tmp_path / "run")).latest == 4
