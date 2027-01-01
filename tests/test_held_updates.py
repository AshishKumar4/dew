"""Optimizers that hold an update back on some calls (`dew.held_updates`): the run's clocks count the
updates they apply, a resume inside a held window lands where the whole run does, and one whose state
does not say which call applied an update is refused (row 1870)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, dataset
from recording import RecordingTracker
from test_trainer import PaddedTokenRegression, Targeted, TokenRegression, make_trainer

from dew.objectives.base import Aux
from dew.training import Trainer
from dew.training.observe import Observe


def held_optimizer(held: str, rate: float = 0.1):
    """An optimizer that applies an update every second call, holding the first back: optax's
    `MultiSteps`, alone, after a stateless transform in a chain or a named chain, or around an optimizer
    whose hyperparameters it injects; or `apply_every` last in a chain, which sums the two calls'
    updates where `MultiSteps` averages them."""
    multi = optax.MultiSteps(optax.sgd(rate), every_k_schedule=2).gradient_transformation()
    return {"multi_steps": multi,
            "chained": optax.chain(optax.clip_by_global_norm(1e6), multi),
            "named": optax.named_chain(("clip", optax.clip_by_global_norm(1e6)), ("held", multi)),
            "injected": optax.MultiSteps(optax.inject_hyperparams(optax.sgd)(learning_rate=rate),
                                         2).gradient_transformation(),
            "apply_every": optax.chain(optax.sgd(rate / 2), optax.apply_every(2))}[held]


class Drawing(TokenRegression):
    """`TokenRegression`, reporting a uniform draw of the step's examples' key (`Step.example_key`),
    which a trace of its shapes alone holds none of."""

    def loss(self, variables, batch, step):
        loss, aux = super().loss(variables, batch, step)
        drawn = jnp.zeros(()) if step.example_key is None else jax.random.uniform(step.example_key)
        return loss, Aux({**aux.metrics, "draw": drawn})


@pytest.fixture(scope="module")
def accumulated():
    tracker = RecordingTracker()
    state = make_trainer(objective=Drawing(), tracker=tracker, accumulation=2).fit(
        dataset(), tokens=30, log_every=1)
    return clocks(state, tracker)


def clocks(state, tracker):
    return int(state.step), int(state.updates), [row["train/committed_tokens"] for _, row in tracker.scalars
                                                 if "train/committed_tokens" in row]


@pytest.mark.parametrize("held", ["multi_steps", "chained", "named", "injected", "apply_every"])
def test_an_optimizer_that_holds_updates_back_counts_its_clocks_by_the_updates_it_applies(held, accumulated):
    """Apply every other call. Neither weights nor EMA may change before the update, and the token
    budget must include both calls. Compare against the same job using the trainer's accumulation."""
    tracker = RecordingTracker()
    trainer = make_trainer(objective=Drawing(), optimizer=held_optimizer(held), tracker=tracker)
    snapshots = Observe(1, lambda state: (state.variables, state.ema, state.updates))
    initial = trainer.initial_state()
    before = jax.device_get((initial.variables, initial.ema))
    state = trainer.fit(dataset(), tokens=30, log_every=1, observe=snapshots)
    assert clocks(state, tracker) == accumulated == (4, 2, [0, 24, 0, 56])
    draws = {row["train/draw"] for _, row in tracker.scalars if "train/draw" in row}
    assert len(draws) == len(snapshots.values) == 4
    for step, (params, ema, count) in snapshots.values:
        after = params, ema
        for old, new in zip(before, after, strict=True):
            same = jax.tree.all(jax.tree.map(np.array_equal, old, new))
            assert same == bool(step % 2) and int(count) == step // 2
        before = after


def test_a_token_budget_ends_at_the_update_whose_held_tokens_reach_it():
    """The third input crosses 40 tokens only when the first two have been retained."""
    # A transform that follows a held update can still change a parameter on a held call.
    refused = make_trainer(objective=Drawing(), optimizer=optax.chain(optax.apply_every(2), optax.sgd(0.1)))
    with pytest.raises(ValueError):
        refused.compile(refused.initial_state(), next(Counting()))
    multi = optax.MultiSteps(optax.sgd(0.1), every_k_schedule=3).gradient_transformation()
    held = make_trainer(objective=PaddedTokenRegression(), optimizer=multi).fit(dataset(), tokens=40)
    window = make_trainer(objective=PaddedTokenRegression(), accumulation=3).fit(dataset(), tokens=40)
    assert (int(held.step), int(held.updates)) == (int(window.step), int(window.updates)) == (3, 1)


def test_a_held_optimizers_window_keeps_its_inputs_past_a_step_that_is_not_finite():
    """With no loss scale, a step that is not finite under an optimizer that holds updates back
    (`optax.MultiSteps` of two, which skips a non-finite input) is rejected whole, the optimizer's window
    kept: targets 1, then one not finite, then 3 land where 1 then 3 do, the window closing on the two
    finite inputs. A gated step handed the optimizer a zero input, which closed its window on the first
    and the zero and dropped what the window held (the theme's head review, F1)."""
    rows = jax.device_count()

    def landed(targets):
        held = optax.MultiSteps(optax.sgd(0.1), 2, should_skip_update_fn=optax.skip_not_finite)
        trainer = Trainer(Targeted(), held.gradient_transformation(), key=jax.random.key(0))
        state = trainer.initial_state()
        step = trainer.compile(state, {"target": jnp.zeros((rows,), jnp.float32)})
        for target in targets:
            state, *_ = step(state, {"target": jnp.full((rows,), target, jnp.float32)})
        return state

    poisoned, clean = landed((1.0, float("nan"), 3.0)), landed((1.0, 3.0))
    assert int(poisoned.updates) == int(clean.updates) == 1
    np.testing.assert_array_equal(np.asarray(poisoned.variables["params"]["p"]),
                                  np.asarray(clean.variables["params"]["p"]))
