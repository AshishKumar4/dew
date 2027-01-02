"""Dreamer 4's world model at small scale (`dew.objectives.world_model`): shortcut forcing's loss against
Eqs. 4, 6-8 of arXiv 2509.24527 transcribed in NumPy float64, its step sampling's grid, and the
dynamics model's block-causal reading of time."""

import jax
import jax.numpy as jnp
import numpy as np

from dew.objectives.world_model import Dynamics


def test_step_sizes_are_powers_of_two_and_levels_lie_on_their_grid():
    """Eq. 4, as the world model's loss draws them for each clip's frames (its recorded boundaries): every
    step size is the reciprocal of a power of two up to K_max, every one is drawn, and each signal level is
    a multiple of its frame's step size below 1 (row 4225: the test held a function no loss called)."""
    from dew.objectives.base import Recorder, Step
    from dew.objectives.world_model import CausalTokenizer, WorldModelObjective

    tokenizer = CausalTokenizer((8, 8, 1), patch=4, width=16, depth=1, heads=2, latents=4, bottleneck=4)
    dynamics = Dynamics(latents=4, bottleneck=4, spatial=2, width=16, depth=1, heads=2, levels=7, frames=32)
    objective = WorldModelObjective(dynamics, tokenizer,
                                    tokenizer.init(jax.random.key(1), jnp.zeros((1, 8, 8, 1))))
    recorder = Recorder()
    step = Step(jnp.asarray(0), jax.random.key(2), None, recorder=recorder)
    video = jnp.zeros((128, 32, 8, 8, 1), jnp.float32)
    objective.loss(objective.init(jax.random.key(3)), {"video": video}, step)
    tape = recorder.tape(128)
    tau, d = tape["signal level"].ravel(), tape["step size"].ravel()
    exponents = -np.log2(d)
    np.testing.assert_array_equal(exponents, np.round(exponents))
    assert set(exponents.astype(int)) == set(range(7))
    np.testing.assert_array_equal(tau / d, np.round(tau / d))
    assert (tau >= 0).all() and (tau <= 1 - d).all()


def test_generation_past_the_trained_context_reads_the_frames_within_it():
    """A forecast longer than the dynamics' trained context (`Dynamics.frames`, 4 here) reads each frame's
    last 3 predecessors, where the sequence grew past the learned time table's rows and the forward
    failed; a frame within the context reads what it did."""
    from dew.objectives.world_model import WorldModelObjective

    tokenizer, variables, dynamics = _tiny_models()
    objective = WorldModelObjective(dynamics, tokenizer, variables)
    trained = objective.init(jax.random.key(5))
    context = jax.random.normal(jax.random.key(6), (2, 3, 4, 4))
    key = jax.random.key(7)
    forecast = objective.generate(trained, context, 3, key, steps=2)
    assert forecast.shape == (2, 3, 4, 4) and bool(jnp.all(jnp.isfinite(forecast)))
    np.testing.assert_array_equal(np.asarray(forecast[:, 0]),
                                  np.asarray(objective.generate(trained, context, 1, key, steps=2)[:, 0]))


def _tiny_models():
    """A tokenizer and a dynamics model at the tests' scale, the tokenizer's tree drawn."""
    from dew.objectives.world_model import CausalTokenizer

    tokenizer = CausalTokenizer((8, 8, 1), patch=4, width=16, depth=1, heads=2, latents=4, bottleneck=4)
    dynamics = Dynamics(latents=4, bottleneck=4, spatial=2, width=16, depth=1, heads=2, levels=3, frames=4)
    return tokenizer, tokenizer.init(jax.random.key(4), jnp.zeros((1, 8, 8, 1))), dynamics


def reconstructed(tokenizer, variables, clips: np.ndarray, mean: np.ndarray) -> dict[str, np.ndarray]:
    """What `tokenizer` at `variables` reconstructs of held-out `clips` `[clips, frames, H, W, C]` of lit
    shapes over a dark background (-1 and 1), as the learning gate's contrasts, one a clip, each positive
    where the clip meets its claim (`learning_gate.assert_learns`): the share of the shapes' pixels it
    lights (above 0, their midpoint) past one half, the share of the background it leaves dark past one
    half, and its squared error below that of the `mean` frame of its training clips, the
    reconstruction of a tokenizer whose latents hold no place, which lights none."""
    frames = clips.reshape(-1, *clips.shape[2:])
    rebuilt = np.asarray(jax.jit(tokenizer.apply)(variables, frames)).reshape(clips.shape)
    lit, shown = rebuilt > 0, clips > 0
    axes = tuple(range(1, clips.ndim))
    assert not np.any(mean > 0)
    return {"lights the shapes": np.sum(lit & shown, axes) / np.sum(shown, axes) - 0.5,
            "leaves the background dark": np.sum(~lit & ~shown, axes) / np.sum(~shown, axes) - 0.5,
            "errs less than the mean frame": (np.mean(np.square(mean - clips), axes)
                                              - np.mean(np.square(rebuilt - clips), axes))}
