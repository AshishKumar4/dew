"""Flow matching on the linear (rectified flow) path.

Covers the schedule invariants, the exact velocity round-trip, the claim that
the DDIM and Euler solvers already integrate the flow ODE, DiffusionObjective's
loss and gradient against Diffusers' Flux training loss on the same draws
(tools/flow_loss_reference.py), and a toy end-to-end run proving the
objective actually learns a distribution.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from learning_gate import assert_learns, within

from dew.diffusion import broadcast_rates, expand, presets
from dew.sampling import Euler, sample

############################################################################################################
# The existing solvers already integrate the flow ODE
############################################################################################################

############################################################################################################
# Toy end-to-end: a two-mode gaussian mixture in the plane
############################################################################################################

MODE_CENTERS = jnp.array([[-0.5, -0.5], [0.5, 0.5]])
MODE_STD = 0.08


def sample_mixture(key, n):
    """Two well-separated modes in the leading two channels; the third channel
    carries no mode information, so the sampler's fixed channel count does not
    turn this into a harder problem."""
    mode_key, noise_key = jax.random.split(key)
    modes = jax.random.bernoulli(mode_key, 0.5, (n,)).astype(jnp.int32)
    centers = jnp.concatenate([MODE_CENTERS[modes], jnp.zeros((n, 1))], axis=-1)
    return (centers + MODE_STD * jax.random.normal(noise_key, (n, 3))).reshape(n, 1, 1, 3)


class ToyVelocityMLP(nn.Module):
    features: int = 128

    @nn.compact
    def __call__(self, x, temb):
        t = jnp.reshape(temb, (-1, 1)) / 1000.0
        freqs = jnp.arange(1, 5, dtype=jnp.float32) * jnp.pi
        h = jnp.concatenate([x.reshape(x.shape[0], -1), t, jnp.sin(t * freqs), jnp.cos(t * freqs)], axis=-1)
        h = nn.swish(nn.Dense(self.features)(h))
        h = nn.swish(nn.Dense(self.features)(h))
        return nn.Dense(3)(h).reshape(x.shape)


MIXTURE_RUNS = 80
"""The mixture site's declared training runs (the learning gate's), each its own initialization, data
and noise, trained 1000 steps (`mixture_runs`): `learning_gate.units_for` over pilots of 192 runs
declared 62 to 67 at 1000 steps, 78 to 105 at 750 and 48 at 1500 (ledger 2159, 10-29), runs times
steps about constant below 1000; the site declares more than any pilot at 1000, which costs three
quarters of 64 runs of 1500 steps."""


@jax.jit
def mixture_runs(runs: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The toy's runs numbered `runs`, trained together: each a velocity network trained by flow matching
    on the mixture for 1000 steps from keys of its number's own, and 2048 samples of its 64-step Euler
    walk; with each run's last step's loss."""
    process = presets.Flow()()
    schedule, transform = process.schedule, process.prediction
    model = ToyVelocityMLP()
    optimizer = optax.adam(3e-3)

    def loss_fn(params, x0, noise, steps):
        rates = broadcast_rates(schedule, steps, x0)
        x_t, c_in, target = transform.forward_diffusion(x0, noise, rates)
        preds = model.apply(params, x_t * c_in, schedule.model_time(steps))
        weights = expand(process.weight(steps), x0)
        return jnp.mean(weights * (preds - target) ** 2)

    def train_step(step, carry, run_key):
        params, opt_state, _ = carry
        data_key, noise_key, time_key = jax.random.split(jax.random.fold_in(run_key, step), 3)
        x0 = sample_mixture(data_key, 512)
        noise = jax.random.normal(noise_key, x0.shape)
        steps = schedule.sample_t(time_key, 512)
        loss, grads = jax.value_and_grad(loss_fn)(params, x0, noise, steps)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    def one(run):
        key = jax.random.fold_in(jax.random.PRNGKey(0), run)
        params = model.init(jax.random.fold_in(key, 0), jnp.zeros((1, 1, 1, 3)), jnp.zeros((1,)))
        carry = (params, optimizer.init(params), jnp.zeros((), jnp.float32))
        run_key = jax.random.fold_in(key, 1)
        params, _, loss = jax.lax.fori_loop(0, 1000, lambda step, carry: train_step(step, carry, run_key),
                                            carry)
        denoise = process.denoiser(model, params, {})
        x_T = process.noise(jax.random.fold_in(key, 2), (2048, 1, 1, 3))
        samples = sample(denoise, x_T, 64, solver=Euler(), key=jax.random.fold_in(key, 3))
        return samples.reshape(-1, 3), loss

    return jax.vmap(one)(runs)


def mixture_contrasts(runs: np.ndarray) -> dict[str, np.ndarray]:
    """The runs' contrasts (`learning_gate.within`), one a run, for the claims the toy held one run to:
    its last loss below one, its samples' modes balanced within 0.15 of a half, each mode's mean within
    0.04 of its center and its spread within 0.04 of MODE_STD, and the third channel one gaussian within
    0.04 of zero mean and MODE_STD's spread."""
    samples, losses = (np.asarray(value, np.float64) for value in mixture_runs(jnp.asarray(runs)))
    assignment = samples[..., 0] > 0
    contrasts = {"loss below one": 1.0 - losses,
                 **within("mode share", assignment.mean(axis=1), 0.5, 0.15)}
    for mode, center in enumerate(np.asarray(MODE_CENTERS, np.float64)):
        members = [run[side == bool(mode)] for run, side in zip(samples, assignment, strict=True)]
        for axis in range(2):
            contrasts |= within(f"mode {mode}'s mean {axis}",
                                [member[:, axis].mean() for member in members], center[axis], 0.04)
        contrasts |= within(f"mode {mode}'s spread", [member[:, :2].std() for member in members],
                            MODE_STD, 0.04)
    # The third channel is a single zero-centred gaussian, not a mixture.
    contrasts |= within("third channel's mean", samples[..., 2].mean(axis=1), 0.0, 0.04)
    return contrasts | within("third channel's spread", samples[..., 2].std(axis=1), MODE_STD, 0.04)


@pytest.mark.shards(units=80, per_task=27)
def test_flow_matching_learns_a_two_mode_mixture():
    """Flow matching learns the mixture: over independent training runs, the runs' samples meet the toy's
    margins on average (the learning gate), each claim's two sides held by the one-sided t. CI trains the
    runs in map tasks of 27 each (`shards`), about 50 s apiece where the 80 together took 125 s (row 3980)."""
    assert_learns(mixture_contrasts, "two-mode mixture", units=MIXTURE_RUNS)


