"""Published scheduler files, reconstructed by `SourceSchedule` from their own configs.

Each case's trajectory and gradient are held to the ones the source scheduler
class walks (tools/diffusers_source_reference.py), and a grid's own limits, a
row walked alone and a seeded Brownian path, to what the source does there.
"""

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffusion_support import SourceOracle, ZeroEndpoint, relative_gap, source_final, source_walked, walk
from reference_error import (
    as_given,
    assert_as_exact,
    assert_as_exact_over_orders,
    assert_computes_the_oracle,
    declared_seeds,
    distance,
    equations,
    indexed_recording,
    recording,
)

from dew.diffusion import DirectPredictionTransform, KarrasVENoiseScheduler, Process
from dew.sampling import DPMSolverSDE, sample

DIFFUSERS_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "diffusers"
SOURCE = json.loads((DIFFUSERS_FIXTURES / "source_schedulers.json").read_text())
SOURCE_ARRAYS = np.load(DIFFUSERS_FIXTURES / "source_schedulers.npz")
SOURCE_ROUNDING = np.load(DIFFUSERS_FIXTURES / "source_rounding.npz")
SOURCE_SEEDS = DIFFUSERS_FIXTURES / "source_seeds.npz"


@functools.cache
def source_seeded():
    """The seeded pointwise cases' trajectory gradients over check 1's seeds
    (`tools/diffusers_source_reference.py seeds`), each name's arrays under its own prefix: a fetched fixture
    (`recording`), read where a test reads it, so a collection that fetched none collects the file
    (verdict.sh's main-tip collection)."""
    return recording(SOURCE_SEEDS)


def source_case(name: str):
    """The reconstructed process, grid and solver of a fixture case, with the
    initial latent the reference walked from."""
    from dew.diffusion.schedules.source import SourceSchedule

    config = json.loads(str(SOURCE_ARRAYS[f"{name}.config"]))
    schedule = SourceSchedule.from_config(config)
    process, times = schedule.sampling(SOURCE["cases"][name]["steps"])
    return schedule, process, times, jnp.asarray(SOURCE_ARRAYS[f"{name}.x_T"])


def source_gradient_over_orders(final, initial, cotangent) -> None:
    """Pixel permutations move CFG's variance reductions alone.

    The pointwise oracle and the per-sample quantile commute with the same
    permutation of input and cotangent. The generating tool checks the
    float64 VJP's invariance and records each reference distance. A single
    draw concentrates on the few unclipped entries; 52 orders average the
    reference's reduction roundings before the factor-two comparison. The
    measured RMS ratios are 0.90/0.60/0.90 on default/AVX/Ice Lake CPU codegen.
    """
    gradient = jax.jit(lambda value, cot: jax.vjp(final, value)[1](cot)[0])
    truth = SOURCE_ARRAYS["cfg.epsilon.grad"]
    distances = []
    for order in SOURCE_ROUNDING["orders"]:
        def moved(value, order=order):
            return np.asarray(value).reshape(initial.shape[0], -1)[:, order].reshape(initial.shape)
        actual = gradient(jnp.asarray(moved(initial)), jnp.asarray(moved(cotangent)))
        distances.append(distance(actual, moved(truth)))
    assert_as_exact_over_orders(distances, SOURCE_ROUNDING["cfg.epsilon.distances"], "cfg.epsilon")


@pytest.mark.parametrize("name", sorted(name for name in SOURCE["cases"] if not name.startswith("dpm_sde.")))
def test_source_config_rebuilds_its_scheduler_trajectory_and_gradient(name):
    """Every published scheduler file the reference tool saved, rebuilt from
    that file alone: its beta table, the standard deviation its
    `init_noise_sigma` draws, the model time at each grid point, the latent
    after every interval and the vector-Jacobian product of the last one
    through the whole trajectory.

    The reference calls the actual scheduler class, saves its config before
    `set_timesteps` and walks every call a pipeline makes, so a spacing,
    sigma transformation, terminal sigma, clipping order or stage placement
    that this reconstruction read differently would move the trajectory.
    A stochastic class integrates the exact draws `sample` folds per step, and
    `DPMSolverSDEScheduler`'s walk integrates the draws its own `torchsde`
    tree answered, whose interval the reconstruction is checked to prepare.
    Every native walk and VJP runs in float32.

    The walk is held to the source's own rounding from its float64
    evaluation, which widens every scheduler table, so its truth shares no
    float32 arithmetic with the reference whose rounding it measures: every
    case is on par over the seeds its recording declares (check 1,
    source_seeds.npz), each seed an independent initial state and cotangent
    of 768 entries, its latents (a guided case's last, as its pipeline
    returns it) and their VJP, a thresholding case's draws clear of its
    clip, and DDIM's thresholding over its first two steps
    (tools/diffusers_source_reference.py's `SEEDED_STEPS`), its whole walk
    beside them within 1e-4 of the source's. CFG epsilon's
    seeds hold its walk; its VJP instead averages 52 pixel orders of its
    per-sample variance reductions.
    """
    schedule, process, times, x_T = source_case(name)
    rescale = SOURCE["cases"][name]["guidance"]
    if f"{name}.betas" in SOURCE_ARRAYS:
        np.testing.assert_allclose(schedule.betas, SOURCE_ARRAYS[f"{name}.betas"],
                                   atol=1e-5, rtol=1e-5)
    expected_times = SOURCE_ARRAYS[f"{name}.grid_times"]
    model_times = np.asarray(process.sampler_schedule.model_time(times[:-1]))
    assert model_times.shape == expected_times.shape
    np.testing.assert_allclose(model_times, expected_times, atol=1e-3, rtol=1e-6)
    prior = float(process.sampler_schedule.prior_scale())
    assert abs(prior - float(SOURCE_ARRAYS[f"{name}.prior"])) < 1e-5 * max(prior, 1.0)
    seeds = declared_seeds(SOURCE_SEEDS)[name]
    seeded_steps = int(source_seeded()[f"{name}.steps"])
    if seeded_steps != len(times) - 1:
        # A case whose seeds walk a shorter grid (`SEEDED_STEPS`: DDIM's thresholding conditioned over its
        # first two steps) walks its whole grid as well, from the recorded start (train 1419).
        expected = SOURCE_ARRAYS[f"{name}.latents"]
        latents = walk(schedule.solver, process, SourceOracle(), x_T, times)
        assert latents.shape == expected.shape and relative_gap(latents, expected) < 1e-4
    walked, grid = schedule.sampling(seeded_steps)
    arm = source_walked(schedule, walked, grid, rescale, SOURCE["label"], SOURCE["guidance_scale"],
                        gradient=name != "cfg.epsilon")
    draw, recorded, truth = indexed_recording(source_seeded(), name, seeds)
    seeded = jax.jit(arm)
    assert_as_exact(lambda index, inputs: seeded(inputs), recorded, draw, name, seeds=seeds, truth_fn=truth)
    if name == "cfg.epsilon":
        final = source_final(schedule, process, times, rescale, SOURCE["label"], SOURCE["guidance_scale"])
        source_gradient_over_orders(final, x_T, jnp.asarray(SOURCE_ARRAYS[f"{name}.cotangent"]))


REPEATED_SEEDS = 8
"""Check 1's declared seeds for the repeated-model-time walks (`seeds_for`, paired)."""
REPEATED_EULER_RANGE = {"sigma_min": 30000, "sigma_max": 80000}


@pytest.mark.parametrize("kind, extra", [
    ("EulerDiscrete", REPEATED_EULER_RANGE),
    ("KDPM2Discrete", {}),
    ("DPMSolverMultistep", {"solver_order": 1}),
])
def test_source_grids_walk_repeated_initial_model_times(kind, extra):
    """Repeated model times keep their own sigma rows, as an explicitly indexed source walk does:
    over drawn starting latents, each walked latent on par with the source's own float32 walk against
    the class's independent float64 oracle's walk (check 1, tools/float64_schedulers.py), at the float32
    walk's integer times."""
    _check_repeated_walk(kind, extra)


def _check_repeated_walk(kind, extra, *, stored_rates=False):
    import torch
    from diffusers.schedulers import (
        scheduling_dpmsolver_multistep,
        scheduling_euler_discrete,
        scheduling_k_dpm_2_discrete,
    )
    from tool_support import scheduler_oracles

    from dew.diffusion.schedules.source import SourceSchedule

    modules = {"EulerDiscrete": scheduling_euler_discrete,
               "KDPM2Discrete": scheduling_k_dpm_2_discrete,
               "DPMSolverMultistep": scheduling_dpmsolver_multistep}
    module = modules[kind]
    config = {"_class_name": kind + "Scheduler", "beta_schedule": "squaredcos_cap_v2",
              "use_karras_sigmas": True, **extra}
    schedule = SourceSchedule.from_config(config)
    process, times = schedule.sampling(6)
    model_times = np.asarray(process.sampler_schedule.model_time(times[:-1]))
    assert np.count_nonzero(model_times == model_times[0]) > 1
    sigmas = process.sampler_schedule.sigmas(times)
    assert np.all(np.diff(sigmas) < 0)
    model = SourceOracle()
    denoise = process.denoiser(model, {}, {})

    def draw(seed):
        return (np.random.default_rng([7, seed]).normal(size=(2, 3, 64)).astype(np.float32),)

    @as_given
    def dew(initial):
        _, walked = sample(denoise, jnp.asarray(initial), solver=schedule.solver, key=0,
                           times=times, final_denoise=False, record=lambda x, state, denoised: x)
        return {f"step {index}": np.asarray(latent) for index, latent in enumerate(walked)}

    oracles = scheduler_oracles()

    published = getattr(module, kind + "Scheduler").from_config(config)
    published.set_timesteps(6)
    published_sigmas = published.sigmas.clone()
    published = published.timesteps.clone()

    def source_walk(initial, dtype):
        library = getattr(module, kind + "Scheduler").from_config(config)
        source = oracles.oracle_of(library) if dtype == torch.float64 else library
        source.set_timesteps(6)
        if stored_rates:
            source.sigmas = published_sigmas.to(dtype)
        # A pipeline can choose its first sigma by index, without a model-time lookup.
        source.set_begin_index(0)
        if dtype == torch.float64 and not published.is_floating_point():
            # Integer conditioning times are the published ones, not a float64 rounding of them.
            source.timesteps = published
        x = torch.tensor(initial, dtype=dtype)
        latents = []
        for index, time in enumerate(source.timesteps):
            scaled = source.scale_model_input(x, time)
            prediction = torch.sin(scaled) * 0.07 + time * 0.001
            x = source.step(prediction, time, x).prev_sample
            if kind != "KDPM2Discrete" or index % 2 == 1 or index == len(source.timesteps) - 1:
                latents.append(x.numpy().copy())
        # A leaf a step, so each step is judged on its own, as the walk records it.
        return {f"step {index}": latent for index, latent in enumerate(latents)}

    reference = as_given(lambda initial: source_walk(np.asarray(initial, np.float32), torch.float32))
    truth = as_given(lambda initial: source_walk(np.asarray(initial), torch.float64))
    assert_as_exact(dew, reference, draw, f"{kind} repeated model time", seeds=REPEATED_SEEDS,
                    truth_fn=truth)


def walked(config: dict, steps: int) -> jax.Array:
    """Each interval's new state as the source `config`'s own solver walks `steps` of its grid,
    from one fixed latent (`walk`)."""
    from dew.diffusion.schedules.source import SourceSchedule

    schedule = SourceSchedule.from_config(config)
    process, times = schedule.sampling(steps)
    return walk(schedule.solver, process, SourceOracle(), jax.random.normal(jax.random.PRNGKey(3), (2, 3, 4)),
                times)


def test_source_euler_walk_rounds_as_the_source_on_its_stored_rates():
    """Hold the high-sigma walk to float64 on the stored float32 rates too.

    Rebuilding the table in float64 includes table quantization in both arms'
    errors. Widening the stored rates isolates the walk's arithmetic, where
    summing the clean and noise components cancels terms of magnitude 80000
    in the first step whose result is about 13000.
    """
    _check_repeated_walk("EulerDiscrete", REPEATED_EULER_RANGE, stored_rates=True)


@pytest.mark.parametrize("share", [0.7, 1.0], ids=["inside", "top"])
def test_a_brownian_walks_derivative_in_its_first_time_reads_its_paths_slope(share):
    """A `DPMSolverSDE` walk over a traced grid, its state made over the grid's values (`initial=`), moves
    with its first time as its path does there: one step from x_T = 0 under a clean prediction of zero is the
    path's increment over the step, normalized and scaled by its ancestral noise, (W(e) - W(s)) /
    sqrt(s - e) up(s, e) (the step's middle reads a zero prediction), whose derivative in s reads W's slope,
    the finest cell's of a bridge two levels deep, s inside one (the review of train 1529's fix-forwards:
    the start's value, made from the grid's values, moved with no time) or at the bridge's top, where a walk
    from the schedule's first time starts and a descent's clip to the interval splits its slope in half
    (train 1534's F4: the slope its state held there was the whole, twice the path's)."""
    from dew.diffusion.schedules.common import ancestral_step
    from dew.sampling.solvers.brownian import _Brownian, _brownian_walk

    with jax.enable_x64(new_val=True):
        schedule = KarrasVENoiseScheduler(sigma_min=0.5, sigma_max=4.5, rho=1.0)
        process = Process(schedule, DirectPredictionTransform())
        solver = DPMSolverSDE(depth=2, seed=3)
        x = jnp.zeros((1, 2), jnp.float64)
        first, last = (jnp.asarray(at * schedule.T, jnp.float64) for at in (share, 0.4))
        initial = solver.init(x, np.asarray([first, last]), process, key=jax.random.key(0))

        def walked(start):
            return sample(process.denoiser(ZeroEndpoint(), {}, {}), x, solver=solver, key=jax.random.key(0),
                          times=jnp.stack([start, last]), initial=initial, final_denoise=False)

        def stepped(start):
            s, e = (jnp.min(process.rates(jnp.full((1,), time), like=x)[1]) for time in (start, last))
            bridge = _Brownian(jax.random.PRNGKey(3), jnp.float32(0.5), jnp.float32(4.5))
            increment = _brownian_walk(bridge, e, x.shape, 2) - _brownian_walk(bridge, s, x.shape, 2)
            return increment / jnp.sqrt(s - e) * ancestral_step(s, e)[1]

        moved, truth = (jax.jvp(walk, (first,), (jnp.ones_like(first),))[1] for walk in (walked, stepped))
    assert np.all(np.asarray(truth) != 0), truth
    assert_computes_the_oracle(np.asarray(moved), np.asarray(truth), "a walk's derivative in its first time",
                               roundings=64)


def test_a_brownian_paths_slope_is_the_derivative_a_descent_to_its_point_reads():
    """The slope a walk holds where it stands (`_path`) is the path's derivative a descent to that point
    reads (`_brownian_walk`, its clip to the bridge's interval differentiated as JAX differentiates it):
    inside the bridge, at its two ends, where the clip splits it in half, and past them, where the path holds
    its end's value (train 1534's F4: at the ends the whole slope, twice the descent's). Over [0.5, 4.5] two
    levels deep a cell is one wide, so each form is its cell's difference times an exact power of two."""
    from dew.sampling.solvers.brownian import _Brownian, _brownian_walk, _path

    bridge = _Brownian(jax.random.PRNGKey(3), jnp.float32(0.5), jnp.float32(4.5))
    for point in (0.5, 1.75, 4.5, 5.0):
        at = jnp.float32(point)
        (_,), (slope,) = _path(bridge, (at,), (1, 2), 2)
        _, descended = jax.jvp(lambda at: _brownian_walk(bridge, at, (1, 2), 2), (at,), (jnp.ones_like(at),))
        np.testing.assert_array_equal(np.asarray(slope), np.asarray(descended), err_msg=f"at {point}")


def test_a_brownian_walks_state_over_a_grid_of_one_point_draws_nothing():
    """A `DPMSolverSDE` walk over a grid of one point takes no step, so its state (`init`), a one-step image
    task's made as a program of its own, draws none of its bridge: no random bits in its program, where it
    drew the whole bridge's descent for a state its walk ignores (train 1534's F8)."""
    schedule = KarrasVENoiseScheduler(sigma_min=0.5, sigma_max=4.5, rho=1.0)
    process = Process(schedule, DirectPredictionTransform())
    x, times = jnp.zeros((1, 2), jnp.float32), jnp.asarray([0.7 * schedule.T], jnp.float32)
    made = jax.make_jaxpr(lambda key: DPMSolverSDE().init(x, times, process, key=key))(jax.random.key(0))
    # Every equation its program runs, its called programs' among them (`reference_error.equations`).
    drawn = [equation for equation in equations(made) if equation.primitive.name == "random_bits"]
    assert drawn == [], made


def test_a_brownian_walk_over_a_narrow_interval_draws_finite_samples():
    """A float32 `DPMSolverSDE` walk between sigmas of 2^-110 and 2^-109, its bridge 24 levels deep, draws
    finite samples: the path's slope where the walk stands is its finest cell's, of a Brownian difference's
    size over the cell's width, in range (round 2 of the review of train 1529's fix-forwards: the descent's
    own derivative, the position's tangent of 2^110 doubled at each level, passed float32's range, and its
    product with the walk's distance from where it stands, zero, read NaN)."""
    schedule = KarrasVENoiseScheduler(sigma_min=2.0 ** -110, sigma_max=2.0 ** -109, rho=1.0)
    process = Process(schedule, DirectPredictionTransform())
    times = jnp.asarray([0.7 * schedule.T, 0.4 * schedule.T], jnp.float32)
    walked = sample(process.denoiser(ZeroEndpoint(), {}, {}), jnp.zeros((1, 2), jnp.float32),
                    solver=DPMSolverSDE(seed=3), key=jax.random.key(0), times=times, final_denoise=False)
    assert np.all(np.isfinite(np.asarray(walked))), walked
