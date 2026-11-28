"""The guidance rules against their references: APG against Diffusers'
`AdaptiveProjectedGuidance` guider, autoguidance against NVlabs/edm2's
sampler, interval-limited CFG against Kynkaanniemi et al.'s own sampler
(`tools/guidance_reference.py`), and CFG++ against its paper's update."""

import functools
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffusion_support import apg_walked
from flax import linen as nn
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording
from tool_support import run_from

from dew.diffusion import (
    DirectPredictionTransform,
    EpsilonPredictionTransform,
    FlowMatchingScheduler,
    LinearNoiseScheduler,
    Process,
    expand,
)
from dew.sampling import (
    APG,
    CFG,
    DDIM,
    DEIS,
    Autoguidance,
    CFGPlusPlus,
    DPMSolverMultistep,
    DPMSolverSinglestep,
    Heun,
    sample,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "guidance"
APG_SEEDS = FIXTURES / "apg_seeds.npz"
WALK_SEEDS = FIXTURES / "walk_seeds.npz"


@functools.cache
def generator():
    """tools/guidance_reference.py, whose seeded draws the recorded sites' inputs are drawn again by,
    loaded as a script from its directory."""
    with run_from("guidance_reference", "tools") as module:
        return module


def recorded_site(site: str, inputs_of):
    """`site`'s draw, recorded reference and truth over its declared seeds (`indexed_recording`), its
    inputs drawn again from the generator's seeded torch draw (`inputs_of`)."""
    stored = recording(WALK_SEEDS)
    seeds = declared_seeds(WALK_SEEDS)[site]
    return (*indexed_recording(stored, site, seeds, inputs_of=inputs_of), seeds)


@pytest.mark.parametrize("name", ["plain", "projected", "momentum", "interval"])
def test_apg_walks_diffusers_adaptive_projected_guidance(name):
    """Momentum, the norm clip and the projection onto the conditional
    velocity, over a whole Euler walk, on par with Diffusers' guider over the
    recorded seeds (check 1); `plain` (eta 1, nothing clipped, no momentum)
    is classifier-free guidance. `interval` guides only the guider's steps
    [int(start N), int(stop N)) of ten, 2 through 6, which is
    `interval=(2/10, 6/10)`, the momentum resting on the steps either side.
    One initial state is a single rounding draw that a pointwise walk's
    spatial orders do not move (the projected case's ranged 1.47 to 1.80 over
    52 of them); over the seeds its ratio is 1.25."""
    stored = recording(APG_SEEDS)
    case = json.loads(str(stored["cases"]))[name]
    seeds = declared_seeds(APG_SEEDS)[name]
    draw, recorded, truth = indexed_recording(stored, name, seeds)
    walked = jax.jit(lambda x_T: {"walked": apg_walked(case, float(stored["label"]), x_T)})
    assert_as_exact(lambda index, inputs: walked(inputs["x_T"]), recorded, draw, f"APG {name}", seeds=seeds,
                    truth_fn=truth)


class RawPrediction(nn.Module):
    """Given predictions isolate the guidance from a model's rounding."""

    def __call__(self, x, time, *, prediction):
        return prediction


@pytest.mark.parametrize("name", ["ordinary", "large", "tiny", "different_scales"])
def test_apg_keeps_diffusers_projection_precision_on_raw_predictions(name):
    """Diffusers projects in float64 and rounds each component to fp32.
    Nearly parallel raw predictions expose the rounding of the orthogonal
    component without an Euler walk's conversion through a clean prediction:
    on par with Diffusers' guider over the recorded seeds (check 1)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())

    @jax.jit
    def projected(conditional, unconditional):
        denoise = process.denoiser(RawPrediction(), {}, {"prediction": conditional},
                                   {"prediction": unconditional})
        walk = APG(6.0, eta=0.0, norm_threshold=0.0).walk(denoise, 1)
        x = jnp.zeros_like(conditional)
        # At alpha=0 and sigma=1, DirectPredictionTransform returns the raw
        # prediction as x0, so the denoiser's conversion introduces no rounding.
        return walk.step(x, jnp.ones(x.shape[0]), 0, walk.init(x))[0][0]

    draw, recorded, truth, seeds = recorded_site(f"projection.{name}",
                                                 generator().projection_draw(name))
    def dew(index, inputs):
        return {"result": projected(inputs["conditional"], inputs["unconditional"])}

    assert_as_exact(dew, recorded, draw, f"APG projection {name}", seeds=seeds, truth_fn=truth)


@pytest.mark.parametrize("guidance, conditional, unconditional, guided, dtype", [
    (CFG(0.5), 40000.0, -40000.0, 0.0, jnp.float16),
    (CFG(0.0), 40000.0, -40000.0, -40000.0, jnp.float16),
    (CFG(0.0), 40000.0, 0.001, 0.001, jnp.float16),
    (APG(2.0), 1000.0, 0.0, 30.0, jnp.float16),
    (APG(2.0 ** 124), [0.0] * 4, [-2.0 ** 127] * 4, -2.0 ** 123, jnp.float32),
], ids=["cfg-half", "cfg-zero", "cfg-zero-apart", "apg-clipped", "apg-norm-past-float32"])
def test_finite_predictions_guide_finitely(guidance, conditional, unconditional, guided, dtype):
    """CFG and APG combine finite predictions whose guided result is finite without overflowing on the
    way, each eager operation rounding as it goes (ledger 3944, 3945): CFG's fp16 40000 and -40000,
    whose difference passes fp16's largest, guide to 0 at a scale of one half and to the unconditional
    exactly at zero, as a small unconditional beside a large conditional does; APG clips an fp16
    direction of 1000, whose square passes fp16's largest, to its threshold of 15, guiding 0 to 30 at a
    scale of 2, and four float32 coordinates of 2**127, whose norm passes float32's largest, to 7.5 each,
    guiding -2**127 to -2**123 at a scale of 2**124 (every step exact)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())

    def row(value):
        return jnp.asarray(value, dtype).reshape(1, -1)

    denoise = process.denoiser(RawPrediction(), {}, {"prediction": row(conditional)},
                               {"prediction": row(unconditional)})
    walk = guidance.walk(denoise, 1)
    x = jnp.zeros_like(row(conditional))
    # At alpha=0 and sigma=1 DirectPredictionTransform's clean prediction is the raw one.
    clean = np.asarray(walk.step(x, jnp.ones(1), 0, walk.init(x))[0][0])
    np.testing.assert_array_equal(clean, np.full(clean.shape, guided, clean.dtype))


APG_EDGES = {
    "a lane scaled below the least normal": ([2.0 ** 120, 0.0], [0.0, -2.0 ** -7], 2.0),
    "a parallel component at float32's largest": (
        [1.0, 0.5, 0.5, 0.5, 0.5],
        [-1.5 * 2.0 ** 104, *(-float(np.finfo(np.float32).max) + offset
                              for offset in (0.0, 2.0 ** 104, 2.0 ** 104, 2.0 ** 104))],
        0.5),
}
"""APG's projection at its range's edges: a direction `[2^120, 2^-7]`, whose row scaling puts its second
lane at 2^-128, below float32's least normal (row 9710), and one whose parallel component is float32's
largest, `M`, its orthogonal `1.5 2^104 - M` formed over the scaled row (an unscaled TwoSum's partial rounds
to -inf there, the review of 36155cc41)."""


def _apg_guided(conditional, unconditional, scale):
    """APG at eta 0 with no clipping guiding `conditional` against `unconditional` at `scale`, one step's
    clean prediction: a module's function over values alone, which a statement holds, so a GPU tier part's
    prepare compiles it (a closure over the guidance's process held an object no statement holds)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": conditional},
                               {"prediction": unconditional})
    walk = APG(scale, eta=0.0, norm_threshold=0.0).walk(denoise, 1)
    x = jnp.zeros_like(conditional)
    # At alpha=0 and sigma=1 DirectPredictionTransform's clean prediction is the raw one.
    return walk.step(x, jnp.ones(1), 0, walk.init(x))[0][0]


def apg_holds_its_projection_at_its_ranges_edges():
    """APG at eta 0 with no clipping over each of `APG_EDGES` (a conditional, an unconditional and a scale)
    guides as Diffusers' float64 projection of the float32 direction does, its orthogonal component rounded
    to float32 then scaled and added in float32, bit for bit, on every device: the lane of `2^-7` beside
    `2^120` `+2^-7`, where a CPU flushed its scaled 2^-128 and guided `-2^-7` and a GPU kept it (row 9710),
    and every lane of the second finite. Compiled as one program (`ahead_arm`), a GPU numerics cell too
    (tests/test_gpu_numerics.py), every edge's run before any is judged, so a GPU tier part's prepare,
    whose arms give zeros, prepares each (the first edge's judgment ended it, the second unprepared)."""
    from reference_error import ahead_arm

    edges = {name: (*(np.asarray([value], np.float32) for value in (conditional, unconditional)), scale)
             for name, (conditional, unconditional, scale) in APG_EDGES.items()}
    found = {name: np.asarray(ahead_arm(jax.jit(functools.partial(_apg_guided, scale=scale)),
                                        f"APG at {name}")(conditional, unconditional))
             for name, (conditional, unconditional, scale) in edges.items()}
    for name, (conditional, unconditional, scale) in edges.items():
        direction = (conditional - unconditional).astype(np.float64)
        along = conditional.astype(np.float64)
        orthogonal = (direction - (direction @ along.T) / (along @ along.T) * along).astype(np.float32)
        expected = unconditional + np.float32(scale) * orthogonal
        assert np.all(np.isfinite(expected)), name
        np.testing.assert_array_equal(found[name].view(np.uint32), expected.view(np.uint32), err_msg=name)


def test_apg_holds_its_projection_at_its_ranges_edges():
    """`apg_holds_its_projection_at_its_ranges_edges` on the CPU."""
    apg_holds_its_projection_at_its_ranges_edges()


def test_apg_momentum_carries_a_direction_past_half_precision():
    """APG's running average of the direction keeps a finite fp16 walk's direction of 80000, past fp16's
    largest, so the next step clips the averaged 120000 to the same 15 along it: both steps guide -40000 to
    fp16's nearest of -39970, where an fp16 average turned infinite and the next step NaN (ledger 3945)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": jnp.full((1, 1), 40000.0, jnp.float16)},
                               {"prediction": jnp.full((1, 1), -40000.0, jnp.float16)})
    walk = APG(2.0, momentum=0.5).walk(denoise, 2)
    x = jnp.zeros((1, 1), jnp.float16)
    state = walk.init(x)
    for index in range(2):
        (clean, _), state = walk.step(x, jnp.ones(1), index, state)
        np.testing.assert_array_equal(np.asarray(clean), np.full((1, 1), -39970.0, np.float16))


class Strength(nn.Module):
    """EDM's closed-form D(x; sigma) at a strength, as the reference's main
    network and its weaker guide."""

    strength: float

    @nn.compact
    def __call__(self, x, sigma):
        sigma = expand(sigma, x)
        return jnp.tanh(x / jnp.sqrt(1 + sigma ** 2)) * self.strength + 0.1 * jnp.sin(sigma)


def test_autoguidance_walks_edm2s_guided_sampler():
    """Autoguidance's Heun walk on par with NVlabs/edm2's guided sampler over the recorded seeds
    (check 1)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    settings = json.loads(str(recording(WALK_SEEDS)["settings"]))
    steps = settings["num_steps"]
    ramp = np.arange(steps, dtype=np.float64) / (steps - 1)
    sigmas = np.append((80.0 ** (1 / 7) + ramp * (0.002 ** (1 / 7) - 80.0 ** (1 / 7))) ** 7, 0.0)
    process = Process(SigmaGrid(sigmas, sigmas, 80.0), DirectPredictionTransform())
    denoise = process.denoiser(Strength(settings["strength"]), {"guide": {}}, {})
    guidance = Autoguidance(settings["guidance"], Strength(settings["guide_strength"]))
    @jax.jit
    def walked(noise):
        return {"walked": sample(denoise, noise * np.float32(80.0), solver=Heun(), guidance=guidance,
                                 key=jax.random.PRNGKey(0), times=np.arange(steps, -1, -1, dtype=np.float32),
                                 final_denoise=False)}

    draw, recorded, truth, seeds = recorded_site("autoguidance", generator().noise_draw)
    assert_as_exact(lambda index, inputs: walked(inputs["noise"]), recorded, draw, "autoguidance",
                    seeds=seeds, truth_fn=truth)


class Labelled(nn.Module):
    """EDM's closed-form D(x; sigma) at the condition's strength, the
    conditional and unconditional networks of the paper's guided walk."""

    @nn.compact
    def __call__(self, x, sigma, label):
        sigma = expand(sigma, x)
        return jnp.tanh(x / jnp.sqrt(1 + sigma ** 2)) * expand(label, x) + 0.1 * jnp.sin(sigma)


@pytest.mark.parametrize("name", ["middle", "tail"])
def test_interval_cfg_walks_the_papers_sampler(name):
    """Kynkaanniemi et al.'s `edm_sampler` guides the steps whose index lies
    in `guidance_interval`, closed at both ends, and both evaluations of a
    guided step, Heun's corrector included, take the guided prediction. Its
    [3, 6] and [7, 9] of ten steps are `interval=(0.3, 0.6)` and
    `(0.7, 0.9)`: step 6's corrector is guided and step 2's is not, and the
    last step, which has no corrector, is guided in `tail`. On par with the
    paper's sampler over the recorded seeds (check 1)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    arrays = recording(WALK_SEEDS)
    case = json.loads(str(arrays["cases"]))[name]
    steps, (first, last) = case["num_steps"], case["guidance_interval"]
    ramp = np.arange(steps, dtype=np.float64) / (steps - 1)
    sigmas = np.append((80.0 ** (1 / 7) + ramp * (0.002 ** (1 / 7) - 80.0 ** (1 / 7))) ** 7, 0.0)
    process = Process(SigmaGrid(sigmas, sigmas, 80.0), DirectPredictionTransform())
    rows = generator().SHAPE[0]
    conditional, unconditional = (float(strength) for strength in arrays["strengths"])
    denoise = process.denoiser(Labelled(), {}, {"label": jnp.full((rows,), conditional)},
                               {"label": jnp.full((rows,), unconditional)})

    @jax.jit
    def walked(noise):
        return {"walked": sample(denoise, noise * np.float32(80.0), solver=Heun(),
                                 guidance=CFG(case["G"], interval=(first / steps, last / steps)),
                                 key=jax.random.PRNGKey(0), times=np.arange(steps, -1, -1, dtype=np.float32),
                                 final_denoise=False)}

    draw, recorded, truth, seeds = recorded_site(f"interval.{name}", generator().noise_draw)
    assert_as_exact(lambda index, inputs: walked(inputs["noise"]), recorded, draw, name, seeds=seeds,
                    truth_fn=truth)


class Epsilon(nn.Module):
    @nn.compact
    def __call__(self, x, time, label):
        return jnp.tanh(x) * 0.3 + expand(label, x) * jnp.cos(expand(time, x) / 300)


CFG_PLUS_PLUS_SEEDS = 16
"""Check 1's declared seeds for the CFG++ walk, sized by `seeds_for` (2026-10-21, on armada)."""


@pytest.mark.parametrize("interval", [(0.0, 1.0), (0.0, 0.5)])
def test_cfg_plus_plus_takes_the_papers_ddim_update(interval):
    """Algorithm 1 of Chung et al.: x_{t-1} = sqrt(abar_{t-1}) x0(eps_lambda)
    + sqrt(1 - abar_{t-1}) eps_uncond, eps_lambda = eps_u + lambda (eps_c -
    eps_u), written out step by step over the DDIM grid, Dew's walk on par
    with it over drawn starting noise (check 1); a step outside the guidance
    interval takes the conditional denoiser's pair, x0(eps_c) and eps_c."""
    process = Process(LinearNoiseScheduler(1000), EpsilonPredictionTransform())
    rows, scale = 2, 0.6
    conditioned, blank = {"label": jnp.full((rows,), 0.8)}, {"label": jnp.zeros((rows,))}
    denoise = process.denoiser(Epsilon(), {}, conditioned, blank)

    def walked(x_T):
        return sample(denoise, jnp.asarray(x_T), 12, solver=DDIM(),
                      guidance=CFGPlusPlus(scale, interval=interval), key=jax.random.PRNGKey(0),
                      final_denoise=False)

    schedule = process.schedule

    @as_given
    def walk(x_T):
        dtype = x_T.dtype.type
        x = x_T
        times = np.asarray(process.times(12))
        for index, (t, following) in enumerate(itertools.pairwise(times)):
            t_row = jnp.full((rows,), t)
            abar = dtype(schedule.rates(t_row)[0][0]) ** 2
            abar_next = dtype(schedule.rates(jnp.full((rows,), following))[0][0]) ** 2
            time = np.asarray(schedule.model_time(t_row), dtype).reshape(rows, 1, 1, 1)
            eps_c = np.tanh(x) * dtype(0.3) + dtype(0.8) * np.cos(time / dtype(300))
            eps_u = np.tanh(x) * dtype(0.3)
            if interval[0] <= index / (len(times) - 1) <= interval[1]:
                eps, noise = eps_u + dtype(scale) * (eps_c - eps_u), eps_u
            else:
                eps, noise = eps_c, eps_c
            clean = (x - np.sqrt(1 - abar) * eps) / np.sqrt(abar)
            x = np.sqrt(abar_next) * clean + np.sqrt(1 - abar_next) * noise
        return x

    def noise(seed):
        return (np.asarray(jax.random.normal(jax.random.PRNGKey(seed), (rows, 4, 4, 3))),)

    assert_as_exact(walked, walk, noise, f"cfg++ {interval}", seeds=CFG_PLUS_PLUS_SEEDS)


def test_a_unit_scale_guides_to_the_conditional_prediction_exactly():
    """At a unit scale, a step outside its guidance interval, `guide` returns the conditional prediction
    as the sources return it unguided, where the affine form would round it through the difference: a
    conditional 1 beside an unconditional 2**30 gives 1, not 0 (ledger 1874). A row guided at another
    scale keeps the affine form."""
    from dew.sampling.guidance import guide

    conditional = jnp.asarray([[1.0], [1.0]], jnp.float32)
    unconditional = jnp.asarray([[2.0 ** 30], [3.0]], jnp.float32)
    guided = np.asarray(guide(conditional, unconditional, jnp.asarray([1.0, 2.0], jnp.float32)))
    np.testing.assert_array_equal(guided, [[1.0], [3.0 + 2.0 * (1.0 - 3.0)]])
    # Its derivatives are the affine combination's at every scale, a unit one's included.
    gradients = jax.grad(lambda c, u, s: guide(c, u, s).sum(), argnums=(0, 1, 2))(
        jnp.asarray([[2.0], [2.0]]), jnp.asarray([[1.0], [1.0]]), jnp.asarray([1.0, 3.0]))
    np.testing.assert_array_equal(np.asarray(gradients[0]), [[1.0], [3.0]])
    np.testing.assert_array_equal(np.asarray(gradients[1]), [[0.0], [-2.0]])
    np.testing.assert_array_equal(np.asarray(gradients[2]), [1.0, 1.0])
    # Opposite finite predictions whose difference passes float32's largest: moving the conditional
    # alone at a unit scale moves the guided prediction by as much, finitely.
    largest = jnp.asarray([[2.0 ** 127]], jnp.float32)
    still = (jnp.ones((1, 1), jnp.float32), jnp.zeros((1, 1), jnp.float32), jnp.zeros((1,), jnp.float32))
    _, moved = jax.jvp(guide, (largest, -largest, jnp.ones((1,), jnp.float32)), still)
    np.testing.assert_array_equal(np.asarray(moved), [[1.0]])
    # Both predictions moved alike by float32's largest power of two keep the guided one moving by it.
    alike = (largest, largest, jnp.zeros((1,), jnp.float32))
    _, moved = jax.jvp(guide, (jnp.ones((1, 1)), jnp.ones((1, 1)), jnp.full((1,), 2.0)), alike)
    np.testing.assert_array_equal(np.asarray(moved), [[2.0 ** 127]])
    # The least normal predictions of opposite sign keep the scale's derivative, their normal difference.
    least = jnp.asarray([[2.0 ** -126]], jnp.float32)
    scaled = (jnp.zeros((1, 1)), jnp.zeros((1, 1)), jnp.ones((1,)))
    _, moved = jax.jvp(guide, (least, -least, jnp.ones((1,), jnp.float32)), scaled)
    np.testing.assert_array_equal(np.asarray(moved), [[2.0 ** -125]])


def _guided_step(guidance, conditional, index: int = 0, steps: int = 1):
    """`guidance`'s prediction at step `index` of a walk of `steps` steps over a rectified flow whose model
    returns `conditional` and, unconditioned, zeros, from x 0 at time 1."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": conditional},
                               {"prediction": jnp.zeros_like(conditional)})
    walk = guidance.walk(denoise, steps)
    x = jnp.zeros_like(conditional)
    return walk.step(x, jnp.ones(1), index, walk.init(x))[0][0]


def test_a_rescaled_cfg_step_outside_its_interval_is_the_conditional_prediction():
    """A rescaled CFG's step outside its guidance interval predicts the conditional output as it is, a
    constant [1, 1] finite and its pullback the identity's, where rescaling it divided its zero deviations,
    0 / 0 (row 14128); a step inside rescales at any scale, its derivative in a unit scale the blend's,
    rescale times the conditional output: [0, 0.5, 1] of [0, 1, 2], whose deviation, 1, rounds nothing
    (review)."""
    outside = CFG(3.0, interval=(0.5, 1.0), rescale=0.7)
    constant = jnp.ones((1, 2))
    np.testing.assert_array_equal(np.asarray(_guided_step(outside, constant, 0, 2)), np.ones((1, 2)))
    pulled = jax.grad(lambda held: jnp.sum(_guided_step(outside, held, 0, 2)))(constant)
    np.testing.assert_array_equal(np.asarray(pulled), np.ones((1, 2)))
    varying = jnp.asarray([[0.0, 1.0, 2.0]])
    _, moved = jax.jvp(lambda scale: _guided_step(CFG(scale, rescale=0.5), varying), (jnp.asarray(1.0),),
                       (jnp.asarray(1.0),))
    np.testing.assert_array_equal(np.asarray(moved), np.asarray([[0.0, 0.5, 1.0]], np.float32))


def test_a_heun_step_of_no_length_under_apg_momentum_differentiates_as_both_its_slopes():
    """A Heun walk of a rectified flow from time 0.5 to itself at x 1, under APG at scale 2 with momentum
    1/2 (its conditional output 1, its unconditional 0), predicts 2 at its source and 3 at its corrector,
    its momentum moved between them: its derivative in its target time is the mean of the two slopes,
    (-2 - 4) / 2 = -3, where the source's alone is -2 (review of train 1474's P0)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    conditional = jnp.ones((1, 2))
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": conditional},
                               {"prediction": jnp.zeros_like(conditional)})

    x = jnp.ones((1, 2))
    # A traced grid walks from the state its concrete grid builds.
    initial = Heun().init(x, np.asarray([0.5, 0.5], np.float32), process, key=jax.random.key(0))

    def walked(target):
        return sample(denoise, x, solver=Heun(), guidance=APG(2.0, momentum=0.5), key=jax.random.key(0),
                      times=jnp.stack([jnp.asarray(0.5), target]), initial=initial, final_denoise=False)

    _, moved = jax.jvp(walked, (jnp.asarray(0.5),), (jnp.asarray(1.0),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((1, 2), -3.0, np.float32))


TABLED = {"dpmsolver++": (DPMSolverMultistep(), 0.0, 4 / 3),
          "singlestep": (DPMSolverSinglestep(), 0.0, 4 / 3),
          "dpmsolver": (DPMSolverMultistep(algorithm="dpmsolver"), 4.0, -4.0),
          "deis": (DEIS(), 4.0, -4.0)}
"""The solvers whose weights a walk solves before it (`dew.sampling.solvers.common._tabled`), each with the
clean prediction under which its first-order step moves with its target time by its sample's weight alone:
none, for the clean forms, x sigma_t / sigma_s; the one that reads the noise as none, for the noise forms,
x alpha_t / alpha_s."""


@pytest.mark.parametrize("name", sorted(TABLED))
def test_a_tabled_walk_differentiates_in_its_target_time_as_its_step_does(name):
    """A walk whose weights are solved before it over a traced grid, a rectified flow from time 3/4 to 1/2
    at x 1, differentiates in its target time as its step does: a clean form's, its clean prediction 0, as x
    sigma_t / sigma_s, 4/3; a noise form's, its clean prediction 4 (its noise read 0), as x alpha_t /
    alpha_s, -4; where the table it walks by read no time, its derivative zero (train 1505's F1)."""
    solver, clean, expected = TABLED[name]
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.ones((1, 2))
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": jnp.full_like(x, clean)})
    # A traced grid walks from the state its concrete grid builds.
    initial = solver.init(x, np.asarray([0.75, 0.5], np.float32), process, key=jax.random.key(0))

    def walked(target):
        return sample(denoise, x, solver=solver, key=jax.random.key(0),
                      times=jnp.stack([jnp.asarray(0.75), target]), initial=initial, final_denoise=False)

    _, moved = jax.jvp(walked, (jnp.asarray(0.5),), (jnp.asarray(1.0),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((1, 2), expected, np.float32))


def test_a_tabled_step_of_no_length_moves_with_its_target_time_by_the_weight_it_starts_at_zero():
    """A DPM-Solver++ step from 1/2 to 1/2 on a rectified flow, x 0 and its clean prediction 1, weighs the
    prediction by alpha_t (1 - e^-h), zero there, which its target time moves: its walk's derivative in the
    target is alpha_t dh/dt, -2 (its review's F1: a weight the table holds at zero read no term, so no
    derivative)."""
    solver = DPMSolverMultistep(order=1)
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.zeros((1, 2))
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": jnp.ones_like(x)})
    initial = solver.init(x, np.asarray([0.5, 0.5], np.float32), process, key=jax.random.key(0))
    _, moved = jax.jvp(lambda target: sample(denoise, x, solver=solver, key=jax.random.key(0),
                                             times=jnp.stack([jnp.asarray(0.5), target]), initial=initial,
                                             final_denoise=False),
                       (jnp.asarray(0.5),), (jnp.asarray(1.0),))
    # Exact in binary: alpha_t 1/2 times dlambda/dt, -1/alpha - 1/sigma, -4.
    np.testing.assert_array_equal(np.asarray(moved), np.full((1, 2), -2.0, np.float32))


@pytest.mark.parametrize(("solver", "grid"), [
    (DPMSolverMultistep(order=3, lower_order_final=False), [1.0, 0.75, 0.5, 0.25]),
    (DPMSolverSinglestep(order=3, solver_type="heun"), [1.0, 0.5, 0.25, 0.0]),
], ids=["multistep", "singlestep"])
def test_a_third_order_walk_from_pure_noise_stays_finite_as_its_times_move(solver, grid):
    """A third-order walk over a rectified flow from pure noise, x 1 and its clean prediction 1 (the sample
    its flow holds still): the multistep's third step's oldest point pure noise, an infinite gap, the
    singlestep's third anchored there and reaching a clean target, each a limit the step takes. Its walk
    differentiates in every time finitely, forward and back (its review: the regular form's infinite
    tangent times its reciprocal's zero, and a discarded quotient's zero cotangent times its infinite
    numerator, read NaN)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.ones((1, 2))
    denoise = process.denoiser(RawPrediction(), {}, {"prediction": jnp.ones_like(x)})
    times = np.asarray(grid, np.float32)
    initial = solver.init(x, times, process, key=jax.random.key(0))

    def walked(moving):
        return sample(denoise, x, solver=solver, key=jax.random.key(0), times=moving, initial=initial,
                      final_denoise=False)

    _, moved = jax.jvp(walked, (jnp.asarray(times),), (jnp.ones_like(jnp.asarray(times)),))
    pulled = jax.grad(lambda moving: jnp.sum(walked(moving)))(jnp.asarray(times))
    assert np.isfinite(np.asarray(moved)).all() and np.isfinite(np.asarray(pulled)).all(), (moved, pulled)


class TimePrediction(nn.Module):
    """A clean prediction of the time it is read at, a flow's model reading it on its clock of 1000 steps."""

    def __call__(self, x, time):
        read = jnp.reshape(time / 1000, (-1,) + (1,) * (x.ndim - 1))
        return jnp.broadcast_to(read, x.shape).astype(x.dtype)


def test_a_singlestep_walk_from_pure_noise_pulls_back_its_middle_time_through_its_anchors_limit():
    """DPM-Solver's singlestep second order on a rectified flow over times 1, 1/2 and 1/4, x 1 and its clean
    prediction the time it is read at: its group anchored at pure noise takes the anchor's limit, x_T sigma_t
    plus alpha_t (D(1) + (D(t_m) - D(1)) / 2), whose gradient in the middle time is alpha_t / 2, 3/8,
    finite (its review's F2: the step's regular form, not taken there, divided by a gap of none and pulled
    NaN back)."""
    solver = DPMSolverSinglestep(order=2)
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.ones((1, 2))
    denoise = process.denoiser(TimePrediction(), {}, {})
    initial = solver.init(x, np.asarray([1.0, 0.5, 0.25], np.float32), process, key=jax.random.key(0))

    def walked(middle):
        return jnp.sum(sample(denoise, x, solver=solver, key=jax.random.key(0),
                              times=jnp.stack([jnp.asarray(1.0), middle, jnp.asarray(0.25)]),
                              initial=initial, final_denoise=False)[:, 0])

    # Exact in binary: the history difference's weight alpha_t / 2 times D's derivative in its time, one.
    assert float(jax.grad(walked)(jnp.asarray(0.5))) == 3 / 8


def test_an_integer_scale_guides_and_differentiates():
    """An integer scale, CFG++'s 1 among them, guides as its float does and carries a tangent: the
    gradient through it in the predictions is finite (ledger 1917)."""
    from dew.sampling.guidance import guide

    conditional, unconditional = jnp.asarray([[2.0]]), jnp.asarray([[1.0]])
    for scale in (1, 3):
        np.testing.assert_array_equal(np.asarray(guide(conditional, unconditional, scale)),
                                      np.asarray(guide(conditional, unconditional, float(scale))))
        gradient = jax.grad(lambda c, scale=scale: guide(c, unconditional, scale).sum())(conditional)
        np.testing.assert_array_equal(np.asarray(gradient), [[float(scale)]])
