"""The guidance rules against their references: APG against Diffusers'
`AdaptiveProjectedGuidance` guider, autoguidance against NVlabs/edm2's
sampler, interval-limited CFG against Kynkaanniemi et al.'s own sampler
(`tools/guidance_reference.py`), and CFG++ against its paper's update."""

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import assert_as_exact, declared_seeds, indexed_recording, recording
from tool_support import run_from

from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process, expand
from dew.sampling import APG, CFG, Heun, sample


class RawPrediction(nn.Module):
    """Given predictions isolate the guidance from a model's rounding."""

    def __call__(self, x, time, *, prediction):
        return prediction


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


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "guidance"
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
