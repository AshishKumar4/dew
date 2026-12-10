"""The guidance rules against their references: APG against Diffusers'
`AdaptiveProjectedGuidance` guider, autoguidance against NVlabs/edm2's
sampler, interval-limited CFG against Kynkaanniemi et al.'s own sampler
(`tools/guidance_reference.py`), and CFG++ against its paper's update."""

import functools

import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
from dew.sampling import APG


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


APG_CASES = {"ordinary predictions": ([1.0, 0.5, -0.25, 2.0, 0.75], [0.5, 1.0, 0.75, -1.0, 0.125], 2.0)}
"""APG's projection over predictions a model makes: its direction's orthogonal component small beside its
parallel one, which the two-float products and corrected quotient keep through the cancellation."""


def apg_holds_its_projection():
    """APG at eta 0 with no clipping over each of `APG_CASES` (a conditional, an unconditional and a scale)
    guides as Diffusers' float64 projection of the float32 direction does, its orthogonal component rounded
    to float32 then scaled and added in float32, bit for bit, on every device. Compiled as one program
    (`ahead_arm`), a GPU numerics cell too (tests/test_gpu_numerics.py), every case's run before any is
    judged, so a GPU tier part's prepare, whose arms give zeros, prepares each."""
    from reference_error import ahead_arm

    from dew.nn.kernels.options import owned_program

    edges = {name: (*(np.asarray([value], np.float32) for value in (conditional, unconditional)), scale)
             for name, (conditional, unconditional, scale) in APG_CASES.items()}
    # Dew's own program, whose compile takes the divisions it asks to round to nearest
    # (`divided_exactly`), as a guided walk's does.
    found = {name: np.asarray(ahead_arm(owned_program(functools.partial(_apg_guided, scale=scale)),
                                        f"APG at {name}")(conditional, unconditional))
             for name, (conditional, unconditional, scale) in edges.items()}
    for name, (conditional, unconditional, scale) in edges.items():
        direction = (conditional - unconditional).astype(np.float64)
        along = conditional.astype(np.float64)
        orthogonal = (direction - (direction @ along.T) / (along @ along.T) * along).astype(np.float32)
        expected = unconditional + np.float32(scale) * orthogonal
        assert np.all(np.isfinite(expected)), name
        np.testing.assert_array_equal(found[name].view(np.uint32), expected.view(np.uint32), err_msg=name)
