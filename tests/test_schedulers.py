"""Invariant tests for the noise schedulers.

These encode the properties the rest of the library relies on:
variance preservation for VP schedules, alpha=1 for the generalized (VE)
schedules, monotone SNR along the trajectory, rates that broadcast against
image and video batches, and invertibility of the forward diffusion. Each
rate, weight and round trip is on par with its closed form, or its authors'
code, from the float64 evaluation over drawn inputs (check 1,
tests/reference_error.py); a training draw's law is held by a
Kolmogorov-Smirnov test; what is exact is held exactly.
"""

import math
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording

from dew.diffusion import (
    DirectPredictionTransform,
    EpsilonPredictionTransform,
    MinSNR,
    Process,
    VPredictionTransform,
)
from dew.diffusion.schedules import CosineGeneralNoiseScheduler, DiscreteNoiseScheduler
from dew.nn.kernels.options import owned_program
from tools.weighting_reference import RECORDED, closed_form, label_of, table_inputs

# Timesteps ascending from low to high noise, in each schedule's own domain:
# an index into the beta table for the discrete schedules, [0, 1] for the
# continuous ones.

# (class, factory, probe steps, family); family picks the extra rate
# identity: 'vp' is variance preserving, 've' keeps alpha=1 and scales the
# input, 'flow' is the rectified-flow linear path.


def drawn(seed: int, site: int):
    """A seed's generator for the site numbered `site`, the same on every run."""
    return np.random.default_rng([0x5C, site, seed])


############################################################################################################
# min-SNR-gamma loss weighting (Hang et al. 2023), through Process
############################################################################################################


MIN_SNR_CASES = {"epsilon": (EpsilonPredictionTransform(), "EPSILON", "min_snr_5"),
                 "v": (VPredictionTransform(), "VELOCITY", "vmin_snr_5"),
                 "x0": (DirectPredictionTransform(), "START_X", "min_snr_5")}
"""min-SNR-5 per parameterization as TiankaiHang/Min-SNR-Diffusion-Training@5189997 names it
(`mse_loss_weight_type`: `min_snr_5` on epsilon and x_0, `vmin_snr_5` on v) and the transform Dew trains
it with."""


def min_snr_weights_are_the_authors(case: str, table: str):
    """min-SNR-5 on `case`'s parameterization at every step of drawn beta tables of `table`'s family
    (tools/weighting_reference.py): Dew's weight (`MinSNR` through `Process`) on par with the authors' own
    `training_losses` in fp32 from their float64 run (check 1, over the seeds the recording declares). On
    a zero-terminal table the last step has zero SNR, which the authors weight as one. A GPU numerics cell
    (tests/test_gpu_numerics.py): its SNR and weight are divisions the program asks the GPU to round to
    nearest (`divided_exactly`), the witness of row 15448's process flag's removal, where with the GPU's
    own fp32 division the weights stood several times the authors' distance from float64. The weight is
    Dew's own program over the steps as a runtime operand, so its divisions run on the device, compiled
    as a training step's are."""
    transform, mean, weighting = MIN_SNR_CASES[case]
    options = {"mse_loss_weight_type": weighting}
    label = label_of("min_snr", mean, options, table)
    seeds = declared_seeds(RECORDED)[label]
    draw, recorded, truth = indexed_recording(
        recording(RECORDED), label, seeds, inputs_of=partial(table_inputs, table),
        truth_fn=jax.jit(partial(closed_form, "min_snr", mean, options, dtype=jnp.float64)))

    @as_given
    def weighted(index, inputs):
        process = Process(DiscreteNoiseScheduler(np.asarray(inputs["betas"])), transform,
                          weighting=MinSNR(5.0))
        return {"weight": owned_program(process.weight)(jnp.arange(process.schedule.T))}

    assert_as_exact(weighted, recorded, draw, label, seeds=seeds, truth_fn=truth)


############################################################################################################
# Presets
############################################################################################################


# --------------------------------------------------------------- FlaxDiff's schedules


FLAXDIFF = dict(np.load(Path(__file__).parent / "fixtures" / "flaxdiff_schedules.npz"))
"""FlaxDiff's own tables, rates, sigmas and weights, in float32 (tools/flaxdiff_schedules_reference.py)."""


def flaxdiff_case(case: str) -> dict:
    """A case of the FlaxDiff fixture, its arguments as the tool built it."""
    import json

    meta = json.loads(bytes(FLAXDIFF["meta"]))
    return {**meta["exp"], **meta["general"]}[case]


FLAXDIFF_GRIDS = ["cosine_general/default", "cosine_general/bounded", "cosine_general/steep"]


TANGENT_INVERSE_SEEDS = {"cosine_general/default": 8, "cosine_general/bounded": 8, "cosine_general/steep": 8}
"""Check 1's declared seeds for each tangent grid's time of a sigma, sized by `seeds_for`."""


@pytest.mark.parametrize("case", FLAXDIFF_GRIDS)
def test_the_tangent_grids_time_of_a_sigma_is_on_par_with_its_formula_rounded_in_float32(case):
    """The tangent grid's inverse, (atan(kappa sigma) - theta_min) / (theta_max - theta_min), which
    FlaxDiff leaves unwritten, on par with the same formula with each operation correctly rounded to
    float32 at sigmas drawn log-uniform over the grid (check 1, float64 the truth): each operation in
    float64, then rounded, so the reference is every host's, where NumPy's float32 arctangent is the
    host's SIMD library's (row 2301)."""
    schedule = CosineGeneralNoiseScheduler(**flaxdiff_case(case))
    t_of_sigma = jax.jit(schedule.t_of_sigma)
    low, high = (math.log(bound) for bound in schedule.sigma_range)

    def draw(seed):
        return (np.exp(np.random.default_rng(seed).uniform(low, high, 4096)).astype(np.float32),)

    @as_given
    def reference(sigma):
        kind = sigma.dtype.type

        def rounded(value):
            """`value`, computed in float64, rounded to the arm's precision and held in float64."""
            return np.asarray(value, np.float64).astype(kind).astype(np.float64)

        angle = rounded(np.arctan(rounded(sigma.astype(np.float64) * rounded(schedule.kappa))))
        above = rounded(angle - rounded(schedule.theta_min))
        return (above / rounded(schedule.theta_max - schedule.theta_min)).astype(kind)

    assert_as_exact(t_of_sigma, reference, draw, f"FlaxDiff {case} t_of_sigma",
                    seeds=TANGENT_INVERSE_SEEDS[case])
