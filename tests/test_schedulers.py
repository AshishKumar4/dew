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
import numpy as np
import pytest
from reference_error import as_given, assert_as_exact
from scipy import stats

from dew.diffusion.schedules import (
    CosineGeneralNoiseScheduler,
    KarrasVENoiseScheduler,
    SqrtContinuousNoiseScheduler,
)

# Timesteps ascending from low to high noise, in each schedule's own domain:
# an index into the beta table for the discrete schedules, [0, 1] for the
# continuous ones.

# (class, factory, probe steps, family); family picks the extra rate
# identity: 'vp' is variance preserving, 've' keeps alpha=1 and scales the
# input, 'flow' is the rectified-flow linear path.


def drawn(seed: int, site: int):
    """A seed's generator for the site numbered `site`, the same on every run."""
    return np.random.default_rng([0x5C, site, seed])


@pytest.mark.parametrize("make", [SqrtContinuousNoiseScheduler,
                                  partial(KarrasVENoiseScheduler, sigma_max=80, rho=7, sigma_data=0.5)],
                         ids=["continuous", "generalized"])
def test_uniform_training_times_follow_the_uniform_law(make):
    """A continuous schedule (`ContinuousNoiseScheduler`) and a generalized
    one (`GeneralizedNoiseScheduler`) train on times drawn uniformly over
    [0, T). Over 2^16 draws, scipy's one-sample Kolmogorov-Smirnov test
    against U(0, T) must not reject at one in a billion, which fails any law
    whose CDF strays from the uniform's by more than 0.013 anywhere; every
    draw lies in [0, T)."""

    schedule = make()
    t = np.asarray(schedule.sample_t(jax.random.key(17), 1 << 16), np.float64)
    assert t.min() >= 0 and t.max() < schedule.T
    assert stats.kstest(t, stats.uniform(0, schedule.T).cdf).pvalue > 1e-9


############################################################################################################
# min-SNR-gamma loss weighting (Hang et al. 2023), through Process
############################################################################################################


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
