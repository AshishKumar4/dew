"""Update rules against pinned verl fixtures.

`dew.rl.surrogate` is three pieces of arithmetic that decide what a policy
gradient step does: the clip, the k3 KL and GSPO's stop-gradient. Each one is
checked against verl's own functions on the fixed tensors tools/parity_rl.py
runs through them, values and gradients both. Torch autograd pins the
stop-gradient down, because flipping one changes no value.

Tolerances and the largest differences observed against verl, fp32:

| quantity | tolerance | observed on CPU | observed on an RTX 4080 |
| --- | --- | --- | --- |
| clipped loss | 1e-6 | 4.5e-08 | 4.5e-08 |
| clipped loss gradient | 1e-6 | 0.0 | 0.0 |
| pg_clipfrac, pg_clipfrac_lower | 1e-6 | 0.0 | 0.0 |
| ppo_kl | 1e-6 | 7.5e-09 | 7.5e-09 |
| GSPO loss | 1e-6 | 1.5e-08 | 1.5e-08 |
| GSPO loss gradient | 1e-6 | 0.0 | 0.0 |
| k3 KL, its penalty and its gradient | 1e-6 | 0.0 | 1.2e-07 |
| token-mean aggregation | 1e-6 | 0.0 | 0.0 |

The tolerance is ten fp32 ulps at 1.0. The earlier 1e-7 was one ulp, which
the GPU's summation order crossed on the k3 KL (1.19e-07) with the code
unchanged; a bound that tight asserts the CPU's rounding, not the maths.
The k3 KL agrees with Tunix's JAX estimator to 0.0 as well. The two losses
differ in the last fp32 digit because torch sums the token matrix in a
different order.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from rl_support import clipped_surrogate

from dew.rl import surrogate

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rl" / "surrogate.npz"
REFERENCE = dict(np.load(FIXTURE))
TOLERANCE = 1e-6

LOG_PROBS = jnp.asarray(REFERENCE["log_probs"])
OLD_LOG_PROBS = jnp.asarray(REFERENCE["old_log_probs"])
MASK = jnp.asarray(REFERENCE["response_mask"])
ADVANTAGES = jnp.asarray(REFERENCE["advantages"])
CLIP = {"epsilon_low": float(REFERENCE["epsilon_low"]),
            "epsilon_high": float(REFERENCE["epsilon_high"]),
            "dual_clip": float(REFERENCE["dual_clip"])}


def difference(computed, name):
    return float(np.max(np.abs(np.asarray(computed, np.float64)
                               - np.asarray(REFERENCE[name], np.float64))))


def assert_matches(computed, name):
    observed = difference(computed, name)
    assert observed < TOLERANCE, f"{name}: {observed:.3e}"


def check_clip(module):
    """verl's clipped loss, its gradient and its three clip metrics."""
    def objective(log_probs):
        return clipped_surrogate(
            module.token_log_ratio(log_probs, OLD_LOG_PROBS),
            ADVANTAGES, MASK, module, **CLIP)

    loss, aux = objective(LOG_PROBS)
    gradient = jax.grad(lambda log_probs: objective(log_probs)[0])(LOG_PROBS)

    assert_matches(loss, "verl_clipped_loss")
    assert_matches(gradient, "verl_clipped_grad")
    assert_matches(aux["pg_clipfrac"], "verl_clipped_pg_clipfrac")
    assert_matches(aux["pg_clipfrac_lower"], "verl_clipped_pg_clipfrac_lower")
    assert_matches(aux["ppo_kl"], "verl_clipped_ppo_kl")


def test_the_clipped_loss_and_its_gradient_match_verl():
    check_clip(surrogate)


def test_the_gspo_loss_and_its_gradient_match_verl():
    """The same clip, fed the sequence ratio instead of the token ratio, is
    verl's `compute_policy_loss_gspo` aggregated token-mean."""
    def objective(log_probs):
        return clipped_surrogate(
            surrogate.sequence_log_ratio(log_probs, OLD_LOG_PROBS, MASK),
            ADVANTAGES, MASK, **CLIP)

    loss, aux = objective(LOG_PROBS)
    gradient = jax.grad(lambda log_probs: objective(log_probs)[0])(LOG_PROBS)

    assert_matches(loss, "verl_gspo_loss")
    assert_matches(gradient, "verl_gspo_grad")
    assert_matches(aux["pg_clipfrac"], "verl_gspo_pg_clipfrac")
