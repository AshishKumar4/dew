"""The exponential beta table of FlaxDiff."""

import numpy as np

from .discrete import BetaTable


def exp_betas(times: np.ndarray, cap: float) -> np.ndarray:
    """The betas of the cumulative alpha exp(-12 t) over the float64 grid `times`, from 0: beta_i = 1 -
    alpha_bar(t_{i+1}) / alpha_bar(t_i), capped at `cap`, in float64. FlaxDiff's table over its linspace and
    its `beta_end` (`exp_beta_schedule`), and Diffusers' over its divided steps and 0.999
    (`source_grids.published_betas`), each grid's own rounding kept."""
    bars = np.exp(times * -12.0)
    return np.minimum(1 - bars[1:] / bars[:-1], cap)


def exp_beta_schedule(timesteps, beta_start=0.008, beta_end=0.999):
    """Return FlaxDiff's exponential betas: the cumulative alpha is exp(-12 t) on t = i / T, T =
    `timesteps`, and beta_i = 1 - alpha_bar((i + 1) / T) / alpha_bar(i / T), clipped to [0, `beta_end`].

    `beta_start` is FlaxDiff's argument, which its table reads nothing of. The arithmetic is FlaxDiff's
    `exp_beta_schedule` (flaxdiff/schedulers/exp.py at 15c55b001) in float64 NumPy (`exp_betas`, its
    normalization by alpha_bar(0), which is one, and its clip below at zero, which no beta reaches, exact),
    so the table matches its to the bit; Diffusers' exponential table, which caps every beta at 0.999
    whatever its `beta_end`, is `source_grids.published_betas`'.
    """
    return exp_betas(np.linspace(0, 1, timesteps + 1, dtype=np.float64), beta_end)


class ExpNoiseScheduler(BetaTable):
    """FlaxDiff's exponential beta table (`exp_beta_schedule`); the P2 weight arguments are those of
    `DiscreteNoiseScheduler`."""

    table = staticmethod(exp_beta_schedule)

    def __init__(self, timesteps: int, beta_start: float = 0.008, beta_end: float = 0.999,
                 p2_loss_weight_k: float = 1, p2_loss_weight_gamma: float = 1):
        super().__init__(timesteps, beta_start, beta_end, p2_loss_weight_k, p2_loss_weight_gamma)
