"""Noise schedules as values.

A schedule is the forward process x_t = alpha(t) x_0 + sigma(t) eps over a
time domain [0, T]: how training draws t, how the loss weights a draw and what
the model is told about t. It holds no random state and knows nothing about
the parameterization the model predicts in; `Process` pairs the two.
"""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.division import divided_exactly
from dew.nn.precision import at_least_fp32


def expand(coefficient, x):
    """Return a per-example coefficient `[B]` reshaped to broadcast against `x` `[B, ...]`."""
    return jnp.reshape(coefficient, (-1,) + (1,) * (x.ndim - 1))


def ancestral_step(sigma, following):
    """k-diffusion's `get_ancestral_step` at eta 1 on a descending grid, from `sigma` to `following`, on
    a number or an array of either library: `(sigma_down, sigma_up)`, the level a deterministic step goes
    down to and the fresh noise that brings the marginal back to `following`. With r = following / sigma,
    sigma_up is following sqrt((1 - r)(1 + r)), never past the source's cap of `following`, and
    sigma_down, the source's sqrt(following^2 - sigma_up^2), is following r: the source's squares cancel
    where the two levels are near (1 and 1e-12 apart, a stage of zero), these take no difference of squares
    and neither is read off the other's rounding (row 13657)."""
    ratio = following / sigma
    return following * ratio, following * ((1 - ratio) * (1 + ratio)) ** 0.5


def times(t) -> jax.Array:
    """`t` as an array of at least float32: a float64 run's times stay float64."""
    t = jnp.asarray(t)
    return t.astype(at_least_fp32(t.dtype))

class ByValue:
    """Equal, and hashed, by its settings: its type and each attribute it holds as a value (`settings_of`),
    so an objective holding one keys its trace by what it computes (`Objective.trace_key`; row 6297), where
    an object compared by its identity keyed nothing and a refit traced its step again. A schedule's and a
    prediction transform's attributes are its constructor's settings and the tables they derive."""

    def settings(self) -> tuple:
        return type(self), tuple(sorted((name, settings_of(value)) for name, value in vars(self).items()))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other.settings() == self.settings()

    def __hash__(self) -> int:
        return hash(self.settings())


def settings_of(value):
    """`value` as a hashable value of what it holds: an array (NumPy's or JAX's) by its shape, dtype and
    bytes, a sequence by its parts, another value as itself."""
    if isinstance(value, np.ndarray | jax.Array):
        held = np.asarray(value)
        return held.shape, str(held.dtype), held.tobytes()
    if isinstance(value, list | tuple):
        return type(value), tuple(map(settings_of, value))
    return value


class NoiseScheduler(ByValue, ABC):
    """Defines a forward process x_t = alpha(t) x_0 + sigma(t) eps on the time domain [0, T].

    t = T is the fully noised end.
    """

    T: float

    @abstractmethod
    def rates(self, t) -> tuple[jax.Array, jax.Array]:
        """Return `(alpha, sigma)` at `t`, shaped like `t`."""

    @abstractmethod
    def sample_t(self, key, n: int) -> jax.Array:
        """Draw `n` training times from this schedule's training distribution, independent and alike:
        an objective draws each example's time as `sample_t(its key, 1)` (`Step.sample`), so a draw
        that couples the `n` (stratified, antithetic) is the objective's, over the update's places
        (`Step.places`), as MDLM's is."""

    @abstractmethod
    def weight(self, t) -> jax.Array:
        """Return the schedule's own loss weight at `t`.

        The weight is in the space where the schedule's paired
        parameterization computes the loss.
        """

    def model_time(self, t) -> jax.Array:
        """Return the time value the model is conditioned on at `t`.

        By default this is `t` itself, and a schedule can override it.
        """
        return times(t)

    def prior_scale(self) -> jax.Array:
        """Return the standard deviation of the initial Gaussian draw.

        By default this is sqrt(alpha^2 + sigma^2) at T.
        """
        alpha, sigma = self.rates(jnp.asarray(self.T))
        return jnp.sqrt(alpha ** 2 + sigma ** 2)

    def step_interval(self, t, t_next) -> jax.Array:
        """Return the transfer interval from `t` to `t_next`.

        An ordinary grid advances to its next point, so the interval is
        `t - t_next`.
        """
        return times(t) - times(t_next)

    def half_interval(self, t, t_next) -> jax.Array:
        """Return half a grid interval, where a Runge-Kutta stage places its intermediate points."""
        return (times(t) - times(t_next)) / 2

    def variances(self, t) -> tuple[jax.Array, jax.Array]:
        """Return `(alpha^2, sigma^2)` at `t`, shaped like `t`: the rates squared, unless the
        schedule holds the squares themselves, as a beta table's cumulative products are, whose
        differences a transfer between two of them reads more exactly than the squares of its
        rounded roots (`DiscreteNoiseScheduler`)."""
        alpha, sigma = self.rates(t)
        return alpha ** 2, sigma ** 2

    def snr(self, t) -> jax.Array:
        alpha, sigma = self.rates(t)
        # Rounded to nearest on a CUDA GPU too, as a weight read off it is (`divided_exactly`, row 15448).
        return divided_exactly(alpha, sigma) ** 2


class ContinuousNoiseScheduler(NoiseScheduler):
    """A schedule whose time is a fraction of the trajectory, not an index.

    T is 1.0, so t = 1 is fully noised, and training draws t uniformly. A
    subclass provides the rates and the weight of its parameterization.
    """

    T = 1.0

    def sample_t(self, key, n):
        return jax.random.uniform(key, (n,), jnp.float32, 0.0, self.T)


class GeneralizedNoiseScheduler(ContinuousNoiseScheduler):
    """The variance-exploding schedule family of the EDM paper.

    The paper is Karras et al. 2022, "Elucidating the Design Space of
    Diffusion-Based Generative Models". alpha is 1, and the paired
    preconditioning scales the model input. Every member conditions the
    model on c_noise = log(sigma) / 4 and weights the loss with
    lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma sigma_data)^2 (Eq. 8
    of the paper). A subclass places the sigmas along t (`sigmas`) and
    inverts that placement (`t_of_sigma`) for the solvers that step in
    sigma.
    """

    def __init__(self, sigma_min: float = 0.002, sigma_max: float = 80.0,
                 sigma_data: float = 0.5):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

    @property
    def sigma_range(self) -> tuple[float, float]:
        """The least and greatest sigma the schedule's grid reaches, which a solver keeps its sigmas
        inside (Heun's churn, the Brownian tree): `sigma_min` and `sigma_max` where the grid runs
        between its arguments, as every member's but FlaxDiff's tangent grid does."""
        return self.sigma_min, self.sigma_max

    @abstractmethod
    def sigmas(self, t) -> jax.Array:
        """Return the noise level at `t`."""

    @abstractmethod
    def t_of_sigma(self, sigma) -> jax.Array:
        """Return the time at which `sigmas` gives `sigma`, the inverse of `sigmas`."""

    def rates(self, t):
        sigma = self.sigmas(times(t))
        return jnp.ones_like(sigma), sigma

    def weight(self, t):
        sigma = self.sigmas(times(t))
        # Eq. 8's lambda, written as a sum that needs no epsilon guard.
        return 1 / self.sigma_data ** 2 + 1 / sigma ** 2

    def model_time(self, t):
        return jnp.log(self.sigmas(times(t))) / 4
