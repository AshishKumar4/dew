"""The keyed Brownian bridge and the two-stage DPM-Solver SDE that reads it."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from dew.collective import collective_host
from dew.diffusion.schedules.common import ancestral_step
from dew.nn.precision import rounding_alone
from dew.nn.programs import on_host

from .common import GRID_READ, _sigma_integrator, given


class _Brownian(NamedTuple):
    """The root interval of a keyed dyadic Brownian bridge, shared by a walk.

    `low` and `high` are the interval the source noise sampler is built over,
    and `key` seeds every node of the bridge: a value of the path is a pure
    function of these three and the point asked for.
    """

    key: jax.Array
    low: jax.Array
    high: jax.Array


class _Walked(NamedTuple):
    """A DPM-Solver SDE walk's state: its bridge's key (`_Brownian`; its interval the schedule's, which every
    step reads alike, so a batch of walks mapped over their states, a served batch's, descends one tree's
    nodes as a lone walk does) and where the walk stands, the start of its next step: the point `at`, the
    path's value there and its slope, the value's derivative in the point (each of the sample's shape), so no
    step descends to its start again: the grid's first point's from its state's making
    (`DPMSolverSDE.init`), then each step's end. A walk's steps follow the grid its state was made over, each
    from where the one before it ended, as a multistep solver's history does; a step reads the value moved
    by its slope as far as its start is from `at`, none, so the step's derivative in its start's time is the
    path's (its review: the value alone, made from the grid's values, moved with no time)."""

    key: jax.Array
    at: jax.Array
    value: jax.Array
    slope: jax.Array


MAX_BROWNIAN_DEPTH = int(jnp.finfo(jnp.float32).nmant) + 1
"""How deep a walk descends at most: a float32 position in [0, 1] carries this many significant bits
(24), so a descent deeper cannot tell two positions apart and only pretends to refine."""


def _brownian_walk(state: _Brownian, point, shape, depth: int) -> jax.Array:
    """W(point) - W(low) of the bridge, by Levy's construction to `depth`.

    W(low) is zero and W(high) is sqrt(high - low) times the root draw; each
    level conditions the midpoint of the half the point falls in, which is the
    Brownian bridge's own N((W(a) + W(b)) / 2, (b - a) / 4). A node's draw comes
    from its level and its dyadic index alone, so deepening the construction
    leaves every coarser node where it was, and the path inside the finest
    cell, of width (high - low) / 2**depth, is read off that cell's two ends.

    The descent reads the binary expansion of the normalized position by
    doubling and subtracting, which is exact in binary floating point, and
    names each node by its integer dyadic index, so no level's bounds are
    accumulated and none collapses however deep the construction runs.

    `point` is a scalar: a source noise sampler is one tree over the whole
    batch tensor, so the interval is the grid's, not a row's.
    """
    return _brownian_walks(state, (point,), shape, depth)[0]


def _brownian_walks(state: _Brownian, points, shape, depth: int) -> tuple[jax.Array, ...]:
    """`_brownian_walk` at each of `points` (scalars), descended together: a node the descent of a point
    shares with the one before it (the same index at a level, as two descents that part never meet again) is
    drawn once and read by both, each value bit for bit its own walk's. A DPM-Solver SDE step reads two
    points of the path, its middle and its end, whose descents share the path's coarse levels
    (`DPMSolverSDE.step`)."""
    return _values(_cells(state, points, shape, depth))


def _values(cells: tuple[tuple[jax.Array, ...], ...]) -> tuple[jax.Array, ...]:
    """The path at the point each of `cells` holds (`_cells`), read straight across its finest cell: the one
    interpolation the walk's steps (`_path`) and its queries (`_brownian_walks`) read."""
    return tuple(low + position * (high - low) for low, high, position, _ in cells)


def _position(state: _Brownian, point) -> jax.Array:
    """`point`'s place in the bridge's interval (`_scaled`), clipped to it (`_clipped`): a point outside it
    at its nearer end."""
    return _clipped(_scaled(state, point))


def _scaled(state: _Brownian, point) -> jax.Array:
    """`point`'s place in the bridge's interval, its low end 0 and its high end 1: a zero-width interval's,
    which no walk queries (`_cells`), over a width of one."""
    span = state.high - state.low
    return (point - state.low) / jnp.where(span > 0, span, 1.0)


_clipped = functools.partial(jnp.clip, min=0.0, max=1.0)
"""A scaled place (`_scaled`) held to the bridge's interval, [0, 1]."""


def _cells(state: _Brownian, points, shape, depth: int) -> tuple[tuple[jax.Array, ...], ...]:
    """The finest cell of the bridge holding each of `points` (`_brownian_walks`): the path's values at its
    two ends, the point's normalized position within it, and its dyadic index."""
    span = state.high - state.low
    # A grid whose only interval lands on sigma zero prepares a zero-width
    # interval and never queries it; the walk stays at the path's origin (`_position`).
    root = jnp.sqrt(span) * jax.random.normal(jax.random.fold_in(state.key, 0), shape, dtype=jnp.float32)
    start = tuple((jnp.zeros(shape, jnp.float32), root, _position(state, point), jnp.zeros((), jnp.int32))
                  for point in points)

    def drawn(level, index):
        node = jax.random.fold_in(jax.random.fold_in(state.key, level), 2 * index + 1)
        return jax.random.normal(node, shape, dtype=jnp.float32)

    # One level of every descent: a loop of `depth` iterations, so a step's program holds one level's draws
    # however deep the construction runs, rather than `depth` of them per query.
    def level_of(level, carried):
        walked, before, held = [], None, None
        for value_low, value_high, position, index in carried:
            draw = (drawn(level, index) if before is None
                    else lax.cond(index == before, lambda held=held: held,
                                  lambda index=index: drawn(level, index)))
            before, held = index, draw
            # 2**(1 - level) exactly, as the unrolled construction's Python constant is, not a traced power.
            deviation = 0.5 * jnp.sqrt(span * jnp.ldexp(jnp.float32(1.0), 1 - level))
            value_middle = 0.5 * (value_low + value_high) + deviation * draw
            position = position * 2.0
            right = position >= 1.0
            position = position - right.astype(jnp.float32)
            walked.append((jnp.where(right, value_middle, value_low),
                           jnp.where(right, value_high, value_middle), position,
                           2 * index + right.astype(jnp.int32)))
        return tuple(walked)

    return jax.lax.fori_loop(1, depth + 1, level_of, start)


def _path(state: _Brownian, points, shape, depth: int) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """The path at each of `points` (`_brownian_walks`) and its slope there, its derivative in the point: its
    finest cell's, through which the path runs straight, the difference of its ends over the cell's width,
    divided by the width's square root twice, so a difference of a Brownian path's size is a draw's before it
    is scaled, in range wherever the slope is (round 2 of its review: the descent's own derivative, the
    position's tangent doubled at each level, overflowed over a narrow interval, and 0 times it read NaN);
    times the derivative of the point's position (`_position`) as a descent to it reads it, the interval's
    width aside (`_within`): so a slope the walk holds where it stands is the derivative a query there reads,
    at the interval's ends too (at its top, where a walk from the schedule's first time starts, the slope
    once, not twice)."""
    cells = _cells(state, points, shape, depth)
    span = state.high - state.low
    # The cell's width's square root, the bridge's over 2**(depth / 2), each factor a float32's.
    root = jnp.sqrt(jnp.where(span > 0, span, 1.0)) * jnp.sqrt(jnp.ldexp(jnp.float32(1.0), -depth))
    slopes = []
    for point, (low, high, _, _) in zip(points, cells, strict=True):
        slope = (high - low) / root / root
        slopes.append(_within(state, point).astype(slope.dtype) * slope)
    return _values(cells), tuple(slopes)


def _within(state: _Brownian, point) -> jax.Array:
    """The derivative of `point`'s position (`_position`) in its scaled place (`_scaled`), the clip's own
    (`_clipped`): one inside the interval, none outside it, where the path holds its end's value, and at
    either end a half, as JAX differentiates a descent to that point."""
    scaled = _scaled(state, point)
    return jax.jvp(_clipped, (scaled,), (jnp.ones_like(scaled),))[1]


def _normalized(increment, first, second) -> jax.Array:
    """A bridge's `increment` over `[first, second]`, normalized the way
    k-diffusion's `BrownianTreeNoiseSampler` normalizes it: signed with the
    interval's direction and divided by the square root of its width, so the
    result is a standard normal draw carrying the path's correlations. An
    interval of no width has none: zero, where the division has no value."""
    width = jnp.abs(second - first)
    return jnp.where(width > 0, increment / jnp.sqrt(jnp.where(width > 0, width, 1)), 0)


def _bridge(key: jax.Array, schedule) -> _Brownian:
    """The walk's bridge under `key` over the schedule's sigma domain (`sigma_range`, its own numbers), the
    interval the source's tree is built over: so a walk over a suffix of the grid keeps the whole grid's
    path, and every step of every walk of a batch reads one interval."""
    low, high = schedule.sigma_range
    return _Brownian(key, jnp.asarray(low, jnp.float32), jnp.asarray(high, jnp.float32))


def _sde_step(x, denoised, sigma, target):
    """The deterministic part of one `DPMSolverSDEScheduler` step, in the
    exponential form it evaluates: (target / sigma) x - expm1(log target -
    log sigma) x_0, which is the Euler step to `target` regrouped so the
    coefficient stays accurate when the levels are close."""
    return (target / sigma) * x - jnp.expm1(jnp.log(target) - jnp.log(sigma)) * denoised


@struct.dataclass
class DPMSolverSDE:
    """Diffusers 0.34.0's `DPMSolverSDEScheduler`, k-diffusion's
    `sample_dpmpp_sde` midpoint solver over a Brownian tree.

    Each interval takes two ancestral first-order steps from its own start:
    one to the geometric midpoint of sigma_t and sigma_s, where the model is
    evaluated, and one to sigma_s with that midpoint's clean prediction. Both
    steps go down to k-diffusion's sigma_down and add sigma_up of noise, and
    both draw that noise from one Brownian path over the trajectory's sigma
    interval: the first over `[sigma_t, sigma_mid]` and the second over
    `[sigma_t, sigma_s]`, so the two are correlated exactly as nested
    increments of one path. The source's sampler transforms sigma with the
    identity even though its own steps integrate -log(sigma), so the interval
    widths are sigma differences.

    `depth` resolves the root interval to `(sigma_max - sigma_min) / 2**depth`:
    on a published VP table's span of about 14.6 the default reaches 8.7e-7,
    at or inside the reference tree's own 1e-6 tolerance, and it is also where
    a float32 position runs out of mantissa, so no deeper descent tells two
    sigmas apart. A zero-sigma target has no ancestral step and lands on the
    clean prediction.

    The root interval is the schedule's positive sigma domain, not the grid's
    extremes, as the source builds its tree over every positive sigma it
    prepared, so a walk over a suffix of the grid keeps the whole grid's path.

    `seed` is the source's `noise_sampler_seed`: the path is then fixed by
    the checkpoint, independent of the walk's key. A Torch seed names no JAX
    stream, so it seeds this bridge rather than reproducing the reference tree.
    It is the solver's one pytree leaf, so a compiled walk takes another seed
    as data; the rest is static.
    """

    depth: int = struct.field(pytree_node=False, default=MAX_BROWNIAN_DEPTH)
    seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.depth) is not int or not 1 <= self.depth <= MAX_BROWNIAN_DEPTH:
            raise ValueError(f"the Brownian bridge takes 1 to {MAX_BROWNIAN_DEPTH} levels, "
                             f"the mantissa of a float32 position, not {self.depth}")
        # A seed is data a compiled walk takes, so a given one fits 31 bits.
        if (self.seed is not None and given(self.seed)
                and (type(self.seed) is not int or not 0 <= self.seed < 2 ** 31)):
            raise ValueError(f"the noise sampler's seed is an integer in [0, 2**31), not {self.seed}")

    def init(self, x, times, process, *, key):
        schedule = _sigma_integrator("DPMSolverSDE", process)
        with on_host():
            sigmas = collective_host(schedule.sigmas(jnp.asarray(times, jnp.float32)), phase=GRID_READ)
            if times.shape[0] > 1 and (sigmas[:-1] <= 0).any():
                raise ValueError("sigma=0 source has no finite update: DPMSolverSDE "
                                 "steps down from the interval's own sigma")
        low, high = schedule.sigma_range
        if not 0 < low <= high:
            raise ValueError("the Brownian tree needs a positive sigma domain, and this "
                             f"schedule reports [{low}, {high}]")
        root = key if self.seed is None else jax.random.PRNGKey(self.seed)
        # The path where the walk starts, at the grid's first level as its first step reads it (`step`), each
        # add and multiply rounded alone as a step's are (`dew.sampling.walks`), so a state made eagerly and
        # one made within a program start the walk at one value.
        start = jnp.min(process.rates(jnp.asarray(times)[:1], like=x)[1])
        if jnp.shape(times)[0] == 1:
            # A grid of one point takes no step, so nothing reads where its walk stands: no descent (train
            # 1534's F8: a one-step image task drew the whole bridge for a state its walk ignores).
            still = jnp.zeros(x.shape, jnp.float32)
            return _Walked(root, start, still, still)
        with rounding_alone():
            (value,), (slope,) = _path(_bridge(root, schedule), (start,), x.shape, self.depth)
        return _Walked(root, start, value, slope)

    def step(self, x, t, t_next, denoised, eps, state, key, process, denoise):
        schedule = _sigma_integrator("DPMSolverSDE", process)
        _, sigma_t = process.rates(t, like=x)
        _, sigma_s = process.rates(t_next, like=x)
        start, end = jnp.min(sigma_t), jnp.min(sigma_s)
        stood = (state.at, state.value, state.slope)

        def midpoint(_):
            sigma_mid = jnp.exp(0.5 * (jnp.log(sigma_t) + jnp.log(sigma_s)))
            middle = jnp.min(sigma_mid)
            # The path at the step's start where the walk stands (`_Walked`), its middle and end descended
            # together: two descents a step, where reading each interval's two ends took four.
            at_start = state.value + state.slope * (start - state.at)
            (at_middle, at_end), (_, slope) = _path(_bridge(state.key, schedule), (middle, end), x.shape,
                                                    self.depth)
            first_down, first_up = ancestral_step(sigma_t, sigma_mid)
            x_mid = (_sde_step(x, denoised, sigma_t, first_down)
                     + _normalized(at_middle - at_start, start, middle) * first_up)
            denoised_mid, _ = denoise(x_mid, schedule.t_of_sigma(sigma_mid.reshape(-1)))
            down, up = ancestral_step(sigma_t, sigma_s)
            stepped = (_sde_step(x, denoised_mid, sigma_t, down)
                       + _normalized(at_end - at_start, start, end) * up)
            # Kept in the walk's own types, which its state was made in, whatever type the grid it is handed.
            return stepped, tuple(part.astype(held.dtype) for part, held in zip((end, at_end, slope), stood,
                                                                                strict=True))

        stepped, ended = lax.cond(jnp.all(sigma_s == 0), lambda _: (denoised, stood), midpoint, None)
        # A step between equal levels has no length and leaves x as it is, as Euler's does
        # (`_euler_step`): a grid repeating a sigma, its final sigma_min among them; the walk stands where it
        # stood.
        at, value, slope = (jnp.where(end == start, held, part)
                            for held, part in zip(stood, ended, strict=True))
        return (jnp.where(sigma_s == sigma_t, x, jnp.where(sigma_s > 0, stepped, denoised)),
                state._replace(at=at, value=value, slope=slope))
