"""The solver step contract, endpoint checks and history arithmetic shared by concrete solvers."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax
from typing_extensions import TypeVar

from dew.diffusion.process import Process
from dew.diffusion.schedules import GeneralizedNoiseScheduler
from dew.nn.aligned import aligned_sum
from dew.nn.derivatives import straight_through
from dew.nn.precision import at_least_fp32, power2
from dew.nn.programs import on_host

# tests/test_samplers.py checks the Diffusers-named solvers' trajectories and
# trajectory gradients against fixtures recorded by tools/diffusers_reference.py;
# tools/diffusers_limits_reference.py verifies the finite endpoint limits.

# A solver whose state nobody names is a solver over any state: `StateT` is
# covariant, so `Solver` written bare is the type every concrete solver
# satisfies, and a call site that carries the state names it.
StateT = TypeVar("StateT", covariant=True, default=object)


def given(value: float | int | jax.Array | jax.stages.ArgInfo) -> bool:
    """Whether a struct's data leaf `value` was given as a value its `__post_init__` checks, not handed it by
    a transformation: jit's tracer, an array, or the description a lowered program's arguments hold
    (`jax.stages.ArgInfo`), which `jax.jit(...).lower` builds the struct over and Dew's programs lower
    (`dew.nn.kernels.options.program`)."""
    return not isinstance(value, jax.Array | jax.stages.ArgInfo)


class Solver(Protocol[StateT]):
    """The interface for one diffusion solver step and the state it keeps between steps.

    `StateT` is that state: nothing for a one-step solver, the previous model
    outputs for a multistep one. It is a type parameter, so each solver's own
    state type is checked at its call sites.

    A solver is a pytree, as a pipeline call takes it as data: a
    `flax.struct.dataclass` whose numbers are fields and whose settings are
    `struct.field(pytree_node=False)`, and a solver wrapping another holds it
    as a field.
    """

    def init(self, x, times, process, *, key) -> StateT:
        """Return the initial state for sampling from `x` over the concrete grid `times`.

        It checks the grid's endpoint domains at compile time. `key` is the
        root key of the whole sampling run, or a `RowSolver`'s `RowKeys`; only
        `DPMSolverSDE` reads it, for its whole-trajectory Brownian tree. Each
        step draws from the folded key passed to it.
        """
        ...

    def step(self, x, t, t_next, denoised, eps, state, key, process,
             denoise, /) -> tuple[jax.Array, StateT]:
        """Return the sample at `t_next` and the new state, from `x` and the model's `(denoised, eps)` at `t`.

        `sample` passes every argument by position, so a solver over another
        algebra can name the pair for what it reads: the discrete solver takes
        log-probabilities where a Gaussian one takes eps.
        """
        ...


@struct.dataclass
class RowKeys:
    """One typed PRNG key per row of a batch, `keys` `[B]`, for a solver whose draws are row by row
    (`RowSolver`): a row's draws are its own key's, whatever rows sample beside it, as they are
    sampled alone, while the model still runs once over the batch."""

    keys: jax.Array


@runtime_checkable
class RowSolver(Solver[StateT], Protocol[StateT]):
    """A solver that draws each row by its own key (`RowKeys`): `sample` hands `step_rows` the
    step's row keys where it hands `step` one key."""

    def step_rows(self, x, t, t_next, denoised, eps, state, keys: jax.Array, process,
                  denoise, /) -> tuple[jax.Array, StateT]:
        """`step`, row `i` drawing from `keys[i]` alone."""
        ...


def _check_endpoint_domain(process: Process, times: jax.Array, *,
                           source: bool = False, target: bool = False, reason: str) -> None:
    """Reject undefined endpoint integrals while the sampling grid is concrete.

    This runs at initialization, including compile-time initialization in
    sample(), rather than introducing host callbacks into a solver step.
    """
    if times.shape[0] < 2:
        return
    with on_host():
        alpha, sigma = process.sampler_schedule.rates(times)
        if source and bool(jnp.any(alpha[:-1] == 0)):
            raise ValueError("alpha=0 source has no finite update: " + reason)
        if target and bool(jnp.any(sigma[1:] == 0)):
            raise ValueError("sigma=0 target has no finite update: " + reason)


def _grid_levels(process: Process, times: jax.Array) -> tuple[np.ndarray, np.ndarray]:
    """The concrete grid's alpha and sigma at each point, on the host, as a walk that steps in them
    reads them in float32."""
    with on_host():
        alpha, sigma = process.sampler_schedule.rates(jnp.asarray(times))
        return np.asarray(alpha), np.asarray(sigma)


def _solved_levels(process: Process, times: jax.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The concrete grid's alpha, sigma and lambda = log(alpha) - log(sigma) at each point, in float64
    on the host: what a solver whose weights depend on the grid alone solves them from, once, before
    the walk, so the walk's own arithmetic is its weighted sums alone (`_weighted`). The rates are the
    ones the walk's model reads (the schedule's, at the walk's precision), widened: weights solved from
    them cancel as the model's outputs at those rates do, where exact rates the model never reads
    would not. In float32 the walk's own lambda from a log-SNR of -5 rounded to 2.4e-7, which the
    noise-prediction updates amplified (rows 13650 to 13653)."""
    alpha, sigma = (rate.astype(np.float64) for rate in _grid_levels(process, times))
    return alpha, sigma, _half_log_snr(np, alpha, sigma)


def _half_log_snr(xp, alpha, sigma):
    """lambda = log(alpha) - log(sigma), the variable DPM-Solver integrates in, in `xp` (NumPy on the host,
    a table's float64; jax.numpy in the walk, its derivative in the grid's times, `_timed_weights`): -inf at a
    zero alpha and inf at a zero sigma, each a constant whose derivative is none, where a log of zero's
    would be no number (a node the source's limit weighs by nothing)."""
    def logged(rate):
        positive = rate > 0
        return xp.where(positive, xp.log(xp.where(positive, rate, 1.0)), -xp.inf)

    return logged(alpha) - logged(sigma)


def _step_rates(process: Process, t: jax.Array, dtype) -> tuple[jax.Array, jax.Array]:
    """The grid's alpha and sigma at a step's time `t` (`[B]`, one grid for every row), in `dtype`: what a
    tabled row's weights were solved from on the host (`_solved_levels`), traced, so the row's derivative in
    the walk's times is theirs (`_timed_weights`). The grid's time its first row's; an empty batch's, whose
    step weighs no row, time 0's (its review: the first of no row was refused)."""
    alpha, sigma = process.sampler_schedule.rates(jnp.sum(jnp.reshape(t, (-1,))[:1]))
    return jnp.asarray(alpha, dtype), jnp.asarray(sigma, dtype)


def _split(weights: np.ndarray, dtype) -> np.ndarray:
    """Float64 `weights` as `dtype` triples, `[..., 3]`: each weight over a power of two, `2^e`, rounded,
    then what the rounding left, rounded again, and `e`. Weighed by the pair and its power (`_sum`), a term
    carries its weight to about twice `dtype`'s precision: a weight rounded once to float32 errs by up to
    half an ulp, the same for every entry of the tensor it scales, an error no elementwise rounding averages
    away, and the walk's float32 reference's own weights, rounded inside its walk, err by as much on either
    side, cancelling at some steps by chance (rows 13650 to 13653). `e` is zero for a weight a normal pair
    holds, else its binade, the pair then its significand, so a weight below the format's normals keeps its
    digits where a device flushes subnormals (DPM-Solver's history weight of a variance-exploding grid at
    64, 16 and 12 times 2^-126, about -0.4 2^-126 of the history's difference; train 1461's P0), and one in
    or past the format's top binade is finite, its products exact beside the step's others (a
    variance-exploding grid from 2^97 to 2^126 weighs a zero difference by about -2^141, which cast whole
    is -inf and times zero NaN; train 1490's P-F1)."""
    format_ = np.finfo(dtype)
    tiny = (weights != 0) & (np.abs(weights) < 2.0 ** (float(format_.minexp) + float(format_.nmant) + 2))
    apart = tiny | (np.abs(weights) >= 2.0 ** (float(format_.maxexp) - 1))
    _, exponent = np.frexp(np.where(apart, weights, 1.0))
    powers = np.where(apart, exponent - 1, 0)
    scaled = np.ldexp(weights, -powers)
    high = scaled.astype(dtype)
    return np.stack([high, (scaled - high.astype(np.float64)).astype(dtype), powers.astype(dtype)], axis=-1)


class Moved(NamedTuple):
    """A shifted difference x - shift m (`_moved`) as `_weighted` weighs it beside its partner m: `whole` as
    the walk takes it, rounded, and `low`, what its rounding dropped, weighed beside it, so a shift that
    rounds x away keeps it (2^-26 less 1 is -1 and 2^-26: train 1389's P0); both zero where the
    difference is past the float's range though x and m are not (`over`, `finite`), there taken unshifted, a
    x + b m, x weighed by the difference's weight and m by its own unshifted weight (`_shifted`'s b) where its
    row shifted them (`shift`, its column): `x`, the column of m among the step's terms (`partner`) and of b
    in its row (`kept`)."""

    whole: jax.Array
    low: jax.Array
    x: jax.Array
    over: jax.Array
    finite: jax.Array
    shift: int
    partner: int
    kept: int

    def shifted(self, row: jax.Array) -> jax.Array:
        """Whether `row` shifted it: a row that takes no shift (an endpoint's, a pure-noise source's or a
        clean target's) weighs its terms as they are."""
        return row[self.shift, 0] != 0


class Apart(NamedTuple):
    """A history's difference a - b (`_apart`) as `_weighted` weighs it: `whole` as the walk takes it, zero
    where it is past the float's range though a and b are not (`over`, `finite`); apart, w a - w b, where the
    step taken whole is (a step's two outputs at the float's extremes: train 1379's P-F1)."""

    whole: jax.Array
    a: jax.Array
    b: jax.Array
    over: jax.Array
    finite: jax.Array


Term = jax.Array | Moved | Apart
"""A term a solved step weighs (`_weighted`)."""


def _apart(a, b) -> Apart:
    """a - b as `_weighted` weighs it (`Apart`)."""
    whole = a - b
    finite = jnp.isfinite(a) & jnp.isfinite(b)
    over = ~jnp.isfinite(whole) & finite
    return Apart(jnp.where(over, jnp.zeros_like(whole), whole), a, b, over, finite)


def _sum(row: jax.Array, terms: Sequence[jax.Array], residuals: Sequence[tuple[int, jax.Array]] = (), *,
         timed: jax.Array | None = None) -> jax.Array:
    """The sum of `terms` each weighed by its entry of `row` (`[columns, 3]`, each weight as the triple
    `_split` makes), with `residuals`, what some terms' own rounding dropped, each weighed beside its term's
    column by its weight's high part: every product exact and their sum rounded once (`aligned.aligned_sum`),
    so products past the float's range that cancel sum in it (weights 1, 1 and -1 of three terms of 2^127 sum
    to 2^127, where two formed first passed the range; train 1519's P-F6), and a small one beside them keeps
    its digits, where a plain float32 sum rounds each term onto the grid of the largest so far and loses a
    shifted difference's rounding (`unipc.default`, m's weight several times x's: its third step erred 1.498
    times the reference's from float64 summed plainly, 1.434 compensated, pooled over its 40 seeds). A term
    the row weighs by zero is not read, so an operand the step does not take (an unused conversion's
    overflow, a history slot not yet filled) adds nothing, not its zero product's NaN.
    Its derivatives at every order are the aligned sum's, each product's own factors': in the terms, each
    its weight times their tangents; with `timed`, the row's weights as the walk forms them from its times
    (`_timed_weights`), each beside its term in a product of no value, in the times too, those weights'
    tangents times the terms, every finite term read (a weight may move off zero: a step of no length's),
    and across the times and the terms their tangents' products (train 1519's P-F3: the terms held constant
    beside the moving weights, a walk's derivative in its times of its derivative in its sample read
    zero)."""
    products = [product for index, term in enumerate(terms) for product in _weighed(row[index], term)]
    products += [product for index, residual in residuals
                 for product in _weighed(row[index], residual, parts=1)]
    if timed is not None:
        for index, term in enumerate(terms):
            held = jnp.where(jnp.isfinite(timed[index]), timed[index], 0)
            products.append([held - lax.stop_gradient(held), jnp.where(jnp.isfinite(term), term, 0)])
    return aligned_sum(products)


def _weighed(weight: jax.Array, term: jax.Array, parts: int = 2) -> list[list[jax.Array]]:
    """`term` under `weight` (`_split`'s triple) as `_sum`'s products: each of the pair's first `parts` times
    the weight's power of two, `2^e`, held as two factors the float holds (`2^(e - floor(e / 2))` and
    `2^floor(e / 2)`: a power past its range on either side its two halves), and the term, which reads as
    zero where the weight is zero."""
    read = jnp.where(weight[0] == 0, jnp.zeros_like(term), term)
    power = weight[2].astype(jnp.int32)
    half = power // 2
    one = jnp.ones((), weight.dtype)
    scales = [power2(one, power - half), power2(one, half)]
    return [[part, *scales, read] for part in (weight[0], weight[1])[:parts]]


def _weighted(row: jax.Array, terms: Sequence[Term], timed: jax.Array | None = None) -> jax.Array:
    """The sum of `terms` each weighed by its entry of `row` (`_sum`): one step of a solver whose weights
    are solved before the walk (`_solved_levels`). A shifted difference (`Moved`, its rounding beside it)
    and a history's (`Apart`) are weighed whole, and where one is past the float's range, or a history's
    reads as zero though its operands differ (a subnormal a device flushes), or the step taken so is past
    the range, though their operands are finite, the step is taken plain: each shifted one unshifted,
    a x + b m (`Moved`), each history's difference apart, w a - w b, where it alone is past the float's range
    or vanished, and whole where it is not; the weights a walk without them takes, so no step that walk
    takes finite overflows or loses x for them (train 1362's P-F2, 1373's F1, 1379's P-F1, 1389's P0s).
    Its derivatives at every order are those of the step's linear form in its operands (`_unshifted`), and,
    `timed` given (the row's weights as the walk forms them from its times, `_timed_weights`), in the
    times too (`_sum`'s)."""
    special = [(term, row[index, 0] != 0) for index, term in enumerate(terms)
               if not isinstance(term, jax.Array)]
    if not special:
        return _sum(row, terms, timed=timed)
    # Each shifted difference's rounding weighed beside it, among the weights' residuals (`Moved.low`).
    total = _sum(row, [term if isinstance(term, jax.Array) else term.whole for term in terms],
                 [(index, term.low) for index, term in enumerate(terms) if isinstance(term, Moved)])
    plain_row, plain, apart, weights = _partnered(row, terms), [], [], []
    vanished = jnp.zeros(jnp.shape(total), bool)
    for index, term in enumerate(terms):
        if isinstance(term, Moved):
            # Unshifted where its row shifted (its partner's weight `_partnered`'s).
            plain.append(jnp.where(term.shifted(row), term.x, term.whole))
        elif isinstance(term, Apart):
            # Apart where it alone is past the float's range, or the difference reads as zero though its
            # operands differ; a finite difference whole elsewhere (train 1389's P0: a shifted term's overflow
            # expands no difference that does not).
            lost = (term.whole == 0) & (term.a != term.b) & term.finite & (row[index, 0] != 0)
            vanished = vanished | lost
            expanded = term.over | lost
            plain.append(jnp.where(expanded, term.a, term.whole))
            apart.append(jnp.where(expanded, term.b, jnp.zeros_like(term.b)))
            weights.append(row[index].at[:2].multiply(-1))
        else:
            plain.append(term)
    if apart:
        plain_row = jnp.concatenate([plain_row, jnp.stack(weights)])
    over = functools.reduce(jnp.logical_or, [term.over & active for term, active in special])
    finite = functools.reduce(jnp.logical_and, [term.finite | ~active for term, active in special])
    stepped = jnp.where((over | vanished | ~jnp.isfinite(total)) & finite,
                        _sum(plain_row, [*plain, *apart]), total)
    # Its derivatives the step's on its operands as the row weighs them, each shifted difference unshifted (a
    # difference's tangent formed before it is weighed passes the float's range where the step's does not:
    # x = m = 1, their tangents 2^127 and -2^127; train 1430's P0) and each history's difference as its two
    # operands; and, where the row moves with the walk's times (`timed`), in them (`_sum`).
    rows, read, moving = _unshifted(row, terms, timed)
    return straight_through(_sum(rows, read, timed=moving), stepped)


def _partnered(row: jax.Array, terms: Sequence[Term], weights: jax.Array | None = None) -> jax.Array:
    """`weights`' (`row`'s, where given none) of `terms`, each shifted difference's partner (`Moved.partner`)
    at its weight in the step taken unshifted, a x + b m: b (`Moved.kept`) where `row` shifted them, its own
    where it did not. Built once a step, for its plain form and its derivatives alike (`_weighted`,
    `_unshifted`; train 1505's F4)."""
    weights = row if weights is None else weights
    weighed = weights[:len(terms)]
    for term in terms:
        if isinstance(term, Moved):
            weighed = weighed.at[term.partner].set(jnp.where(term.shifted(row), weights[term.kept],
                                                             weights[term.partner]))
    return weighed


def _unshifted(row: jax.Array, terms: Sequence[Term], timed: jax.Array | None = None
               ) -> tuple[jax.Array, list[jax.Array], jax.Array | None]:
    """The step's linear form in its operands (`_weighted`), every derivative of it the step's own: its row,
    its partners' weights unshifted (`_partnered`), with every shifted difference (`Moved`) read as its x and
    every history's (`Apart`) as its two operands, b under its weight negated in a row of its own, whatever
    their values; and the weights the walk forms from its times (`timed`) alike, where given."""
    rows, moving = _partnered(row, terms), None if timed is None else _partnered(row, terms, timed)
    read, apart = [], []
    for index, term in enumerate(terms):
        match term:
            case Moved():
                read.append(term.x)
            case Apart():
                read.append(term.a)
                apart.append((index, term.b))
            case _:
                read.append(term)
    if not apart:
        return rows, read, moving
    rows = jnp.concatenate([rows, jnp.stack([rows[index].at[:2].multiply(-1) for index, _ in apart])])
    if moving is not None:
        moving = jnp.concatenate([moving, jnp.stack([-moving[index] for index, _ in apart])])
    return rows, [*read, *(b for _, b in apart)], moving


def _shifted(xp, a, b, shift):
    """The weights of x - shift m and of m that weigh x by `a` and m by `b`, so a x + b m is
    a (x - shift m) + (b + a shift) m. With `shift` the rate the model read m at (sigma for eps, alpha
    for the clean prediction) x - shift m is the walk's cancellation of the sample's noise or signal,
    taken in the model's own rate, and the weight left on m is the target's rate there: a first-order
    exponential step is a (x - sigma_s eps) + sigma_t eps, or a (x - alpha_s x_0) + alpha_t x_0. A rounded
    a then scales what is left of x, not x itself. Returns the weights of x - shift m (`_moved`) and of m,
    the shift, and b, m's weight in the step unshifted (`Moved.kept`); a step that moves x by nothing (b 0,
    an interval of no length) keeps x as it is, unshifted, where x - shift m and back would round x away. In
    `xp` (`_half_log_snr`'s)."""
    moving = b != 0
    return a, xp.where(moving, b + a * shift, b), xp.where(moving, shift, 0.0), b


def _moved(x, output, row: jax.Array, shift: int, partner: int, kept: int) -> Moved:
    """x - shift output (`_shifted`; `shift` its row's column, read at its high part) as `_weighted` weighs
    it, beside `output` as the step's term `partner`, whose unshifted weight is the row's column `kept`: the
    difference exact and rounded once, and what that rounding dropped, exact and rounded once too (`_sum`), so
    a shift that rounds x away keeps it (2^-26 less 1 is -1 and 2^-26: train 1389's P0); taken unshifted
    where the difference is past the float's range though x and output are not (2^127 less -2^127 is past
    float32's, while the step itself need not be; train 1362's P-F2), or reads as zero though an operand it
    reads does not, a difference below the least subnormal (train 1423's P0), whose shifted step would lose
    it."""
    unit = jnp.zeros_like(row[shift]).at[0].set(1)
    shifted = row[shift].at[1].set(0).at[0].multiply(-1)
    whole = _sum(jnp.stack([unit, shifted]), [x, output])
    low = _sum(jnp.stack([unit, shifted, -unit]), [x, output, whole])
    finite = jnp.isfinite(x) & jnp.isfinite(output)
    read = (x != 0) | ((output != 0) & (row[shift, 0] != 0))
    over = (~jnp.isfinite(whole) | ((whole == 0) & (low == 0) & read)) & finite
    held = ~over & jnp.isfinite(low)
    return Moved(jnp.where(over, jnp.zeros_like(whole), whole), jnp.where(held, low, jnp.zeros_like(low)), x,
                 over, finite, shift, partner, kept)


def _column(names: tuple[str, ...], name: str) -> int:
    """`name`'s column in a row of weights that leads with `names`."""
    return names.index(name)


def _history_gaps(orders: Sequence[int]) -> list[tuple[int, int]]:
    """The pairs of grid points a multistep update divides by the gap between: at step i of order k,
    each two of the k points it interpolates, i - k + 1 through i."""
    return [(i - m, i - n) for i, k in enumerate(orders) for m in range(k) for n in range(m + 1, k)]


def _check_gaps(levels: np.ndarray, gaps: Iterable[tuple[int, int]], reason: str) -> None:
    """Reject a grid on which the walk divides by a gap of no length, before the walk runs.

    `levels` is the variable the updates take differences in, one per grid
    point at the precision they divide in: the walk's for a solver that
    divides in the walk (`_grid_levels`), so values distinct only where the
    grid was built are caught too, float64 for one that solves its weights
    before it (`_solved_levels`). `gaps` are the pairs of points
    whose difference the updates the walk takes divide by, as each step's
    order selects them. An interval no update divides by is not one of them:
    a first-order step over an empty interval stays where it is, as the
    source's does, while a higher order there is undefined, as the source's
    is.
    """
    if any(levels[first] == levels[second] for first, second in gaps):
        raise ValueError("two points of the grid have one noise level, an interval of no length that "
                         + reason + "; take fewer steps, another spacing or a lower order")


def _sigma_integrator(name: str, process: Process) -> GeneralizedNoiseScheduler:
    schedule = process.sampler_schedule
    if not isinstance(schedule, GeneralizedNoiseScheduler):
        raise ValueError(
            f"{name} integrates dx/dsigma = eps, which holds only when alpha is 1, "
            f"so it needs a GeneralizedNoiseScheduler and not {type(schedule).__name__}")
    return schedule


def _unit_noise(key, x):
    """The unit normal a stochastic step draws from its key at `x`'s shape: in float32 whatever the
    run's precision, so a float64 walk draws a float32 walk's innovations widened, and is its truth."""
    return jax.random.normal(key, x.shape, dtype=jnp.float32)


def _push(buffer, value):
    """`buffer` with its oldest entry dropped and `value` appended, so the
    most recent entry is last."""
    return jnp.concatenate([buffer[1:], value[None]], axis=0)


class Tabled(NamedTuple):
    """What a multistep solver whose weights are solved before the walk carries: the last `depth` model
    outputs, most recent last (slots not yet filled hold zeros, which no row weighs), and the grid's rates at
    the times they were read (`alphas`, `sigmas`; ones where not yet filled), each step's row of weights and
    its order, and the number of steps taken, which picks them. The rates are the walk's own, traced: the
    rows' derivative in the grid's times (`_timed_weights`)."""

    outputs: jax.Array
    alphas: jax.Array
    sigmas: jax.Array
    rows: jax.Array
    orders: jax.Array
    taken: jax.Array

    def push(self, output, alpha, sigma) -> Tabled:
        return self._replace(outputs=_push(self.outputs, output), alphas=_push(self.alphas, alpha),
                             sigmas=_push(self.sigmas, sigma))

    def row(self) -> jax.Array:
        return self.rows[self.taken]

    def order(self) -> jax.Array:
        return self.orders[self.taken]

    def advance(self) -> Tabled:
        return self._replace(taken=self.taken + 1)


Rows = Callable[..., np.ndarray | jax.Array]
"""A tabled solver's weights of one step at an order (`row(xp, order, alphas, sigmas, alpha_t, sigma_t)`,
in `_half_log_snr`'s `xp`): from the rates of the points up to the step's source, the latest last (ones
before the grid's first), and its target's."""


def _tabled(x, depth: int, row: Rows, columns: int, orders: Sequence[int], alpha: np.ndarray,
            sigma: np.ndarray) -> Tabled:
    """A walk's first `Tabled` state from `x` over a grid of rates `alpha`, `sigma` (`_solved_levels`): no
    outputs yet, and each step's `row` of `columns` weights at its order of `orders` solved on the host in
    float64, `depth` points of rates back, and split in `x`'s dtype (`_split`), so a float64 walk weighs in
    float64 (ledger 2063); a grid of one point's none (its review: no row stacked none)."""
    dtype = at_least_fp32(x.dtype)
    ones = np.ones(depth - 1)
    alphas, sigmas = np.concatenate([ones, alpha]), np.concatenate([ones, sigma])
    rows = np.zeros((len(orders), columns))
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, order in enumerate(orders):
            rows[i] = row(np, order, alphas[i:i + depth], sigmas[i:i + depth], alpha[i + 1], sigma[i + 1])
    return Tabled(jnp.zeros((depth, *x.shape), x.dtype), jnp.ones((depth,), dtype), jnp.ones((depth,), dtype),
                  jnp.asarray(_split(rows, dtype)), jnp.asarray(orders, jnp.int32), jnp.zeros((), jnp.int32))


def _timed_weights(state: Tabled, row: Rows, depth: int, alpha_t: jax.Array, sigma_t: jax.Array
                   ) -> jax.Array:
    """`state`'s step's weights as the walk forms them, for their derivative in its times (`_weighted`'s
    `timed`): the weights `row` forms at the step's order from the rates its history read and its
    target's (`Tabled`), in the table's dtype, one branch an order up to `depth` (`lax.switch`, so no order
    the step does not take enters its derivative), their value none of the step's, which the table's is
    (train 1505's F1: a walk over a traced grid, `sample`'s `initial=`, differentiated in its target time read
    the table's zero). Under no derivative they are none of the walk's program."""
    weights = lax.switch(state.order() - 1,
                         [functools.partial(row, jnp, order) for order in range(1, depth + 1)],
                         state.alphas, state.sigmas, alpha_t, sigma_t)
    return weights.astype(state.rows.dtype)


def _tapered_orders(order: int, steps: int, lower_order_final: bool, euler_at_final: bool) -> list[int]:
    """The order a Diffusers multistep DPM-Solver takes at each of a walk's `steps`: it grows with the
    history up to `order`; the last step is first order under `euler_at_final`, and in a walk under 15
    steps `lower_order_final` makes the last step first order and caps the one before it at second."""
    short = lower_order_final and steps < 15
    orders = [min(order, taken + 1) for taken in range(steps)]
    if steps and (euler_at_final or short):
        orders[-1] = 1
    if short and steps > 1:
        orders[-2] = min(orders[-2], 2)
    return orders
