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
from jax.typing import ArrayLike
from typing_extensions import TypeVar

from dew.diffusion.process import Process
from dew.diffusion.schedules import GeneralizedNoiseScheduler
from dew.nn.aligned import Powers, aligned_sum
from dew.nn.derivatives import straight_through
from dew.nn.kernels.generation import linear_map, numerics
from dew.nn.precision import at_least_fp32, summed_once
from dew.nn.programs import on_host
from dew.nn.sharding import broadcast_axes, placed_like, varying

# tests/test_samplers.py checks the Diffusers-named solvers' trajectories and
# trajectory gradients against fixtures recorded by tools/diffusers_reference.py.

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


class Stateless:
    """One-step solver with no state to carry through the walk."""

    def init(self, x, times, process, *, key) -> tuple[()]:
        return ()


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


def holds(test: Callable[..., ArrayLike], *arrays: jax.Array | np.ndarray) -> bool:
    """Whether `test(xp, *arrays)` holds, `xp` the array module it reads them in: NumPy on the host where
    this process holds each whole (compared with jax.numpy, each comparison compiled a program of its own);
    jax.numpy where one is laid across processes, its truth reduced on the devices, which every process
    holding a part computes in step, and no process enters any agreement for a grid it holds alone."""
    if any(isinstance(array, jax.Array) and not array.is_fully_addressable for array in arrays):
        return bool(test(jnp, *arrays))
    return bool(test(np, *(np.asarray(array) for array in arrays)))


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
    if source and holds(lambda xp, alpha: (alpha[:-1] == 0).any(), alpha):
        raise ValueError("alpha=0 source has no finite update: " + reason)
    if target and holds(lambda xp, sigma: (sigma[1:] == 0).any(), sigma):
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
    64, 16 and 12 times 2^-126, about -0.4 2^-126 of the history's difference), and one in
    or past the format's top binade is finite, its product with a term the range holds formed in range (a
    variance-exploding grid from 2^97 to 2^126 weighs a zero difference by about -2^141, which cast whole
    is -inf and times zero NaN)."""
    format_ = np.finfo(dtype)
    tiny = (weights != 0) & (np.abs(weights) < 2.0 ** (float(format_.minexp) + float(format_.nmant) + 2))
    apart = tiny | (np.abs(weights) >= 2.0 ** (float(format_.maxexp) - 1))
    _, exponent = np.frexp(np.where(apart, weights, 1.0))
    powers = np.where(apart, exponent - 1, 0)
    scaled = np.ldexp(weights, -powers)
    high = scaled.astype(dtype)
    return np.stack([high, (scaled - high.astype(np.float64)).astype(dtype), powers.astype(dtype)], axis=-1)


def _accurate() -> bool:
    """Whether the step being traced takes the run's accurate forms (`numerics`), read once a step, in its
    primal (`_weighted`, `_moved`, `_apart`): its pullback and its parts take the form it was traced in,
    wherever its transpose is traced."""
    return numerics().forms == "accurate"


def _added(terms: Sequence[Sequence[jax.Array]], powers: Powers, axis: tuple[int, ...] | None = None,
           pooled: tuple[str, ...] = (), *, accurate: bool) -> jax.Array:
    """The sum of `terms`, each its factors' product under its power of two (`powers`), summed over `axis`
    (kept) and the manual axes `pooled` too, in float32 or wider, as a solved step weighs its terms:
    `accurate` (the run's accurate forms), `aligned.aligned_sum`'s compensated form (exact products, every
    rounding carried apart, range-safe). Else (the fast forms, the default), each term's weight, its first
    factor, scaled by its power in the float (past its range the float's, as a reference's rounded weight
    is): a step's sum in one fused elementwise pass, each product's and addition's rounding carried and added
    back once (`summed_once`, Dot2), which the references' float32 walks are on par with and a plain sum is
    not (1.5-1.75x their error, row 17519), its ALU work free at a step's memory-bound speed (BIBLE 6); a
    pullback's sum over a broadcast's axes and the pooled ones the backend's own."""
    if accurate:
        return aligned_sum(terms, axis=axis, pooled=pooled, powers=powers, compensated=True)
    dtype = at_least_fp32(jnp.result_type(*(factor for factors in terms for factor in factors)))

    def weighed(index: int, factors: Sequence[jax.Array]) -> list[jax.Array]:
        weight, *rest = (jnp.asarray(factor, dtype) for factor in factors)
        power = None if powers is None else powers[index]
        return [weight if power is None else jnp.ldexp(weight, power), *rest]

    parts = [weighed(index, factors) for index, factors in enumerate(terms)]
    if axis is None and not pooled:
        shape = jnp.broadcast_shapes(*(jnp.shape(factor) for factors in parts for factor in factors))
        return summed_once([jnp.zeros(shape, dtype), *(factors[0] for factors in parts if len(factors) == 1)],
                           [(factors[0], functools.reduce(jnp.multiply, factors[1:]))
                            for factors in parts if len(factors) > 1])
    total = functools.reduce(jnp.add, [functools.reduce(jnp.multiply, factors) for factors in parts])
    total = total if axis is None else jnp.sum(total, axis=axis, keepdims=True)
    return lax.psum(total, pooled) if pooled else total


def _summed(row: jax.Array, operands: Sequence[Sequence[jax.Array]],
            residuals: Sequence[tuple[int, jax.Array]] = (), *, accurate: bool) -> jax.Array:
    """Sum the products under each split weight's exponent. Only the primal carries residuals
    from the shifted differences. A column of weight zero ignores even an overflowing operand."""
    terms: list[tuple[jax.Array, jax.Array]] = []
    powers: list[jax.Array] = []

    def weighed(index, part, weights):
        held = jnp.where(row[index, 0] == 0, jnp.zeros_like(part), part)
        terms.extend((weight, held) for weight in weights)
        powers.extend([row[index, 2].astype(jnp.int32)] * len(weights))

    for index, parts in enumerate(operands):
        for sign, part in zip((1, -1), parts, strict=False):
            weighed(index, part, (sign * row[index, 0], sign * row[index, 1]))
    for index, residual in residuals:
        weighed(index, residual, (row[index, 0],))
    return _added(terms, powers, accurate=accurate)


def _sum(row: jax.Array, terms: Sequence[jax.Array | None], residuals: Sequence[tuple[int, jax.Array]] = (),
         *, accurate: bool) -> jax.Array:
    return _summed(row, [() if term is None else (term,) for term in terms], residuals, accurate=accurate)


def _sum_pulled(row: jax.Array, cotangent: jax.Array, *, types, accurate: bool):
    """Transpose each weighted operand back to its own (possibly broadcast or sharded) shape, in the form
    its step was traced in (`accurate`)."""
    def pulled(index, sign, like):
        spread = _spread_to(cotangent, (sign * row[index, 0], sign * row[index, 1]), like,
                            row[index, 2].astype(jnp.int32), accurate=accurate)
        return jnp.where(row[index, 0] == 0, jnp.zeros_like(spread), spread)

    return tuple(tuple(pulled(i, sign, like) for sign, like in zip((1, -1), parts, strict=False))
                 for i, parts in enumerate(types))


def _spread_to(cotangent: jax.Array, weights: Sequence[jax.Array], like: jax.ShapeDtypeStruct,
               power: jax.Array | None = None, *, accurate: bool) -> jax.Array:
    """`weights`, each times `cotangent` (under `power` where given), summed to the type `like` over the axes
    a term of it was broadcast across and the manual axes the cotangent varies over and it does not, as one
    sum (`_added`), placed as `like` is."""
    axes = broadcast_axes(like.shape, cotangent.shape)
    # Pooled over the manual axes its products vary over, a weight's or its power's among them, and the
    # operand does not (one weight a device over a replicated cotangent pools them too).
    pooled = varying(cotangent, *weights, *(() if power is None else (power,))) - varying(jax.typeof(like))
    powers = None if power is None else [power] * len(weights)
    summed = _added([(weight, cotangent) for weight in weights], powers, axes or None, tuple(sorted(pooled)),
                    accurate=accurate)
    return placed_like(summed.reshape(like.shape).astype(like.dtype), like)


class Moved(NamedTuple):
    """A shifted difference x - shift m (`_moved`) as `_weighted` weighs it beside its partner m: `whole` as
    the walk takes it, rounded, and `low`, what its product's and its difference's rounding dropped
    (`two_product`, `two_sum`), weighed beside it, so a
    shift that rounds x away keeps it (2^-26 less 1 is -1 and 2^-26); both zero where the
    difference is past the float's range though x and m are not (`over`, `finite`), there taken unshifted, a
    x + b m, x weighed by the difference's weight and m by its own unshifted weight (`_shifted`'s b) where its
    row shifted them (`shift`, its column): `x`, the column of m among the step's terms (`partner`) and of b
    in its row (`kept`). The fast forms recover no range: none is over and each is read finite there."""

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
    step taken whole is (a step's two outputs at the float's extremes). The fast forms recover no range: none
    is over and each is read finite there, `whole` the difference as formed."""

    whole: jax.Array
    a: jax.Array
    b: jax.Array
    over: jax.Array
    finite: jax.Array

    def flushed(self, weight: jax.Array) -> jax.Array:
        return (self.whole == 0) & (self.a != self.b) & self.finite & (weight[0] != 0)


Term = jax.Array | Moved | Apart | None
"""A term a solved step weighs (`_weighted`)."""


def _apart(a, b) -> Apart:
    """a - b as `_weighted` weighs it (`Apart`), its range recovered under the run's accurate forms alone."""
    whole = a - b
    if not _accurate():
        return Apart(whole, a, b, jnp.zeros((), bool), jnp.ones((), bool))
    finite = jnp.isfinite(a) & jnp.isfinite(b)
    over = ~jnp.isfinite(whole) & finite
    return Apart(jnp.where(over, jnp.zeros_like(whole), whole), a, b, over, finite)


def _typed(term: jax.Array) -> jax.ShapeDtypeStruct:
    """`term`'s type, as its cotangent takes it (`_sum_pulled`): its shape, dtype and placement, and
    the manual axes it varies over."""
    aval = jax.typeof(term)
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=aval.sharding, manual_axis_type=aval.mat)


def _weighted(row: jax.Array, terms: Sequence[Term], timed: jax.Array | None = None) -> jax.Array:
    """The sum of `terms` each weighed by its entry of `row` (`_sum`): one step of a solver whose weights
    are solved before the walk (`_solved_levels`). A shifted difference (`Moved`, its rounding beside it)
    and a history's (`Apart`) are weighed whole, and where one is past the float's range, or the step taken
    so is, though their operands are finite, the step is taken plain: each shifted one
    unshifted, a x + b m (`Moved`), each history's difference apart, w a - w b, where it alone is past the
    float's range, and whole where it is not; the weights a walk without them takes, so no step that walk
    takes finite overflows or loses x for them.
    `timed`, where given, is the row's weights as the walk forms them from its times (`_timed_weights`):
    the step's derivatives in them are theirs, at every order."""
    accurate = _accurate()
    # Its derivatives the step's on its operands as the row weighs them, each shifted difference unshifted (a
    # difference's tangent formed before it is weighed passes the float's range where the step's does not:
    # x = m = 1, their tangents 2^127 and -2^127) and each history's difference as its two
    # operands; and, where the row moves with the walk's times (`timed`), in them. Its pullback sums in the
    # form the step was traced in, wherever its transpose is traced (`accurate`).
    # The row's weights of the terms alone, its further columns (a shift, a kept weight) none of them.
    partnered = _partnered(row, terms)
    operands = tuple((term.a, term.b) if isinstance(term, Apart) else
                     (term.x,) if isinstance(term, Moved) else () if term is None else (term,)
                     for term in terms)
    pulled = functools.partial(_sum_pulled, types=jax.tree.map(_typed, operands), accurate=accurate)
    formed = linear_map(functools.partial(_summed, accurate=accurate), pulled, partnered, operands)
    if timed is not None:
        moving = _partnered(row, terms, timed)
        # The weights as the walk forms them from its times, in a term of no value: its derivatives at every
        # order JAX's own, the step's in the times their tangents under its operands, and a gradient in the
        # operands moving with the times by them.
        formed = formed + _moved_by(moving - lax.stop_gradient(moving), operands)
    # Each shifted difference's rounding weighed beside it, among the weights' residuals (`Moved.low`).
    total = _sum(row, [term.whole if isinstance(term, (Moved, Apart)) else term for term in terms],
                 [(index, term.low) for index, term in enumerate(terms) if isinstance(term, Moved)],
                 accurate=accurate)
    if not accurate:
        # The fast forms (the default): the step's one compensated sum (`_added`), no range recovered.
        return straight_through(formed, total)
    # Every product is formed exact from its factors' bits (`_sum`), so none flushes; a history's difference
    # the walk formed that flushed, a subnormal a device flushes to zero, is weighed apart (-0.11 times
    # -4 2^-126, a DEIS step's).
    repair = ~jnp.isfinite(total)
    finite = jnp.ones((), bool)
    for index, term in enumerate(terms):
        if isinstance(term, (Moved, Apart)):
            active = row[index, 0] != 0
            repair |= (term.over & active) | (term.flushed(row[index]) if isinstance(term, Apart) else False)
            finite &= term.finite | ~active
    repair &= finite

    def recovered():
        return jnp.where(repair, _expanded(row, partnered, terms), total)

    # With a local step, no sum is taken twice merely to discard the expanded value. A global
    # predicate on a distributed latent would introduce a collective on every solver step.
    mesh = jax.sharding.get_abstract_mesh()
    local = mesh.size <= 1 and jax.typeof(total).sharding.mesh.size <= 1
    stepped = jax.lax.cond(jnp.any(repair), recovered, lambda: total) if local else recovered()
    return straight_through(formed, stepped)


def _moved_by(weights: jax.Array, operands: Sequence[Sequence[jax.Array]]) -> jax.Array:
    """Each weight's motion times its operand (a history's second part negated). Even a zero weight
    may move at an empty interval; a nonfinite operand contributes no time derivative."""
    return functools.reduce(jnp.add, [sign * weights[i] * jnp.where(jnp.isfinite(lax.stop_gradient(part)),
                                                                    part, 0).astype(weights.dtype)
                                      for i, terms in enumerate(operands)
                                      for sign, part in zip((1, -1), terms, strict=False)])


def _expanded(row: jax.Array, partnered: jax.Array, terms: Sequence[Term]) -> jax.Array:
    """The range-recovery form: moved samples unshifted, only overflowing or flushed histories apart."""
    plain_row, plain, apart, weights = partnered, [], [], []
    for index, term in enumerate(terms):
        if isinstance(term, Moved):
            # Unshifted where its row shifted (its partner's weight `_partnered`'s).
            plain.append(jnp.where(term.shifted(row), term.x, term.whole))
        elif isinstance(term, Apart):
            # Apart where it alone is past the float's range, or the difference itself flushed; a finite
            # difference whole elsewhere (a shifted term's overflow expands no difference that does
            # not).
            expanded = term.over | term.flushed(row[index])
            plain.append(jnp.where(expanded, term.a, term.whole))
            apart.append(jnp.where(expanded, term.b, jnp.zeros_like(term.b)))
            weights.append(row[index].at[:2].multiply(-1))
        else:
            plain.append(term)
    if apart:
        plain_row = jnp.concatenate([plain_row, jnp.stack(weights)])
    return _sum(plain_row, [*plain, *apart], accurate=True)


def _partnered(row: jax.Array, terms: Sequence[Term], weights: jax.Array | None = None) -> jax.Array:
    """`weights`' (`row`'s, where given none) of `terms`, each shifted difference's partner (`Moved.partner`)
    at its weight in the step taken unshifted, a x + b m: b (`Moved.kept`) where `row` shifted them, its own
    where it did not. Built once a step, for its plain form and its derivatives alike (`_weighted`)."""
    weights = row if weights is None else weights
    weighed = weights[:len(terms)]
    for term in terms:
        if isinstance(term, Moved):
            weighed = weighed.at[term.partner].set(jnp.where(term.shifted(row), weights[term.kept],
                                                             weights[term.partner]))
    return weighed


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
    """x - shift output (`_shifted`; `shift` its row's column) as `_weighted` weighs it, beside `output` as
    the step's term `partner`, whose unshifted weight is the row's column `kept`: taken whole, as the walk
    takes it, the difference of x and the shift's high part times output rounded once, what that rounding
    left carried beside it (`_added`: under the accurate forms `aligned.aligned_sum`'s compensated form, exact
    products, range-safe; under the fast ones its Dot2, in range), so a shift that rounds x away keeps it
    (2^-26 less 1 is -1 and 2^-26); under the accurate forms, unshifted where the whole is past the
    float's range though x and output are not (2^127 less -2^127 is past float32's, while the step itself
    need not be), or where a difference of unequal values reads as zero, a subnormal a device flushes."""
    weight = row[shift]
    power = weight[2].astype(jnp.int32)
    terms, powers = [(x,), (-weight[0], output)], [None, power]
    if not _accurate():
        # The fast forms: the difference and its rounding (`_added`'s Dot2), no range recovered.
        whole = _added(terms, powers, accurate=False)
        low = _added([*terms, (-whole,)], [*powers, None], accurate=False)
        return Moved(whole, low, x, jnp.zeros((), bool), jnp.ones((), bool), shift, partner, kept)
    whole = _added(terms, powers, accurate=True)
    low = aligned_sum([*terms, (-whole,)], powers=[*powers, None], compensated=True)
    moving = aligned_sum([(weight[0], output)], powers=[power], compensated=True)
    finite = jnp.isfinite(x) & jnp.isfinite(output)
    over = (~jnp.isfinite(whole) | ~jnp.isfinite(low) | ((whole == 0) & (x != moving))) & finite
    held = ~over & jnp.isfinite(low)
    return Moved(jnp.where(over, jnp.zeros_like(whole), whole), jnp.where(held, low, jnp.zeros_like(low)), x,
                 over, finite, shift, partner, kept)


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
    float64 (ledger 2063); a grid of one point's none."""
    dtype = at_least_fp32(x.dtype)
    orders_at = np.asarray(orders, np.int32)
    rows = np.empty((len(orders), columns), np.float64)
    if len(orders):
        def histories(rates):
            padded = np.pad(rates[:-1], (depth - 1, 0), constant_values=1)
            return np.lib.stride_tricks.sliding_window_view(padded, depth).T

        alphas, sigmas = histories(alpha), histories(sigma)
        with np.errstate(divide="ignore", invalid="ignore"):
            for order in np.unique(orders_at):
                at = np.flatnonzero(orders_at == order)
                rows[at] = row(np, int(order), alphas[:, at], sigmas[:, at], alpha[at + 1], sigma[at + 1]).T
    return Tabled(jnp.zeros((depth, *x.shape), x.dtype), jnp.ones((depth,), dtype), jnp.ones((depth,), dtype),
                  jnp.asarray(_split(rows, dtype)), jnp.asarray(orders_at), jnp.zeros((), jnp.int32))


def _timed_weights(state: Tabled, row: Rows, depth: int, alpha_t: jax.Array, sigma_t: jax.Array
                   ) -> jax.Array:
    """`state`'s step's weights as the walk forms them, for their derivative in its times (`_weighted`'s
    `timed`): the weights `row` forms at the step's order from the rates its history read and its
    target's (`Tabled`), in the table's dtype, one branch an order up to `depth` (`lax.switch`, so no order
    the step does not take enters its derivative), their value none of the step's, which the table's is
    (a walk over a traced grid, `sample`'s `initial=`, differentiated in its target time would read the
    table's zero). Under no derivative they are none of the walk's program."""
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
