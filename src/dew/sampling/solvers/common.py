"""The solver step contract, endpoint checks and history arithmetic shared by concrete solvers."""

from __future__ import annotations

import functools
import math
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
from dew.nn.derivatives import Protected, contracted, declared_tangent, straight_through
from dew.nn.float_bits import float_bits
from dew.nn.kernels.generation import linear_map
from dew.nn.precision import at_least_fp32, ordered_two_sum, power2, summed_once, two_product
from dew.nn.programs import on_host
from dew.nn.sharding import broadcast_axes, excess_axes, explicit_placement, summed_like, unbroadcast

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
    or past the format's top binade is finite, its product with a term the range holds formed in range (a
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


def _scaled(weight: jax.Array, term: jax.Array, lift: jax.typing.ArrayLike = 0
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A row's `weight` (`_split`'s triple) and `term` as `_sum` multiplies them: the weight's power of two
    `2^e` split between them (`_taken`), `term` taking as much of it as keeps it a normal value whose
    product with the pair stays finite, the pair the rest less `lift`, the power of two the sum of the
    products takes once it is formed (`_lift`), so neither factor nor their product leaves the range where
    the weighed term does not: a weight below the normals times a term of the normals' size (1.5 2^-126
    times 0.75 is 1.125 2^-126, where 0.75 2^-126 alone flushes; train 1461's review), a term near the
    float's largest under a weight below one. Returns the pair's two parts and the term, each scaled by an
    exact power of two."""
    power, taken = _taken(weight, term)
    rest = power - taken - lift
    return power2(weight[0], rest), power2(weight[1], rest), power2(term, taken)


def _taken(weight: jax.Array, term: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A row's `weight`'s power of two `e` (`_split`'s triple) and how much of it `term` takes (`_scaled`):
    as much as keeps `term` a normal value whose product with a pair under 2 stays finite, all of it where
    the pair holds the weight whole (`e` zero) or `term` is zero."""
    format_ = jnp.finfo(term.dtype)
    power = weight[2].astype(jnp.int32)
    _, binade = jnp.frexp(term)
    # term 2^k is normal where its binade plus k reaches the least normal's, and times the pair (under 2)
    # finite where it stays a binade under the largest's.
    least = int(format_.minexp) + 1 - binade
    most = int(format_.maxexp) - 1 - binade
    return power, jnp.where((term == 0) | (power == 0), power, jnp.clip(power, least, most))


def _lift(weighed: Sequence[tuple[jax.Array, jax.Array]]) -> jax.Array:
    """The power of two the products of `weighed` (each a weight's triple and its term) whose weight's power
    passes what their term takes (`_taken`) are summed under and their sum then takes (`_scaled`'s
    `lift`): the most any is left past it, none where none is, so each such pair stays under 2 and no
    product passes the float's range where their sum does not (review of train 1490's P-F1:
    (1 + 2^-24 + 2^-46) 2^127 times 2 - 2^-22, the pair's high part times the term infinite where the whole
    product is the float's largest)."""
    return functools.reduce(jnp.maximum, [jnp.maximum(power - taken, 0)
                                          for power, taken in (_taken(*pair) for pair in weighed)])


class Moved(NamedTuple):
    """A shifted difference x - shift m (`_moved`) as `_weighted` weighs it beside its partner m: `whole` as
    the walk takes it, rounded, and `low`, what its product's and its difference's rounding dropped
    (`two_product`, `two_sum`), weighed beside it, so a
    shift that rounds x away keeps it (2^-26 less 1 is -1 and 2^-26: train 1389's P0); both zero where the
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


def _sum(row: jax.Array, terms: Sequence[jax.Array],
         residuals: Sequence[tuple[int, jax.Array]] = ()) -> jax.Array:
    """The sum of `terms` each weighed by its entry of `row` (`[columns, 3]`, each weight as the triple
    `_split` makes), compensated (`summed_once`, Dot2): each rounded weight's product and each sum's rounding
    carried and added once, with the weights' residuals' products and `residuals`, what some terms' own
    rounding dropped, each beside its term's column. A term the row weighs by zero is not read, so an operand
    the step does not take (an unused conversion's overflow, a history slot not yet filled) adds nothing, not
    its zero product's NaN. A plain float32 sum rounds each term onto the grid of the largest so far, where a
    shifted difference's rounding is lost (`unipc.default`, m's weight several times x's: its third step erred
    1.498 times the reference's from float64 summed plainly, 1.434 compensated, pooled over its 40 seeds).
    A map linear in the terms (`linear_map`): its tangent the same sum of the tangents, each product scaled by
    the tangents' own binades, and its transpose each term's weight times the cotangent (`_times`), so no
    derivative is formed under a scale its primal's terms chose (review of train 1490's P-F1), each term's
    cotangent summed back to its own shape and dtype where the sum broadcast it (`sharding.summed_like`: a
    clean prediction of one pixel beside a sample of two; train 1505's F2).
    Its derivative in `row` is the sum's of the terms each weighed by the row's tangent: a tabled step's
    in its grid's times (`_timed_weights`)."""
    columns = tuple(index for index, _ in residuals)
    moving = (tuple(terms), tuple(residual for _, residual in residuals))
    return linear_map(functools.partial(_summed, columns=columns),
                      functools.partial(_sum_pulled, types=jax.tree.map(_typed, moving), columns=columns),
                      row, moving)


def _typed(term: jax.Array) -> jax.ShapeDtypeStruct:
    """`term`'s type, as its cotangent takes it (`sharding.summed_like`): its shape, dtype and placement, and
    the manual axes it varies over."""
    aval = jax.typeof(term)
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=aval.sharding, manual_axis_type=aval.mat)


def _summed(row: jax.Array, moving: tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]], *,
            columns: tuple[int, ...]) -> jax.Array:
    """`_sum`'s value of its terms and its residuals (`moving`), each residual beside its column of
    `columns`. The products whose weight's power passes what their term takes (`_lift`) summed under the
    most any leaves, that power restored on their sum, which joins the others' as one value, each other
    product at its own scale, so a small one beside lifted ones that cancel keeps its digits; where that sum
    passes the float's range, every product summed under the lift and a power of two past their count (no
    partial sum of them past the range) and that power restored once they have cancelled (2^127 times 2
    beside 2^126 times -3 is 2^126, review of train 1490's P-F1; three of 2^127 under weights of 1, 1 and
    -1 sum to 2^127, where the first two summed passed the range, train 1519's P-F6)."""
    terms, residuals = moving
    weighed = [(row[index], jnp.where(row[index, 0] == 0, jnp.zeros_like(term), term))
               for index, term in enumerate(terms)]
    kept = [(row[index], jnp.where(row[index, 0] == 0, jnp.zeros_like(residual), residual))
            for index, residual in zip(columns, residuals, strict=True)]
    lift = _lift([*weighed, *kept])
    lifted_small, lifted = _products(weighed, kept, lift, lifted=True)
    small, products = _products(weighed, kept, 0, lifted=False)
    held = summed_once([lifted_small], lifted)
    apart = summed_once([small, power2(held, lift)], products)
    # Each other product formed under the lift too before any is summed: summed at their own scale first,
    # two of 2^127 under weights of one pass the range beside -2^128 times one that cancels them (train
    # 1505's F5); and each under a power past their count, so no partial sum passes it (train 1519's P-F6).
    under = lift + (2 * (len(weighed) + len(kept))).bit_length()
    raised_small, raised = _products(weighed, kept, under, lifted=True)
    lowered_small, lowered = _products(weighed, kept, under, lifted=False)
    together = power2(summed_once([raised_small, lowered_small], [*raised, *lowered]), under)
    return jnp.where(jnp.isfinite(apart), apart, together)


def _sum_pulled(row: jax.Array, cotangent: jax.Array, *, types: tuple[tuple[jax.ShapeDtypeStruct, ...], ...],
                columns: tuple[int, ...]) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """`_sum`'s transpose: each of its terms' weight times `cotangent` (`_times`), each residual's its
    column's weight's high part's, none where the row weighs its column by zero; each summed back to its
    term's type (`types`, `_typed`) where the sum broadcast the term."""
    def pulled(weight: jax.Array, like: jax.ShapeDtypeStruct) -> jax.Array:
        weighed = jnp.where(weight[0] == 0, jnp.zeros_like(cotangent), _times(weight, cotangent))
        return summed_like(weighed, like).astype(like.dtype)

    terms, residuals = types
    return (tuple(pulled(row[index], like) for index, like in enumerate(terms)),
            tuple(pulled(row[index].at[1].set(0), like)
                  for index, like in zip(columns, residuals, strict=True)))


def _times(weight: jax.Array, value: jax.Array) -> jax.Array:
    """`weight` (`_split`'s triple) times `value`: its pair's two parts' products summed under the power the
    pair is left past what `value` takes (`_lift`), that power restored after."""
    lift = _lift([(weight, value)])
    high, low, held = _scaled(weight, value, lift)
    return power2(high * held + low * held, lift)


def _products(weighed: Sequence[tuple[jax.Array, jax.Array]], kept: Sequence[tuple[jax.Array, jax.Array]],
              scale: jax.typing.ArrayLike, *, lifted: bool
              ) -> tuple[jax.Array, list[tuple[jax.Array, jax.Array]]]:
    """`_sum`'s products of one group, each of the other's terms read as zero, formed under the power of two
    `scale` (`_scaled`'s `lift`): with `lifted`, those whose weight's power passes what their term takes
    (`_taken`); else the rest. Returns their low parts' and `kept`'s residual products summed plainly, and
    each high part with its term, as `summed_once` takes them."""
    def own(weight: jax.Array, term: jax.Array) -> jax.Array:
        power, taken = _taken(weight, term)
        return jnp.where((power - taken > 0) == lifted, term, jnp.zeros_like(term))

    scaled = [_scaled(weight, own(weight, term), scale) for weight, term in weighed]
    small = scaled[0][1] * scaled[0][2]
    for _, low, term in scaled[1:]:
        small = small + low * term
    for weight, residual in kept:
        high, _, held = _scaled(weight, own(weight, residual), scale)
        small = small + high * held
    return small, [(high, term) for high, _, term in scaled]


def _weighted(row: jax.Array, terms: Sequence[Term], timed: jax.Array | None = None) -> jax.Array:
    """The sum of `terms` each weighed by its entry of `row` (`_sum`): one step of a solver whose weights
    are solved before the walk (`_solved_levels`). A shifted difference (`Moved`, its rounding beside it)
    and a history's (`Apart`) are weighed whole, and where one is past the float's range, or the step taken
    so is, though their operands are finite, the step is taken plain: each shifted one
    unshifted, a x + b m (`Moved`), each history's difference apart, w a - w b, where it alone is past the
    float's range, and whole where it is not; the weights a walk without them takes, so no step that walk
    takes finite overflows or loses x for them (train 1362's P-F2, 1373's F1, 1379's P-F1, 1389's P0s).
    `timed`, where given, is the row's weights as the walk forms them from its times (`_timed_weights`):
    the step's derivatives in them are theirs, at every order (`_linear`)."""
    # Each shifted difference's rounding weighed beside it, among the weights' residuals (`Moved.low`).
    total = _sum(row, [term if isinstance(term, jax.Array) else term.whole for term in terms],
                 [(index, term.low) for index, term in enumerate(terms) if isinstance(term, Moved)])
    # The terms the row weighs: a history slot it weighs by zero is none of the step's (`_sum`).
    special = [(term, row[index, 0] != 0) for index, term in enumerate(terms)
               if not isinstance(term, jax.Array)]
    # The row's weights of the terms alone, its further columns (a shift, a kept weight) none of them.
    # Taken so too where a weighed product of the step taken whole reads as zero, a subnormal a device
    # flushes, that the plain step does not form (`_flushed`): a shifted difference's, or its partner's under
    # its shifted weight (0.5 times 1.5 2^-126, where the plain step weighs 2^-124 by 2 and 1.5 2^-126 by -1;
    # train 1452's P0), or a history difference's, then weighed apart (-0.11 times -4 2^-126, a DEIS step's,
    # whose operands its weight keeps normal; its review).
    partnered = _partnered(row, terms)
    plain_row, plain, apart, weights = partnered, [], [], []
    flushed = jnp.zeros(jnp.shape(total), bool)
    for index, term in enumerate(terms):
        if isinstance(term, Moved):
            # Unshifted where its row shifted (its partner's weight `_partnered`'s).
            plain.append(jnp.where(term.shifted(row), term.x, term.whole))
            flushed = flushed | _flushed(row, index, term.whole)
            if isinstance(partner := terms[term.partner], jax.Array):
                flushed = flushed | _flushed(row, term.partner, partner)
        elif isinstance(term, Apart):
            # Apart where it alone is past the float's range, or its weighed difference flushes, or the
            # difference itself does; a finite difference whole elsewhere (train 1389's P0: a shifted term's
            # overflow expands no difference that does not).
            vanished = (term.whole == 0) & (term.a != term.b) & term.finite & (row[index, 0] != 0)
            lost = _flushed(row, index, term.whole) | vanished
            flushed = flushed | lost
            expanded = term.over | lost
            plain.append(jnp.where(expanded, term.a, term.whole))
            apart.append(jnp.where(expanded, term.b, jnp.zeros_like(term.b)))
            weights.append(row[index].at[:2].multiply(-1))
        else:
            plain.append(term)
    if apart:
        plain_row = jnp.concatenate([plain_row, jnp.stack(weights)])
    over = functools.reduce(jnp.logical_or, [term.over & active for term, active in special],
                            jnp.zeros((), bool))
    finite = functools.reduce(jnp.logical_and, [term.finite | ~active for term, active in special],
                              jnp.ones((), bool))
    stepped = jnp.where((over | flushed | ~jnp.isfinite(total)) & finite, _sum(plain_row, [*plain, *apart]),
                        total)
    # Its derivatives the step's on its operands as the row weighs them, each shifted difference unshifted (a
    # difference's tangent formed before it is weighed passes the float's range where the step's does not:
    # x = m = 1, their tangents 2^127 and -2^127; train 1430's P0) and each history's difference as its two
    # operands; and, where the row moves with the walk's times (`timed`), in them (`_linear`).
    rows, operands, moving = _unshifted(partnered, row, terms, timed)
    return straight_through(_formed(rows, operands) if moving is None else _linear(rows, moving, operands),
                            stepped)


def _formed(row: jax.Array, operands: Sequence[tuple[jax.Array, ...]]) -> jax.Array:
    """The step's linear form in its `operands` (`_unshifted`'s), each column's weighed by its entry of `row`
    (`_sum`), a history's difference (two operands) by a map of its own (`_weighed_apart`) under a unit
    weight, which cancels its two before it weighs them: their tangents of 2^127 cancel beside a least
    normal's (train 1519's P-F3 review)."""
    read, weights = [], row
    for index, operand in enumerate(operands):
        if len(operand) == 2:
            read.append(_weighed_apart(row[index], *operand))
            weights = weights.at[index].set(jnp.zeros_like(row[index]).at[0].set(1))
        else:
            read.append(operand[0])
    return _sum(weights, read)


Operands = tuple[tuple[jax.Array, ...], ...]
"""A tabled step's operands as its linear form reads them (`_unshifted`): each column's one term, or a
history's difference's two."""

Types = tuple[tuple[jax.ShapeDtypeStruct, ...], ...]
"""A tabled step's operands' types (`_types`), as their cotangents take them."""


def _linear_value(row: jax.Array, timed: jax.Array, operands: Operands) -> jax.Array:
    """`_formed`, its row's weights the walk forms from its times as `timed` (`_timed_weights`), which its
    derivatives read (`_linear_tangent`)."""
    del timed
    return _formed(row, operands)


def _linear_tangent(primals, tangents):
    """`_linear`'s tangent, the product's: its operands' directions under the row (`_in_operands`, `_linear`
    itself, transposed by `_transposed`), so its derivative in the times is the walk's weights' tangents
    under those directions, the derivative in the times of a gradient in the operands too; beside them, the
    weights' tangents under the operands (`_moved_by`), whose derivative in the operands is the other
    order's. No term of no value multiplies a direction a column weighs by zero (train 1519's P-F3 and its
    review: the terms held under the weights' tangents read a mixed derivative of zero; a zero factor beside
    an unused infinite direction read NaN)."""
    row, timed, operands = primals
    _, moved, directions = tangents
    weights, flat = _flat(moved, operands)
    value = _linear(row, timed, operands)
    formed = _in_operands(row, timed, directions, _types(operands), value)
    return value, formed + _moved_by(weights, flat).astype(formed.dtype)


_linear = contracted("test_a_tabled_steps_linear_form_holds_every_order")(
    declared_tangent(Protected(), _linear_value, _linear_tangent))
"""A tabled step's linear form in its operands (`_formed`) with its weights' derivative in the walk's times
(`timed`): one rule its derivatives at every order follow (`_linear_tangent`)."""


def _types(operands: Operands) -> Types:
    """Each of `operands`' types (`_typed`), as their cotangents take them (`_transposed`)."""
    return tuple(tuple(_typed(part) for part in operand) for operand in operands)


def _in_operands(row: jax.Array, timed: jax.Array, directions: Operands,
                 types: Types, value: jax.Array) -> jax.Array:
    """`_linear` at `directions`, its operands' (of `types`), as a map linear in them (`linear_map`) whose
    transpose is `_transposed`: a cotangent weighed by the weights the step's are, their derivatives in the
    walk's times the step's own, so a gradient in the operands moves with the times as the step does (train
    1529's P-F1: transposed as `_formed` is, by the table's weights alone, a gradient in the sample moved with
    no time). Of `value`'s type, `_linear`'s at the operands."""
    return linear_map(_linear_at, functools.partial(_transposed_at, types=types), (row, timed), directions,
                      out_aval=jax.typeof(value))


def _in_cotangent(row: jax.Array, timed: jax.Array, along: jax.Array,
                  types: Types, value: Operands) -> Operands:
    """`_transposed` at `along`, its cotangent's direction, as a map linear in it whose transpose is `_linear`
    (`_in_operands` transposed): of `value`'s types, `_transposed`'s at the cotangent."""
    return linear_map(functools.partial(_transposed_at, types=types), _linear_at, (row, timed), along,
                      out_aval=jax.tree.map(jax.typeof, value))


def _linear_at(weights: tuple[jax.Array, jax.Array], directions: Operands) -> jax.Array:
    """`_linear` at `directions` under `weights`, its row and their times' form (`_in_operands`)."""
    return _linear(*weights, directions)


def _transposed_at(weights: tuple[jax.Array, jax.Array], cotangent: jax.Array, *,
                   types: Types) -> Operands:
    """`_transposed` at `cotangent` under `weights`, its row and their times' form (`_in_cotangent`)."""
    return _transposed(types, *weights, cotangent)


def _transposed_value(types: Types, row: jax.Array, timed: jax.Array,
                      cotangent: jax.Array) -> Operands:
    """`_formed`'s transpose at `cotangent`: each operand's cotangent (of `types`) as the step's linear form
    pulls it back (`jax.linear_transpose` of its maps, `_sum`'s and `_weighed_apart`'s own transposes), its
    weights the walk forms from its times as `timed`, which its derivatives read (`_transposed_tangent`)."""
    del timed
    return jax.linear_transpose(functools.partial(_formed, row), types)(cotangent)[0]


def _transposed_tangent(types, primals, tangents):
    """`_transposed`'s tangent, the product's, as `_linear`'s is: its cotangent's direction under the row
    (`_in_cotangent`, transposed by `_linear`), and beside it the weights' tangents under the cotangent
    (`_pulled_by`): a gradient in the operands moves with the walk's times by them."""
    row, timed, cotangent = primals
    _, moved, along = tangents
    value = _transposed(types, row, timed, cotangent)
    return value, jax.tree.map(jnp.add, _in_cotangent(row, timed, along, types, value),
                               _pulled_by(moved, cotangent, types))


_transposed = contracted("test_a_tabled_steps_linear_form_holds_every_order")(
    declared_tangent(Protected(), _transposed_value, _transposed_tangent, nondiff_argnums=(0,)))
"""`_linear`'s transpose in its operands (`_formed`'s) with its weights' derivative in the walk's times: the
rule a derivative of a gradient through a tabled step follows (`_transposed_tangent`)."""


def _pulled_by(weights: jax.Array, cotangent: jax.Array,
               types: Types) -> Operands:
    """Each operand's cotangent under `weights`, the tangents of the step's weights in the walk's times: its
    column's times `cotangent`, a history difference's second negated (`_flat`), summed to its type
    (`_spread_by`); `_moved_by`'s transpose in the terms, so a gradient's derivative in the times."""
    signed, likes = _flat(weights, types)
    parts = iter(_spread_by(tuple(likes), cotangent, signed))
    return tuple(tuple(next(parts) for _ in operand) for operand in types)


def _weighed_down(weight: jax.Array, cotangent: jax.Array, like: jax.ShapeDtypeStruct) -> jax.Array:
    """`weight` times `cotangent`, summed to `like`'s shape, over a checked map's devices too where the
    products vary over its axes and `like` does not, whatever its local shape (train 1534's F3: a shape-only
    shortcut left each device's partial unpooled, -1 and -2 where -3), and placed as `like` is: each device's
    products of an entry one aligned sum (`_aligned`), then the devices' partials another (`_pooled`), so no
    product or partial sum leaves the range where the result does not and a device's products that cancel
    leave no binade above another's partial. A replicated weight's partials cancel across devices before
    any overflows (train 1536's F2: weighed first, 2 (2^127) and 2 (-2^127) read inf - inf); a weight that
    varies over the map weighs its own device's partial (review of row 14281: pooled before weighing, local
    weights 2 and 3 over partials 2 and 6 read 40, not 22), and a device's least normal outlives another's
    cancelling top-binade products (its head's review: weights 2^127 and 1 over [2^127, -2^127] and
    [2^-126, 0] read 2^-126); products below the least normal sum first (train 1534's F2: two of 2^-127
    flushed before they summed to -2^-126). Each stage keeps what lies within its window below its largest
    (`_aligned`, about 250 binades in a float32): a device's partial further below another's is lost though
    the larger ones cancel, as a plain float sum loses it."""
    wide = cotangent.astype(jnp.promote_types(jnp.promote_types(cotangent.dtype, like.dtype), jnp.float32))
    products, binades = _significands(weight, wide)
    axes = broadcast_axes(like.shape, products.shape)
    top = _highest(products, binades)
    top = jnp.max(top, axis=axes, keepdims=True, initial=_NO_BINADE) if axes else top
    scaled, shift = _aligned(products, binades, top, math.prod(products.shape[axis] for axis in axes))
    partial, shift = unbroadcast(scaled, like.shape), shift.reshape(like.shape)
    if pooled := excess_axes(partial, jax.typeof(like)):
        partial, shift = _pooled(partial, shift, pooled)
    # Placed as `like` once scaled back: the shift keeps the products' placement (an Explicit axis's split
    # of a dimension `like` holds whole; its head's review), which `like`'s replaces.
    summed = power2(partial, shift)
    placed = explicit_placement(jax.typeof(like))
    return summed if placed is None else jax.sharding.reshard(summed, placed)


def _pooled(partial: jax.Array, shift: jax.Array, axes: tuple[str, ...]) -> tuple[jax.Array, jax.Array]:
    """Each device's `partial`, an aligned sum under `shift` (`_aligned`), summed over the manual `axes` as
    one aligned sum of the devices' partials, each its significand under its own binade: a device's partial
    that cancelled to nothing lifts no binade above another's; and the shift of that sum. Every device holds
    both, typed as the axes' pool is."""
    significand, exponent = _frexp(partial)
    binade = exponent + shift
    top = jax.lax.pmax(_highest(significand, binade), axes)
    devices = math.prod(jax.lax.axis_size(axis) for axis in axes)
    scaled, pooled = _aligned(significand, binade, top, devices)
    return jax.lax.psum(scaled, axes), pooled


def _flat(weights: jax.Array, operands: Sequence[Sequence]) -> tuple[jax.Array, list]:
    """Each operand under its column's entry of `weights`, a history difference's second under it negated:
    the step's linear form as one plain sum (`_moved_by`), and its operands' parts in that order."""
    signed = [sign * weights[index] for index, operand in enumerate(operands)
              for sign in (1, -1)[:len(operand)]]
    return jnp.stack(signed), [part for operand in operands for part in operand]


def _moved_by(weights: jax.Array, terms: Sequence[jax.Array]) -> jax.Array:
    """The sum of `terms` weighed plainly by `weights`, the tangents of a step's weights in the walk's times
    (`_linear_tangent`): sum_i dw_i t_i, a map linear in the weights (`_weighed_by`). Every finite term is
    read, a term the row weighs by zero among them, whose weight may move off zero (a step of no length's:
    its review's F1)."""
    held = tuple(jnp.where(jnp.isfinite(lax.stop_gradient(term)), term, 0).astype(weights.dtype)
                 for term in terms)
    return _weighed_by(held, weights)


# Three bilinear forms of weights w (one a term), terms t_i and a cotangent c: sum_i w_i t_i (`_weighed`),
# each term's sum against c, <t_i, c> (`_against`), and each weight times c summed to its term's type
# (`_spread`). Each is a map linear in either operand with the other held (`_weighed_by`, `_weighed_of` and
# their kin, each a `linear_map`) whose transpose is another of the three, and its derivative the sum of its
# two maps at their operands' tangents; so every order of a derivative through a step's weights' tangents
# meets one of them, each formed under its own operands' binades, in range wherever its value is (row 14281:
# the terms' derivative formed under the terms' binade read a direction of 2^120 past terms of 2^-60 as
# 2^180, where their product with a unit weight is 2^120).


def _weighed_value(weights: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    """sum_i w_i t_i at each entry, one aligned sum of its products (`_aligned`): no product or partial sum
    leaves the range where the sum does not, whichever factor is the large one (a weight of 1.5 2^127 over
    terms of 1.5 2^-60 is 1.125 2^68 a term, where scaled by the terms' binade alone the products passed the
    float's range before their scale came back; review of row 14281), products that cancel cancel in range
    (2 2^127 less 2 2^127), and a small one left once they do is kept (train 1536's F1: weights 2^100,
    -2^100 and 2^-100 over unit terms read 2^-100, where aligned to the largest binade the last read 2^-202,
    zero)."""
    products = [_significands(weights[index], term) for index, term in enumerate(terms)]
    # One format for every product, the widest of theirs, so one shift aligns them all (its head's review: a
    # float64 and a float32 term each lifted to its own format's top read 1 for 1 + 1).
    wide = jnp.result_type(*(product for product, _ in products))
    products = [(product.astype(wide), binade) for product, binade in products]
    top = functools.reduce(jnp.maximum, [_highest(product, binade) for product, binade in products])
    aligned = [_aligned(product, binade, top, len(products)) for product, binade in products]
    return power2(sum(scaled for scaled, _ in aligned), aligned[0][1])


def _aligned(product: jax.Array, binade: jax.Array, top: jax.Array, count: int
             ) -> tuple[jax.Array, jax.Array]:
    """`product`, a significand under `binade` (`_significands`), as one of `count` summed whose largest
    binade is `top`, scaled by the power of two that puts that largest `_headroom` binades up (its scaled
    sum, then scaled back by that power, `shift`, is the sum): each sum of them is in range, and its smaller
    products are kept as far below it as the format's normal range reaches, about 250 binades in a float32,
    not the 125 below one aligned at the unit. An entry of no nonzero product is zero whatever its scale."""
    shift = top - _headroom(count, product.dtype)
    return power2(product, binade - shift), shift


def _headroom(count: int, dtype) -> int:
    """The binade an aligned sum of `count` products lifts or lowers its largest to (`_aligned`): below the
    format's top by its count's bits and one more, so no partial sum of them, each under one, passes it."""
    return int(jnp.finfo(dtype).maxexp) - 2 - max(count - 1, 0).bit_length()


def _significands(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`a b` as its factors' significands' product, in [1/4, 1) by magnitude, and the binade their exponents
    sum to (`_frexp`), each factor at least float32 (`at_least_fp32`)."""
    (high, raised), (low, lowered) = (_frexp(jnp.asarray(x, at_least_fp32(jnp.result_type(x))))
                                      for x in (a, b))
    return high * low, raised + lowered


def _frexp(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`jnp.frexp(x)`, `x` as a significand in [1/2, 1) by magnitude and the power of two it scales by, read
    from `x`'s bits (`float_bits`): a subnormal's significand normalized as a normal's is, where JAX's frexp
    flushes a subnormal to zero (its head's review: two devices' partials of 2^-130 and 0 under one scale
    read zero, not 2^-130); zero and a value past the finite ones as frexp gives them (exponent 0)."""
    limits = jnp.finfo(x.dtype)
    sign, biased, fraction, normalized, exponent = float_bits(x)
    # The biased exponent of [1/2, 1): one below the bias.
    halved = sign | ((limits.maxexp - 2) << limits.nmant) | normalized
    significand = jax.lax.bitcast_convert_type(halved, x.dtype)
    kept = ((biased == 0) & (fraction == 0)) | (biased == (1 << limits.nexp) - 1)
    return jnp.where(kept, x, significand), jnp.where(kept, 0, exponent + 1).astype(jnp.int32)


_NO_BINADE = jnp.iinfo(jnp.int32).min // 2
"""The binade a zero product stands under (`_highest`): below every product's, so none is scaled by it."""


def _highest(product: jax.Array, binade: jax.Array) -> jax.Array:
    """`binade` where its `product` is not zero, else `_NO_BINADE`: a zero product scales no sum."""
    return jnp.where(product == 0, _NO_BINADE, binade)


def _weighed_by(terms: tuple[jax.Array, ...], weights: jax.Array) -> jax.Array:
    """`_weighed` in its weights, transposed by `_against`."""
    pulled = functools.partial(_swapped, functools.partial(_against_as, jax.typeof(weights)))
    return linear_map(functools.partial(_swapped, _weighed), pulled, terms, weights)


def _weighed_of(weights: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    """`_weighed` in its terms, transposed by `_spread`."""
    return linear_map(_weighed, functools.partial(_spread, tuple(_typed(term) for term in terms)), weights,
                      terms)


def _against_value(terms: tuple[jax.Array, ...], cotangent: jax.Array) -> jax.Array:
    """Each term's sum against `cotangent`, <t_i, c>, as the weights' cotangents `[terms]`: one aligned sum of
    its products (`_aligned`), so no product or partial sum leaves the range where the sum does not, and a
    small product left once the large ones cancel is kept."""
    def against(term: jax.Array) -> jax.Array:
        products, binades = _significands(term, cotangent)
        top = jnp.max(_highest(products, binades), initial=_NO_BINADE)
        scaled, shift = _aligned(products, binades, top, products.size)
        return power2(jnp.sum(scaled), shift)

    return jnp.stack([against(term) for term in terms])


def _against_by(cotangent: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    """`_against` in its terms, transposed by `_spread`."""
    pulled = functools.partial(_swapped, functools.partial(_spread, tuple(_typed(term) for term in terms)))
    return linear_map(functools.partial(_swapped, _against), pulled, cotangent, terms)


def _against_of(terms: tuple[jax.Array, ...], cotangent: jax.Array) -> jax.Array:
    """`_against` in its cotangent, transposed by `_weighed`."""
    pulled = functools.partial(_swapped, functools.partial(_weighed_as, jax.typeof(cotangent)))
    return linear_map(_against, pulled, terms, cotangent)


def _spread_value(likes: tuple[jax.ShapeDtypeStruct, ...], weights: jax.Array,
                  cotangent: jax.Array) -> tuple[jax.Array, ...]:
    """Each weight times `cotangent`, summed to its term's type of `likes` (`_weighed_down`)."""
    return tuple(_weighed_down(weights[index], cotangent, like).astype(like.dtype)
                 for index, like in enumerate(likes))


def _spread_by(likes: tuple[jax.ShapeDtypeStruct, ...], cotangent: jax.Array,
               weights: jax.Array) -> tuple[jax.Array, ...]:
    """`_spread` in its weights, transposed by `_against`."""
    return linear_map(functools.partial(_swapped, functools.partial(_spread, likes)),
                      functools.partial(_against_as, jax.typeof(weights)), cotangent, weights)


def _spread_of(likes: tuple[jax.ShapeDtypeStruct, ...], weights: jax.Array,
               cotangent: jax.Array) -> tuple[jax.Array, ...]:
    """`_spread` in its cotangent, transposed by `_weighed`."""
    return linear_map(functools.partial(_spread, likes),
                      functools.partial(_weighed_as, jax.typeof(cotangent)), weights, cotangent)


def _swapped(form: Callable, residuals, moving):
    """`form` of `moving` and `residuals`, in that order: a map `linear_map` takes as `(residuals, moving)`
    whose form takes its moving operand first."""
    return form(moving, residuals)


def _weighed_as(like: jax.ShapeDtypeStruct, weights: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    """`_weighed` as the cotangent `like` is typed: the transpose of `_against` and `_spread` in it."""
    return jnp.broadcast_to(_weighed(weights, terms), like.shape).astype(like.dtype)


def _against_as(like: jax.ShapeDtypeStruct, cotangent: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    """`_against` as the weights `like` are typed: the transpose of `_weighed` and `_spread` in them."""
    return _against(terms, cotangent).astype(like.dtype)


def _bilinear(value: Callable, by: Callable, of: Callable, *, fixed: int = 0) -> Callable:
    """`value`, bilinear in its last two operands after `fixed` static ones, with the derivative of such a
    form: its map in the first given the second (`by`) at the first's tangent, plus its map in the second
    given the first (`of`) at the second's; so every order of its derivative meets those maps."""
    def tangent(*arguments):
        *static, (first, second), (along_first, along_second) = arguments
        return rule(*static, first, second), jax.tree.map(jnp.add, by(*static, second, along_first),
                                                          of(*static, first, along_second))

    rule = contracted("test_a_tabled_steps_linear_form_holds_every_order")(
        declared_tangent(Protected(), value, tangent, nondiff_argnums=tuple(range(fixed))))
    return rule


_weighed = _bilinear(_weighed_value, _weighed_by, _weighed_of)
"""sum_i w_i t_i, weights `[terms]` and terms of one broadcast shape (`_weighed_value`)."""

_against = _bilinear(_against_value, _against_by, _against_of)
"""Each term's sum against a cotangent, <t_i, c> (`_against_value`): `_weighed`'s transpose in its weights."""

_spread = _bilinear(_spread_value, _spread_by, _spread_of, fixed=1)
"""Each weight times a cotangent summed to its term's type (`_spread_value`): `_weighed`'s transpose in its
terms."""


def _flushed(row: jax.Array, index: int, term: jax.Array) -> jax.Array:
    """Whether the row's weight of its column `index` times `term`, neither zero, reads as zero as `_sum`
    forms it (`_scaled`): a subnormal product a device flushes."""
    high, _, scaled = _scaled(row[index], term)
    return (row[index, 0] != 0) & (term != 0) & (high * scaled == 0)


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


def _unshifted(partnered: jax.Array, row: jax.Array, terms: Sequence[Term], timed: jax.Array | None
               ) -> tuple[jax.Array, Operands, jax.Array | None]:
    """The step's linear form in its operands (`_weighted`, `_formed`), every derivative of it the step's own:
    its row, its partners' weights unshifted (`partnered`, `row`'s `_partnered`), with every shifted
    difference (`Moved`) read as its x and every history's (`Apart`) as its two operands, whatever their
    values; and the weights the walk forms from its times (`timed`) alike, where given."""
    operands: list[tuple[jax.Array, ...]] = []
    for term in terms:
        match term:
            case Moved():
                operands.append((term.x,))
            case Apart():
                operands.append((term.a, term.b))
            case _:
                operands.append((term,))
    return partnered, tuple(operands), None if timed is None else _partnered(row, terms, timed)


def _weighed_apart(weight: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
    """A history's difference a - b weighed by `weight` (its row's pair, `_split`'s), a map linear in a and b
    (`linear_map`) whose tangent and transpose are each in range wherever the weighed difference is: the
    difference formed whole, then weighed, where it is in range (tangents of -1.5 2^-126 and 1.5 2^-126 under
    a weight of 11, where halving each first flushes both; train 1452's P0), and taken at half scale where it
    is not (two of 2^127 and -2^127 under a weight below a half); pulled back as each operand's weight, which
    forms no difference. Zero where the row weighs it by zero, as `_sum` reads no term it weighs so."""
    return linear_map(_apart_applied, _apart_pulled, weight, (a, b))


def _apart_applied(weight: jax.Array, moving: tuple[jax.Array, jax.Array]) -> jax.Array:
    a, b = moving
    whole = a - b
    formed = jnp.isfinite(whole)
    held = jnp.where(formed, whole, 0)
    half = 0.5 * jnp.where(formed, 0, a) - 0.5 * jnp.where(formed, 0, b)
    # Of the two, the one taken is the other's zero, which lifts nothing (`_lift`).
    lift = _lift([(weight, held), (weight, half)])
    whole_hi, whole_lo, held = _scaled(weight, held, lift)
    half_hi, half_lo, half = _scaled(weight, half, lift)
    weighed = power2(jnp.where(formed, whole_hi * held + whole_lo * held,
                               (half_hi * half + half_lo * half) * 2), lift)
    return jnp.where(weight[0] == 0, jnp.zeros_like(weighed), weighed)


def _apart_pulled(weight: jax.Array, cotangent: jax.Array) -> tuple[jax.Array, jax.Array]:
    pulled = jnp.where(weight[0] == 0, jnp.zeros_like(cotangent), _times(weight, cotangent))
    return pulled, -pulled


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
    takes it, and unshifted where the whole is past the float's range though x and output are not (2^127
    less -2^127 is past float32's, while the step itself need not be; train 1362's P-F2)."""
    # The shift's product and the difference each rounded once, what both dropped carried beside it
    # (`two_product`, `two_sum`): exact where no product or sum passes the float's range.
    high, _, scaled = _scaled(row[shift], output)
    moving, dropped = two_product(high, scaled, bit_split=True)
    # The larger operand first (`ordered_two_sum`): a difference landing near the float's largest from
    # operands of other signs keeps its rounding, where TwoSum's own differences overflow (train 1430's
    # P0: -1.5 2^104 less -FLT_MAX, its -2^103 dropped).
    whole, low = ordered_two_sum(x, -moving)
    low = low - dropped
    finite = jnp.isfinite(x) & jnp.isfinite(output)
    # Unshifted too where the difference of two unequal values reads as zero, or the shift's own product
    # does of two nonzero ones: a subnormal a device flushes (2 2^-126 less 2.5 2^-126 halved, -2^-127;
    # train 1423's P0; 0.5 times 1.25 2^-126, train 1430's), whose shifted step would lose it.
    flushed = (moving == 0) & (row[shift, 0] != 0) & (output != 0)
    over = (~jnp.isfinite(whole) | ~jnp.isfinite(low) | ((whole == 0) & (x != moving)) | flushed) & finite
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
