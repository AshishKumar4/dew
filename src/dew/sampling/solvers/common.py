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
from jax.experimental import multihost_utils
from typing_extensions import TypeVar

from dew.diffusion.process import Process
from dew.diffusion.schedules import GeneralizedNoiseScheduler
from dew.nn.aligned import aligned_sum
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import contracted, declared_tangent, straight_through
from dew.nn.kernels.generation import linear_map
from dew.nn.precision import at_least_fp32
from dew.nn.programs import on_host
from dew.nn.sharding import broadcast_axes, placed_like, varying, varying_like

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
        # The rates as the device computes them, read on the host: compared with jax.numpy, each comparison
        # compiled a program of its own.
        alpha, sigma = (read_whole(rate) for rate in process.sampler_schedule.rates(times))
        if source and (alpha[:-1] == 0).any():
            raise ValueError("alpha=0 source has no finite update: " + reason)
        if target and (sigma[1:] == 0).any():
            raise ValueError("sigma=0 target has no finite update: " + reason)


def read_whole(array: jax.Array | np.ndarray) -> np.ndarray:
    """`array`, a concrete grid or what a schedule computes from it, whole on the host: read where this
    process holds it (whole on its devices, or a replica of it), gathered from the processes that each hold a
    part where it is laid across them (`process_allgather`), as every process walks alike."""
    if isinstance(array, jax.Array) and not (array.is_fully_addressable or array.is_fully_replicated):
        return np.asarray(multihost_utils.process_allgather(array, tiled=True))
    return np.asarray(array)


def _grid_levels(process: Process, times: jax.Array) -> tuple[np.ndarray, np.ndarray]:
    """The concrete grid's alpha and sigma at each point, on the host, as a walk that steps in them
    reads them in float32."""
    with on_host():
        alpha, sigma = process.sampler_schedule.rates(jnp.asarray(times))
        return read_whole(alpha), read_whole(sigma)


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


def _weighed_terms(row: jax.Array, operands: Sequence[Sequence[jax.Array]],
                   residuals: Sequence[tuple[int, jax.Array]] = ()
                   ) -> tuple[list[tuple[jax.Array, jax.Array]], list[jax.Array]]:
    """A solved step's sum of `operands`, each column's weighed by its entry of `row` (`[columns, 3]`, each
    weight as the triple `_split` makes), as `dew.nn.aligned`'s terms and their powers: each column's weight
    two terms, its pair's parts, beside its operand (a history's difference's second negated), under the
    weight's power, and each of `residuals` (what a term's own rounding dropped, `Moved.low`) its column's
    high part's. An operand the row weighs by zero is read as zero: one the step does not take (an unused
    conversion's overflow, a history slot not yet filled) adds nothing, not its zero product's NaN."""
    terms: list[tuple[jax.Array, jax.Array]] = []
    powers: list[jax.Array] = []

    def weighed(index: int, part: jax.Array, parts: Sequence[jax.Array]) -> None:
        weight = row[index]
        held = jnp.where(weight[0] == 0, jnp.zeros_like(part), part)
        power = weight[2].astype(jnp.int32)
        terms.extend((one, held) for one in parts)
        powers.extend([power] * len(parts))

    for index, operand in enumerate(operands):
        for sign, part in zip((1, -1), operand, strict=False):
            weighed(index, part, [sign * row[index, 0], sign * row[index, 1]])
    for index, residual in residuals:
        weighed(index, residual, [row[index, 0]])
    return terms, powers


def _sum(row: jax.Array, terms: Sequence[jax.Array], residuals: Sequence[tuple[int, jax.Array]] = ()
         ) -> jax.Array:
    """The step's sum of `terms`, one a column, and `residuals` weighed by `row` (`_formed`)."""
    return _formed(row, [(term,) for term in terms], residuals)


def _formed(row: jax.Array, operands: Sequence[Sequence[jax.Array]],
            residuals: Sequence[tuple[int, jax.Array]] = ()) -> jax.Array:
    """The step's linear form in `operands` (a history's difference two, weighed by its weight and its
    negation, so the two cancel before any rounding: their tangents of 2^127 cancel beside a least normal's)
    and `residuals`, weighed by `row` (`_weighed_terms`), every product exact and aligned to the largest under
    its weight's power, summed with every rounding carried and added back once (`aligned.aligned_sum`'s
    compensated form; Dot2): no product or partial sum leaves the float's range where the sum does not, and a
    product left once larger ones cancel keeps its digits (2^100, -2^100 and 2^-100 over unit terms read
    2^-100; a weight below the format's normals keeps its digits; a weight past its top, -2^141 over a zero
    difference, reads 0). A plain float32 sum rounds each term onto the grid of the largest so far, where a
    shifted difference's rounding is lost (a UniPC step summed plainly errs more than compensated). A map
    linear in its operands (`linear_map`): its tangent the same sum of the tangents, its transpose each part's
    weight times the cotangent summed back to the part's type (`_spread_to`, compensated), so
    `jax.linear_transpose` reads it (a clean prediction of one pixel beside a sample of two pulled back to its
    own shape)."""
    columns = tuple(index for index, _ in residuals)
    moving = (tuple(tuple(operand) for operand in operands), tuple(residual for _, residual in residuals))
    return linear_map(functools.partial(_summed, columns=columns),
                      functools.partial(_sum_pulled, types=jax.tree.map(_typed, moving), columns=columns),
                      row, moving)


def _summed(row: jax.Array, moving, *, columns: tuple[int, ...]) -> jax.Array:
    """`_sum`'s value of its operands and residuals (`moving`), each residual beside its column of
    `columns`."""
    operands, residuals = moving
    terms, powers = _weighed_terms(row, operands, tuple(zip(columns, residuals, strict=True)))
    return aligned_sum(terms, powers=powers, compensated=True)


def _sum_pulled(row: jax.Array, cotangent: jax.Array, *, types, columns: tuple[int, ...]):
    """`_sum`'s transpose: each operand's parts' weight (its pair, a history's second negated) times
    `cotangent`, each residual's its column's high part's, summed to the part's type (`_spread_to`,
    compensated), zero where the row weighs its column by zero."""
    def pulled(index: int, like: jax.ShapeDtypeStruct, weights: list[jax.Array]) -> jax.Array:
        spread = _spread_to(cotangent, weights, like, row[index, 2].astype(jnp.int32))
        return jnp.where(row[index, 0] == 0, jnp.zeros_like(spread), spread)

    operands, residuals = types
    return (tuple(tuple(pulled(index, like, [sign * row[index, 0], sign * row[index, 1]])
                        for sign, like in zip((1, -1), operand, strict=False))
                  for index, operand in enumerate(operands)),
            tuple(pulled(index, like, [row[index, 0]])
                  for index, like in zip(columns, residuals, strict=True)))


def _spread_to(cotangent: jax.Array, weights: Sequence[jax.Array], like: jax.ShapeDtypeStruct,
               power: jax.Array | None = None) -> jax.Array:
    """`weights`, each times `cotangent` (under `power` where given), summed to the type `like` over the axes
    a term of it was broadcast across and the manual axes the cotangent varies over and it does not, as one
    aligned sum (`aligned.aligned_sum`, compensated), placed as `like` is."""
    axes = broadcast_axes(like.shape, cotangent.shape)
    # Pooled over the manual axes its products vary over, a weight's or its power's among them, and the
    # operand does not (one weight a device over a replicated cotangent pools them too).
    pooled = varying(cotangent, *weights, *(() if power is None else (power,))) - varying(jax.typeof(like))
    summed = aligned_sum([(weight, cotangent) for weight in weights], axis=axes or None,
                         pooled=tuple(sorted(pooled)),
                         powers=None if power is None else [power] * len(weights), compensated=True)
    return placed_like(summed.reshape(like.shape).astype(like.dtype), like)


class Moved(NamedTuple):
    """A shifted difference x - shift m (`_moved`) as `_weighted` weighs it beside its partner m: `whole` as
    the walk takes it, rounded, and `low`, what its product's and its difference's rounding dropped
    (`two_product`, `two_sum`), weighed beside it, so a
    shift that rounds x away keeps it (2^-26 less 1 is -1 and 2^-26); both zero where the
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
    step taken whole is (a step's two outputs at the float's extremes)."""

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


def _typed(term: jax.Array) -> jax.ShapeDtypeStruct:
    """`term`'s type, as its cotangent takes it (`_spread`): its shape, dtype and placement, and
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
    the step's derivatives in them are theirs, at every order (`_linear`)."""
    # Each shifted difference's rounding weighed beside it, among the weights' residuals (`Moved.low`).
    total = _sum(row, [term if isinstance(term, jax.Array) else term.whole for term in terms],
                 [(index, term.low) for index, term in enumerate(terms) if isinstance(term, Moved)])
    # The terms the row weighs: a history slot it weighs by zero is none of the step's (`_sum`).
    special = [(term, row[index, 0] != 0) for index, term in enumerate(terms)
               if not isinstance(term, jax.Array)]
    # The row's weights of the terms alone, its further columns (a shift, a kept weight) none of them. Every
    # product is formed exact from its factors' bits (`_sum`), so none flushes; a history's difference the
    # walk formed that flushed, a subnormal a device flushes to zero, is weighed apart (-0.11 times
    # -4 2^-126, a DEIS step's).
    partnered = _partnered(row, terms)
    plain_row, plain, apart, weights = partnered, [], [], []
    flushed = jnp.zeros(jnp.shape(total), bool)
    for index, term in enumerate(terms):
        if isinstance(term, Moved):
            # Unshifted where its row shifted (its partner's weight `_partnered`'s).
            plain.append(jnp.where(term.shifted(row), term.x, term.whole))
        elif isinstance(term, Apart):
            # Apart where it alone is past the float's range, or the difference itself flushed; a finite
            # difference whole elsewhere (a shifted term's overflow expands no difference that does
            # not).
            lost = (term.whole == 0) & (term.a != term.b) & term.finite & (row[index, 0] != 0)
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
    stepped = jnp.where((over | flushed | ~jnp.isfinite(total)) & finite,
                        _sum(plain_row, [*plain, *apart]), total)
    # Its derivatives the step's on its operands as the row weighs them, each shifted difference unshifted (a
    # difference's tangent formed before it is weighed passes the float's range where the step's does not:
    # x = m = 1, their tangents 2^127 and -2^127) and each history's difference as its two
    # operands; and, where the row moves with the walk's times (`timed`), in them (`_linear`).
    rows, operands, moving = _unshifted(partnered, row, terms, timed)
    return straight_through(_formed(rows, operands) if moving is None else _linear(rows, moving, operands),
                            stepped)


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
    order's. No term of no value multiplies a direction a column weighs by zero (the terms held under the
    weights' tangents would read a mixed derivative of zero; a zero factor beside an unused infinite
    direction would read NaN)."""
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
    (`_spread`); `_moved_by`'s transpose in the terms, so a gradient's derivative in the times."""
    signed, likes = _flat(weights, types)
    parts = iter(_spread(signed, cotangent, tuple(likes)))
    return tuple(tuple(next(parts) for _ in operand) for operand in types)


def _spread(weights: jax.Array, cotangent: jax.Array, likes: tuple[jax.ShapeDtypeStruct, ...]
            ) -> tuple[jax.Array, ...]:
    """Each of `weights` times `cotangent`, summed to its term's type of `likes` (`_spread_to`, compensated,
    every product formed exactly): a second derivative's map (`_pulled_by`), which a cancellation rounded
    early loses: a pullback's target-time tangent 1.5 over pixels of 1 + 2^-23 and -1 is -3 2^-24 (each
    product rounded first reads -2^-22); 2 (2^127) and 2 (-2^127) on two devices cancel in range; a device's
    least normal outlives another's cancelling top-binade products. A map linear in `weights` (`linear_map`)
    whose transpose is each term's cotangent against `cotangent` (`_against`)."""
    def spread(cotangent: jax.Array, weights: jax.Array) -> tuple[jax.Array, ...]:
        return tuple(_spread_to(cotangent, [weights[index]], like)
                     for index, like in enumerate(likes))

    return linear_map(spread, functools.partial(_against, like=jax.typeof(weights)), cotangent, weights)


def _against(read: jax.Array, cotangents: Sequence[jax.Array], *, like) -> jax.Array:
    """Each of `cotangents` summed against `read` over every axis of their product and the manual axes it
    varies over and `like` does not (`aligned.aligned_sum`, compensated): the weights' cotangent, typed as
    `like`, of a map that weighs `read` (`_spread`, `_moved_by`)."""
    def against(cotangent: jax.Array) -> jax.Array:
        rank = max(np.ndim(cotangent), np.ndim(read))
        pooled = tuple(sorted(varying(cotangent, read) - varying(like)))
        return aligned_sum([(cotangent, read)], axis=tuple(range(rank)) or None, pooled=pooled,
                           compensated=True).reshape(())

    # Varying as the weights do, each device's own weight its own cotangent (a split weight's over a
    # replicated read).
    return varying_like(jnp.stack([against(cotangent) for cotangent in cotangents]).astype(like.dtype), like)


def _flat(weights: jax.Array, operands: Sequence[Sequence]) -> tuple[jax.Array, list]:
    """Each operand under its column's entry of `weights`, a history difference's second under it negated:
    the step's linear form as one plain sum (`_moved_by`), and its operands' parts in that order."""
    signed = [sign * weights[index] for index, operand in enumerate(operands)
              for sign in (1, -1)[:len(operand)]]
    return jnp.stack(signed), [part for operand in operands for part in operand]


def _moved_by(weights: jax.Array, terms: Sequence[jax.Array]) -> jax.Array:
    """The sum of `terms` weighed plainly by `weights`, the tangents of a step's weights in the walk's times
    (`_linear_tangent`): sum_i dw_i t_i, aligned (`aligned.aligned_sum`, compensated), a map linear in the
    weights (`linear_map`) whose transpose is each term against the cotangent (`_against`). Every finite
    term is read, a term the row weighs by zero among them, whose weight may move off zero (a step of no
    length's: its review's F1)."""
    held = tuple(jnp.where(jnp.isfinite(lax.stop_gradient(term)), term, 0).astype(weights.dtype)
                 for term in terms)

    like = jax.typeof(weights)

    def weighed(terms: tuple[jax.Array, ...], weights: jax.Array) -> jax.Array:
        return aligned_sum([(weights[index], term) for index, term in enumerate(terms)], compensated=True)

    def pulled(terms: tuple[jax.Array, ...], cotangent: jax.Array) -> jax.Array:
        return jnp.concatenate([_against(term, [cotangent], like=like) for term in terms])

    return linear_map(weighed, pulled, held, weights)


def _partnered(row: jax.Array, terms: Sequence[Term], weights: jax.Array | None = None) -> jax.Array:
    """`weights`' (`row`'s, where given none) of `terms`, each shifted difference's partner (`Moved.partner`)
    at its weight in the step taken unshifted, a x + b m: b (`Moved.kept`) where `row` shifted them, its own
    where it did not. Built once a step, for its plain form and its derivatives alike (`_weighted`,
    `_unshifted`)."""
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
    left carried beside it (`aligned.aligned_sum`'s compensated form: exact products, range-safe), so a shift
    that rounds x away keeps it (2^-26 less 1 is -1 and 2^-26); unshifted where the whole is past the
    float's range though x and output are not (2^127 less -2^127 is past float32's, while the step itself
    need not be), or where a difference of unequal values reads as zero, a subnormal a device flushes."""
    weight = row[shift]
    power = weight[2].astype(jnp.int32)
    terms, powers = [(x,), (-weight[0], output)], [None, power]
    whole = aligned_sum(terms, powers=powers, compensated=True)
    low = aligned_sum([*terms, (-whole,)], powers=[*powers, None], compensated=True)
    moving = aligned_sum([(weight[0], output)], powers=[power], compensated=True)
    finite = jnp.isfinite(x) & jnp.isfinite(output)
    over = (~jnp.isfinite(whole) | ~jnp.isfinite(low) | ((whole == 0) & (x != moving))) & finite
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
    float64 (ledger 2063); a grid of one point's none."""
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
