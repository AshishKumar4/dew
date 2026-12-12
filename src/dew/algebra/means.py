"""The convex mean (docs/design/algebra.md §6.12): finished states joined, finished and resumed as a
reference combines them (FlashAttention's split merge), in at least float32.

A finished state of a row is `(o, m, l)`: its output `o`, a mean over its channels, its anchor `m` and its
total `l` at that anchor. Finished states of disjoint walks join as their outputs' convex combination, each
weighed by its mass `w_k = l_k f_k` at the joined anchor `M`, the largest anchor of a state holding mass
(`f_k = exp(s (m_k - M))`, `s` the units' scale, `Units`, folded to base 2 as a kernel weighs a key), over
the masses' sum `W`:

    merged((o_k, m_k, l_k)_k) = (sum_k w_k o_k / W, M, W)

Each sum a plain float sum (`merged_state_chunked`), each output weighed by its mass's share of their sum as
FlashAttention's split-KV combine weighs it, its masses taken relative to a power of two beneath the row's
largest (`_held`, held), so no term, sum or derivative leaves the format where the masses and outputs are
inside it; the states whole differentiate the mean as its outputs' gaps from it, a derivative along a mass
its gap's. JAX differentiates it; the anchor `M` is held, as the mean is the same at any anchor. A state of
zero total weighs none but moves the masses' sum along its own total, a derivative's; a row of no mass merges
to 0, its anchor -inf where no state's anchor is finite."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra.windows import Units
from dew.nn.float_bits import raw_fields
from dew.nn.precision import at_least_fp32


def _laid(array: jax.Array, like: jax.Array) -> jax.Array:
    """`array`, a row's value, laid along `like`'s trailing channels."""
    return array.reshape(array.shape + (1,) * (like.ndim - array.ndim))


def _joined_anchor(massive: jax.Array, finite: jax.Array) -> jax.Array:
    """A merge's joined anchor: the largest anchor of its states holding mass (`massive`), and of a row none
    holds mass in, the largest of its states' finite anchors (`finite`), the anchor its walk's start holds;
    -inf where none is finite."""
    return jnp.where(jnp.isfinite(massive), massive, finite)


def _settled(joined: jax.Array) -> jax.Array:
    """The joined anchor as the merge holds it: no derivative, 0 where none is finite."""
    return jax.lax.stop_gradient(jnp.where(jnp.isfinite(joined), joined, 0.0))


def holding(totals: jax.Array) -> jax.Array:
    """Where each total holds mass, as a comparison reads it (a NaN none): the one predicate of a state's
    mass, the merge's joined anchor, a finished state's (`finished`) and a reader's beside the merge
    (`attention_algebra.initial_state`)."""
    return totals > 0


def _present(anchors: jax.Array, valid: jax.Array | None) -> jax.Array:
    """Where a slot holds a state of finite anchor (`valid`, where given, a chunk's slots that hold one)."""
    finite = jnp.isfinite(anchors)
    return finite if valid is None else valid & finite


def _masses(totals, anchors, valid, joined, units: Units, work):
    """Each state's mass at the held `joined` anchor (`w_k = l_k f_k`) in `work`, and where it is weighed: a
    present state (`_present`) holding mass or of zero total, whose factor is its own (the masses' sum moving
    along its total), held within the format past one, which only a zero total's anchor reaches. The factor
    as its walk weighs a key: a natural walk's (`Units.compensated`) `exp(s (m - M))`, a fold's
    `exp2((m - M) s log2(e))`, FlashAttention 2's."""
    weighed = (totals >= 0) & _present(anchors, valid)
    gap = jnp.where(weighed, anchors.astype(work) - joined, 0.0)
    largest = jnp.finfo(work).maxexp - 1
    if units.compensated:
        factor = jnp.exp(jnp.minimum(gap * np.asarray(units.scale, work), largest * math.log(2.0)))
    else:
        factor = jnp.exp2(jnp.minimum(gap * np.asarray(units.scale * math.log2(math.e), work), largest))
    return weighed, jnp.where(weighed, totals.astype(work) * factor, 0.0)


_ROOM = 2.0
"""The least relative mass of a row's largest (`_held`): the masses' relative sum at least 2, so a
derivative's quotient by it takes no output's gap past the outputs' largest."""


def _held(unit: jax.Array) -> jax.Array:
    """The divisor a row's masses are taken relative to: their largest's power of two (`_binade`) over
    `_ROOM`, exact; one where no state holds mass."""
    return jnp.where(unit > 0, unit / _ROOM, 1.0)


def _binade(largest: jax.Array) -> jax.Array:
    """The power of two of each `largest`'s binade (its exponent's field alone, exact), 0 where it is no
    positive normal float: the scale a row's masses are summed relative to (`merged_state_chunked`)."""
    bits = raw_fields(largest)[0]
    limits = jnp.finfo(largest.dtype)
    # The exponent's field in place: a subnormal's or a zero's 0, an infinity's or a NaN's all ones.
    exponents = bits.dtype.type(((1 << limits.nexp) - 1) << limits.nmant)
    field = bits & exponents
    power = jax.lax.bitcast_convert_type(field, largest.dtype)
    return jnp.where((largest > 0) & (field != exponents), power, 0.0)


def _walked(step, chunks: int, first):
    """`step(c, carry)` over chunks 1 to `chunks` from `first`, chunk 0's carry (taken apart, so the loop's
    carry is typed as its step makes it: a mesh's sharding): a loop its trips decide, a kernel's walk of one
    step a chunk (`emission`'s), none where one chunk is all."""
    if chunks == 1:
        return first

    def walk(state):
        return state[0] + 1, step(state[0], state[1])

    return jax.lax.while_loop(lambda state: state[0] < chunks, walk, (jnp.int32(1), first))[1]


def merged_state_chunked(load, chunks: int, units: Units, axis: int, *,
                         load_stats=None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Finished states' merged output, total and joined anchor (the module's merge) of states `load(c)`
    gives `chunks` at a time: each `(outputs, totals, anchors, valid)`, a chunk of the states along `axis`
    (the slots `valid`, laid as the totals are, does not hold read as no state's, whatever they hold; None
    where every slot holds one), the outputs its channels after them. XLA's (`merged_state`, one chunk) and a
    kernel's (its own loads of its refs: the decode merge's, whose live set is then a chunk's) alike, in two
    passes: the anchors joined (`load_stats(c)`, a chunk's `(totals, anchors, valid)` alone where given, a
    kernel's loads of its stats; one chunk's loads read once), then each chunk's masses at that anchor summed
    relative to the largest mass's power of two so far (`_held`), each output weighed by its mass's share of
    the sum so far, the mean so far by its masses' share, the sums carried rescaled by a power of two where a
    later chunk's largest passes them."""
    if chunks == 1:
        # One chunk's loads read once, its stats and its values alike.
        first = load(0)
        loaded, stats = (lambda _: first), (lambda _: first[1:])
    else:
        loaded, stats = load, load_stats or (lambda c: load(c)[1:])
    opening = stats(0)
    totals = opening[0]
    work = at_least_fp32(totals.dtype)
    kept = tuple(1 if place == axis else size for place, size in enumerate(totals.shape))

    def joining(read, carry):
        massive, finite = carry
        totals, anchors, valid = read
        present = _present(anchors, valid)
        anchors = anchors.astype(work)
        return (jnp.maximum(massive, jnp.max(jnp.where(present & holding(totals), anchors, -jnp.inf),
                                             axis=axis, keepdims=True)),
                jnp.maximum(finite, jnp.max(jnp.where(present, anchors, -jnp.inf), axis=axis, keepdims=True)))

    start = (jnp.full(kept, -jnp.inf, work), jnp.full(kept, -jnp.inf, work))
    unsettled = _joined_anchor(*_walked(lambda c, carry: joining(stats(c), carry), chunks,
                                        joining(opening, start)))
    joined = _settled(unsettled)

    def weighing(read, unit, mass):
        """A chunk's masses beside those so far (`mass`, taken by `unit`'s divisor): the grown power, the
        masses so far moved to it (a power of two, exact, one where none was), their sum with this chunk's
        and that sum where it holds mass (else one), this chunk's masses by the grown divisor laid along the
        outputs, and the outputs read: a present state's, one of no mass where finite, its gap a total's
        derivative's, every other 0."""
        outputs, totals, anchors, valid = read
        weighed, masses = _masses(totals, anchors, valid, joined, units, work)
        grown = jnp.maximum(unit, _binade(jax.lax.stop_gradient(jnp.max(masses, axis=axis, keepdims=True))))
        held = _held(grown)
        moved = mass * (_held(unit) / held)
        mass = moved + jnp.sum(masses / held, axis=axis, keepdims=True)
        over = jnp.where(mass > 0, mass, 1.0)
        read_at = _laid(weighed, outputs) & (_laid(holding(totals), outputs) | jnp.isfinite(outputs))
        values = jnp.where(read_at, outputs, 0.0).astype(work)
        return grown, moved, mass, over, _laid(masses / held, outputs), values

    def summing(read, carry):
        unit, mass, mean = carry
        grown, moved, mass, over, relative, values = weighing(read, unit, mass)
        added = jnp.sum(relative / _laid(over, relative) * values, axis=axis)
        if mean is not None:
            # The mean so far by its masses' share of the grown sum: their sum where it holds mass, else the
            # one its shares were taken over, so a massless chunk's derivatives reach the merge.
            carried = jnp.where(moved > 0, moved, _held(unit) / _held(grown)) / over
            added = added + mean * _laid(jnp.squeeze(carried, axis), mean)
        return grown, mass, added

    read = loaded(0)
    dtype = read[0].dtype
    zeros = jnp.zeros(kept, work)
    if chunks == 1:
        # The states whole, as XLA merges and differentiates them: the shares' mean its value, its derivative
        # each mass times its output's gap from it over the masses' sum (`(o_k - o) / W` along a mass, a
        # coefficient the cotangent meets, so no product of a cotangent by an output, nor by a share's
        # gradient, passes the format where the derivative does not).
        unit, _, mass, over, relative, values = weighing(read, zeros, zeros)
        over = _laid(over, values)
        held_estimate = jax.lax.stop_gradient(jnp.sum(relative / over * values, axis=axis))
        # Each gap formed once and then divided, halves of both so neither passes the format.
        gaps = (values * 0.5 - jnp.expand_dims(held_estimate, axis) * 0.5) / (over * 0.5)
        refined = jnp.sum(relative * gaps, axis=axis)
        mean = held_estimate + (refined - jax.lax.stop_gradient(refined))
    else:
        unit, mass, mean = _walked(lambda c, carry: summing(loaded(c), carry), chunks,
                                   summing(read, (zeros, zeros, None)))
    total = jnp.squeeze(mass * _held(unit), axis).astype(dtype)
    anchor = jnp.squeeze(jnp.where(jnp.isfinite(unsettled), joined, -jnp.inf), axis).astype(dtype)
    return mean.astype(dtype), total, anchor


def merged_state(outputs: jax.Array, totals: jax.Array, anchors: jax.Array, units: Units,
                 axis: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Finished states' merged output, merged total and joined anchor (`merged_state_chunked`, the states
    whole): `outputs` `[..., K, ..., D]` along `axis` (each a row's mean over its `D` channels), `totals` and
    `anchors` the rows' `[..., K, ...]` in the walk's `units` (`Units`), laid as each other (anchors common to
    the states beside totals of a batch, or the other way) and the outputs' rows along them."""
    totals, anchors = (jnp.asarray(x, outputs.dtype) for x in (totals, anchors))
    layout = jnp.broadcast_shapes(totals.shape, anchors.shape)
    totals, anchors = (jnp.broadcast_to(x, layout) for x in (totals, anchors))
    outputs = jnp.broadcast_to(outputs, jnp.broadcast_shapes(
        outputs.shape, layout + (1,) * (outputs.ndim - len(layout))))
    return merged_state_chunked(lambda _: (outputs, totals, anchors, None), 1, units, axis % len(layout))


def finished(accumulated: jax.Array, total: jax.Array) -> jax.Array:
    """A walk's own state finished: its accumulated contraction `[..., D]` over its total `[...]` (`o = acc /
    l`); a state of no total (zero, negative or NaN, `holding`) its contraction, 0."""
    total = jnp.asarray(total, accumulated.dtype)
    return accumulated / _laid(jnp.where(holding(total), total, 1.0), accumulated)


def resumed(output: jax.Array, total: jax.Array) -> jax.Array:
    """A finished state's contraction `acc = o l` (`finished`'s inverse, a resumed state's)."""
    return output * _laid(jnp.asarray(total, output.dtype), output)
