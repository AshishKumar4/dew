"""The categorical distribution over a class axis: the one owner of its log-likelihood in Dew.

A model's logits over a vocabulary, a classifier's over its classes, a decision's over a question's
options and a sampler's over its next token are each a categorical distribution over the last axis.
Every log-likelihood Dew takes of one composes on this module: the normalized log probabilities
(`log_probs`), a label's cross entropy (`cross_entropy`), a soft target's (`soft_cross_entropy`), a
divergence from a reference distribution (`kl_divergence`), the entropy (`entropy`), the proper scoring
rules' charges of a forecast against a target distribution beside the logarithmic one (`brier`,
`spherical`, `ranked_probability`) and a target smoothed toward the even one (`smoothed`), the divergence
among a group's members over the classes they share (`group_divergence`), and, for a head
that reads its vocabulary in blocks (`dew.objectives.lm.chunked`), the running partition it combines
block by block (`rescaled`), a label's cross entropy from it (`target_loss`) and the partition of
each segment of a ragged row (`segment_partition`, `segment_log_partition`), a support's.

Each computes in at least float32 (`dew.nn.precision.at_least_fp32`): a bf16 log partition over a
vocabulary carries bf16's 8-bit mantissa into every score, error in the second decimal of a log
probability near -10, while float64 logits stay float64. `where` masks the classes a row does not
hold, as a decision's padded option slots: they take no probability, and a class of no probability adds
no term to a sum over the classes.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import optax
from jax.custom_derivatives import SymbolicZero

from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import contracted, declared_tangent, surrogate
from dew.nn.float_bits import exact_power2
from dew.nn.precision import at_least_fp32

__all__ = ["brier", "cross_entropy", "entropy", "group_divergence", "kl_divergence", "label_derivative",
           "label_entry", "label_logit", "label_terms", "log_probs", "partition", "probabilities",
           "ranked_probability", "rescaled", "segment_log_partition", "segment_partition", "smoothed",
           "soft_cross_entropy", "supported_likelihoods",
           "softmax_tangent", "spherical", "tangent_at_logits", "target_loss", "token_log_probs"]


def widened(logits: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`logits` at the precision a categorical is computed in, at least float32, with the classes
    `where` excludes at -inf."""
    logits = logits.astype(at_least_fp32(logits.dtype))
    return logits if where is None else jnp.where(where, logits, -jnp.inf)


def log_probs(logits: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """The normalized log probabilities over the last axis (`jax.nn.log_softmax`)."""
    return jax.nn.log_softmax(widened(logits, where), axis=-1)


def probabilities(logits: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """The probabilities over the last axis (`jax.nn.softmax`). Their derivative is softmax's,
    `p (dz - sum p dz)`, but at the most probable class, which takes the other classes' derivative
    summed, negated, so a row's derivative sums to zero: softmax's own subtracts two near-equal terms
    there once its probability nears one, keeping only their rounding (as a label's `p - 1` does,
    arXiv:2610.31642, eq. 4), while the others' sum keeps their precision, in either mode."""
    return _probabilities(widened(logits, where))


def _softmax(logits: jax.Array) -> jax.Array:
    """The softmax over the last axis, its tangent `probabilities`' (`_probabilities`, a protected span,
    `dew.nn.derivatives.declared_tangent`: the most probable class's term is summed from the others')."""
    return jax.nn.softmax(logits, axis=-1)


def softmax_tangent(probability: jax.Array, d_logits: jax.Array) -> jax.Array:
    """A softmax's tangent over the last axis at its `probability` along `d_logits`: `p (dz - sum p dz)`
    taken from each entry's difference to the most probable class's (the pivot), so a constant direction,
    whatever the probabilities' rounded sum, maps to zero exactly, and the pivot's entry the others' summed
    and negated, so a row's derivative sums to zero (`probabilities`): the one statement of it, every softmax
    of Dew's differentiated by it at its first order (`tangent_at_logits`). The map is `diag(p) - p p^T`,
    symmetric, so reverse mode runs this same expression on the cotangent (`generation.linear_map`),
    PyTorch's softmax backward, no division among it; a constant cotangent pulls back to zero as a constant
    direction maps there (centering on `sum p dz` gave `[0, -17]`'s constant cotangent
    near float32's end a gradient of 2^79), each entry centered on its own value at its own scale
    (`_softmax_moved`). The direction is typed as the probabilities vary and placed, so its cotangent is
    summed back to its own (a replicated direction beside split probabilities took a
    split cotangent)."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import linear_map

    moving = sharding.placed_like(sharding.varying_like(d_logits, probability), probability)
    return linear_map(_softmax_moved, _softmax_moved, probability, moving)


def tangent_at_logits(logits: jax.Array, probability: jax.Array, d_logits: jax.Array) -> jax.Array:
    """A softmax's tangent at its `logits`, whose probabilities are `probability`, along `d_logits`:
    `softmax_tangent`'s, its value and its pullback that map's bit for bit, differentiated in the logits by
    the softmax's second derivative (`_second`), never through the probabilities, whose tangent is the
    logits' (`p (dz - sum p dz)`) and whose cotangent at a second order lies past the range where the logits'
    does not (row 14098: logits `[0, -1]` under a cotangent `[-3 2^126, 3 2^126]`, reverse over reverse, is
    `-0.209 A` at the first logit, `A = 3 2^126`, where the probabilities' cotangent `1.46 A` overflowed and
    the softmax's pullback of it was NaN). The tangent every softmax rule of Dew's states (`probabilities`,
    `dew.nn.moe.expert_softmax`, `kernels.router.routed`'s); its second order one jvp of the map in its
    direction and its logits together (`generation.linear_map`'s `traced_tangent`)."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import linear_map

    moving = sharding.placed_like(sharding.varying_like(d_logits, probability), probability)
    return linear_map(_at_logits_apply, _at_logits_apply, (probability, logits), moving, traced_tangent=True)


def _at_logits_apply(residuals, moving):
    probability, logits = residuals
    return _at_logits(probability, logits, moving)


def _at_logits_value(probability: jax.Array, logits: jax.Array, moving: jax.Array) -> jax.Array:
    """`tangent_at_logits`' value: `softmax_tangent`'s map."""
    del logits
    return _softmax_moved(probability, moving)


def _at_logits_derivative(primals, tangents, value):
    """`tangent_at_logits`' derivative: along its direction the map again, at the logits still
    (`tangent_at_logits`), along its logits the second derivative (`_second`); the probabilities' own tangent
    is the logits' through the softmax, which the second derivative takes whole."""
    probability, logits, moving = primals
    _, d_logits, d_moving = tangents
    parts = []
    if not isinstance(d_moving, SymbolicZero):
        parts.append(tangent_at_logits(logits, probability, d_moving))
    if not isinstance(d_logits, SymbolicZero):
        parts.append(_second(probability, moving, d_logits))
    if not parts:
        return jnp.zeros_like(value)
    return parts[0] if len(parts) == 1 else parts[0] + parts[1]


_at_logits = contracted("test_a_softmaxs_pullback_of_a_cotangent_near_the_largest_holds_every_order")(
    surrogate(_at_logits_value, _at_logits_derivative, symbolic_zeros=True))
"""`tangent_at_logits`' map, valued as `softmax_tangent`'s and differentiated in its logits as a softmax's
second derivative (`_second`)."""


def _second(probability: jax.Array, moving: jax.Array, along: jax.Array) -> jax.Array:
    """A softmax's second derivative at `probability` along the logits' directions `moving` and `along`,
    `p (c_m c_a - sum p c_m c_a / sum p)` of each direction centered on its mean under `p` (`_centered`): the
    derivative in the logits of the tangent `p c_m` (`softmax_tangent`), linear in `along` and its own
    transpose (`generation.linear_map`), so reverse mode runs this same expression on a cotangent. Each
    direction is taken in two parts over their own binades and the binades are set back last
    (`binades.binade_parts`, `precision.power2`, exact), so neither the centered directions nor their
    product leaves the range where the result does not (row 14098); a row of a zero, an infinite or a NaN
    direction at its own scale, its arithmetic IEEE's. Its own derivatives, a third order's, are JAX's of this
    map in its residuals."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import linear_map

    along = sharding.placed_like(sharding.varying_like(along, probability), probability)
    return linear_map(_second_moved, _second_moved, (probability, moving), along)


def _second_moved(residuals, along: jax.Array) -> jax.Array:
    """`_second`'s map of `along` at its residuals, in at least float32 and returned in `along`'s dtype: each
    direction's entries at the classes no probability reaches held at zero, which no term reads, and each
    direction in two parts over their own binades (`binades.binade_parts`), the map bilinear, so a small entry
    beside a large one keeps its share where the large ones' products cancel or vanish (`[2^-40, 0, 2^127,
    -2^127]` beside `[1, -1, 0, 0]` at four equal logits is `2^-43` at the first); the four terms each land
    once before they join (row 15129)."""
    from dew.nn.binades import binade_parts
    from dew.nn.precision import power2

    wide = at_least_fp32(jnp.result_type(*residuals, along))
    probability, moving, widened_along = (value.astype(wide) for value in (*residuals, along))
    reached = probability != 0
    moving, widened_along = (jnp.where(reached, value, 0) for value in (moving, widened_along))
    alongs = [(_centered(probability, part), exponent) for part, exponent in binade_parts(widened_along)]
    terms = [power2(_softmax_moved(probability, centered * _centered(probability, part)), first + second)
             for part, first in binade_parts(moving) for centered, second in alongs]
    return functools.reduce(jnp.add, terms).astype(along.dtype)


def _centered(probability: jax.Array, moving: jax.Array) -> jax.Array:
    """`moving` less its mean under `probability` over the last axis, `m - sum p m / sum p`, for a row in
    range (`_second`'s, every entry below 2): each entry's difference to the most probable class's (the
    pivot) exact (`precision.two_sum`), the differences weighed exactly and summed as a double float over the
    mass (`_weighed`, `_over`), and each entry's limbs less the mean's summed exactly and rounded once
    (`aligned_sum`), as `_softmax_moved` centers a row in range: a constant row's zero."""
    from dew.nn import precision
    from dew.nn.aligned import aligned_sum

    axis = (probability.ndim - 1,)
    top = jax.nn.one_hot(jnp.argmax(probability, axis=-1), probability.shape[-1], dtype=bool)
    pivot = jnp.sum(jnp.where(top, moving, 0), axis=-1, keepdims=True)
    high, low = precision.two_sum(moving, -pivot)
    mass = _pair_sum(probability, jnp.zeros_like(probability), axis)
    means = (*_over(_weighed(probability, high, axis), mass), *_over(_weighed(probability, low, axis), mass))
    limbs = [[high], [low], *([jnp.broadcast_to(-part, high.shape)] for part in means)]
    return aligned_sum(limbs).astype(moving.dtype)


def _softmax_moved(probability: jax.Array, moving: jax.Array) -> jax.Array:
    """`softmax_tangent`'s map of `moving` at `probability`, its own transpose: `p (m - mean)`, the most
    probable class's entry (the pivot) the others' summed and negated, every value at its own scale.

    Its mean is the probabilities' weighted mean over the mass they hold, `sum p m / sum p`, which a rounded
    softmax's needs not be one (`[0, 0, 0]`'s thirds sum to `1 + 2^-25`): the pivot plus each entry's exact
    difference to it (`precision.two_sum`) weighed (`precision.two_product`), summed as a double float
    (`precision.summed_pairs`) and divided by the mass (`_over`), its differences' low limbs apart. So a
    constant row's mean is that constant and a row whose weighted sum cancels has the mean that cancels,
    whatever the probabilities sum to (`[2^100, -2^100, 0]` at three
    equal logits), and small entries beside a large pivot keep their share. Where a difference of an entry
    some probability reaches leaves the range, the row is no constant and the same mean is taken from a zero
    pivot. Each entry is centered on its difference to the pivot less the mean's, every limb of both summed
    exactly and rounded once (`direct`, `aligned_sum`), the pivot never rounded into the mean (a tied class
    beside a pivot of one kept its share). The
    weighted sum, where it alone passes the range, is held 2^-4 times smaller with the mean's large part,
    never joined (`large`), so a mean past the range whose entries' results are in it is still read, each
    entry centered on its own value at its own scale where that is in range, else 2^-4 times smaller and
    its product scaled back. Every operand of a value not taken is held at zero before arithmetic
    reads it, so no derivative past the range meets a zero cotangent."""
    from dew.nn import precision
    from dew.nn.aligned import aligned_sum

    axis = (probability.ndim - 1,)
    top = jax.nn.one_hot(jnp.argmax(probability, axis=-1), probability.shape[-1], dtype=bool)
    pivot = jnp.sum(jnp.where(top, moving, 0), axis=-1, keepdims=True)
    high, low = precision.two_sum(moving, -pivot)
    reached = probability != 0
    pivoted = jnp.all((jnp.isfinite(high) & jnp.isfinite(low)) | ~reached, axis=-1, keepdims=True)
    # From the pivot where every difference to it is in range, else from zero: each entry's own value.
    pivot = jnp.where(pivoted, pivot, 0)
    high = jnp.where(reached & (~top | ~pivoted), jnp.where(pivoted, high, moving), 0)
    low = jnp.where(pivoted & reached & ~top, low, 0)
    mass = _pair_sum(probability, jnp.zeros_like(probability), axis)
    # A row whose largest difference is below one weighed at a power of two that brings it to [1, 2) (at most
    # 2^100, whose inverse is normal) and its quotients brought back, so the row's largest terms are weighed
    # at a normal scale, where a CPU flushing subnormals keeps them (weights of 1/256
    # over differences of -2^-121, each term -2^-129, flushed, and a tangent of 2^-124 read zero); a term far
    # below the row's largest may still flush. The power alone moves no bit of a term in range, and is
    # constant to the derivatives.
    largest = jnp.max(jnp.abs(high), axis=-1, keepdims=True)
    raised = jnp.where((largest > 0) & (largest < 1), jnp.minimum(1 - jnp.frexp(largest)[1], 100), 0)
    power = jax.lax.stop_gradient(exact_power2(raised, largest.dtype))
    weighed_high, weighed_low = _weighed(probability, high * power, axis)
    held = jnp.isfinite(weighed_high)
    # A weighted sum past the range taken 2^-4 times smaller; one in range at its own scale.
    shrunk_high, shrunk_low = _weighed(probability, jnp.where(held, 0, high) * 2.0**-4, axis)
    native = tuple(part / power for part in _over((jnp.where(held, weighed_high, 0),
                                                   jnp.where(held, weighed_low, 0)), mass))
    scaled = _over((jnp.where(held, 0, shrunk_high), jnp.where(held, 0, shrunk_low)), mass)
    lows = tuple(part / power for part in _over(_weighed(probability, low * power, axis), mass))
    large = jnp.where(held, 0, _added(jnp.where(held, 0, pivot) * 2.0**-4, *scaled))
    small = jnp.where(held, _added(pivot, *native), 0) + (lows[0] + lows[1])
    mean = large * 2.0**4 + small
    # Where the weighted sum is in range, each entry's difference to the pivot less the mean's, no pivot
    # rounded into the mean first: `1 - 1.03e-9` rounds to one, and a tied class's `p (1 - mean)` lost its
    # whole share to the pivot (logits `[0, 0, -20]` along `[1, 1, 0]`). Else the entry
    # less the mean, at its own scale; neither reads the other's operands.
    # The entry's limbs less the mean's summed exactly and rounded once (`aligned_sum`, at least float32), in
    # the direction's dtype as the rest of the map is: no limb meets another rounded first (head reviews:
    # `256 - 2^34 + 2^34` lost the 256, and `B + 2^11` rounded to `B` lost -256).
    limbs = [[jnp.where(held, high, 0)], [jnp.where(held, low, 0)],
             *([jnp.broadcast_to(-limb, high.shape)] for limb in (*native, *lows))]
    direct = aligned_sum(limbs).astype(moving.dtype)
    whole = jnp.where(held, 0, moving) - jnp.where(held, 0, mean)
    centered = jnp.where(held, direct, whole)
    fits = jnp.isfinite(centered) & (held | jnp.isfinite(mean))
    apart = (jnp.where(fits, 0, moving) * 2.0**-4 - small * 2.0**-4) - large
    taken, weighed_apart = fits & ~top, ~fits & ~top
    tangent = jnp.where(fits, probability * jnp.where(taken, centered, 0),
                        (probability * jnp.where(weighed_apart, apart, 0)) * 2.0**4)
    rest = _joined(*_ranged(jnp.where(top, 0, tangent)))
    return jnp.where(top, -rest, tangent)


def _weighed(probability: jax.Array, values: jax.Array, axes: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """`values` weighed by `probability`, each product exact (`precision.two_product`), summed over `axes` as
    a double float (`_pair_sum`)."""
    from dew.nn import precision

    product, error = precision.two_product(probability, values, bit_split=True)
    return _pair_sum(product, error, axes)


def _pair_sum(high: jax.Array, low: jax.Array, axes: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """Double floats `(high, low)` summed over `axes` (`precision.summed_pairs`), kept along them."""
    from dew.nn import precision

    summed, residual = precision.summed_pairs((high, low), axes)
    return summed[..., None], residual[..., None]


def _over(pair: tuple[jax.Array, jax.Array],
          mass: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """A double float `pair` over the double float `mass`, a double float: its quotient's rounded first
    part and what that left, each step's residual exact (`precision.two_product`) where nothing
    overflows."""
    from dew.nn import precision

    (high, low), (whole, part) = pair, mass
    first = high / whole
    product, error = precision.two_product(first, whole, bit_split=True)
    return first, ((((high - product) - error) + low) - first * part) / whole


def _added(base: jax.Array, first: jax.Array, rest: jax.Array) -> jax.Array:
    """`base + first + rest`, `base` and `first` added exactly (`precision.two_sum`), so a quotient that
    cancels the base leaves its remainder whole."""
    from dew.nn import precision

    rounded, error = precision.two_sum(base, first)
    return rounded + (error + rest)


def _bound(count: int, dtype: jnp.dtype) -> float:
    """The size from which one of `count` terms in `dtype` could carry a sum of them all past the range,
    `2^(maxexp - 2) / count` (`_ranged`)."""
    return 2.0 ** (int(jnp.finfo(dtype).maxexp) - 2 - count.bit_length())


def _ranged(*parts: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The sum over their last axis of `parts`, arrays alike in shape and layout, as a pair whose value is
    `large 2^4 + small`: their one compensated sum (`precision.compensated_sum`), its cancellations kept
    whole, as `(0, sum)` wherever it is in range; where it is not (a sum within rounding of the range's end,
    whose terms' cancellations no small term outweighs), the terms whose size could carry a sum past the
    range (`_bound`) summed 2^-4 times smaller, where none flushes, and the rest at their own scale, where
    none can carry a sum past it, so neither part overflows where the terms are finite (`_softmax_moved`).
    The parts are stacked on an axis of their own, never joined along the last, which a layout may split."""
    from dew.nn import precision

    terms = jnp.stack(parts, axis=-2)
    axes = (terms.ndim - 2, terms.ndim - 1)
    whole = precision.compensated_sum(terms, axes)[..., None]
    held = jnp.isfinite(whole)[..., None]
    large = jnp.abs(terms) >= _bound(terms.shape[-2] * terms.shape[-1], terms.dtype)
    scaled = precision.compensated_sum(jnp.where(large & ~held, terms * 2.0**-4, 0), axes)[..., None]
    small = precision.compensated_sum(jnp.where(large | held, 0, terms), axes)[..., None]
    return jnp.where(held[..., 0], 0, scaled), jnp.where(held[..., 0], whole, small)


def _joined(large: jax.Array, small: jax.Array) -> jax.Array:
    """A `_ranged` pair's value, finite wherever it is in range: joined at the large part's scale where it
    is near the range's end, else at the small part's."""
    near = jnp.abs(large) >= 2.0 ** (jnp.finfo(large.dtype).maxexp - 6)
    return jnp.where(near, (large + small * 2.0**-4) * 2.0**4, large * 2.0**4 + small)


def _probabilities_tangent(primals, tangents):
    (logits,), (d_logits,) = primals, tangents
    probability = _probabilities(logits)
    return probability, tangent_at_logits(logits, probability, d_logits)


_probabilities = contracted("test_the_categorical_losses_hold_every_order")(
    declared_tangent(Protected(), _softmax, _probabilities_tangent))


def cross_entropy(logits: jax.Array, labels: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`-log p[labels]` over the last axis, `labels` of `logits.shape[:-1]`: the log partition less the
    label's logit, each taken from the row's maximum (`target_loss`), which reads the label's logit
    without building the normalized row. Optax's `softmax_cross_entropy_with_integer_labels` subtracts
    the label's logit from the whole log partition, maximum included, which rounds at the logits'
    magnitude rather than the loss's: mamba-tiny's drawn tokens' raw scores sat 1.47 times as far from
    float64 as `log_softmax`'s, and 1.00 times so taken here. Its derivative is Barron, Gnanapragasam
    and Tschannen's (arXiv:2610.31642, eq. 7): each other class's probability, and at the label minus
    their sum, so the row's derivative sums to zero. The label's `p - 1` collapses to 0 once its margin
    over the other classes passes the dtype's precision (eq. 4; 16.6 in float32), while the others'
    probabilities stay until they underflow. A label outside the row takes the log partition, its
    derivative the row's probabilities (`label_terms`)."""
    return label_terms(widened(logits, where), labels)[0]


def token_log_probs(logits: jax.Array, tokens: jax.Array) -> jax.Array:
    """`log_softmax(logits)[..., tokens]`, reduced in at least fp32 (`cross_entropy`'s negation).

    `tokens` is `logits.shape[:-1]` of ids and the result has that shape.
    """
    return -cross_entropy(logits, tokens)


def partition(logits: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's maximum over the last axis, the sum of its exponentials scaled to it, and those
    exponentials: the terms every whole-row label loss takes its log partition from (`target_loss`;
    `cross_entropy`, `dew.objectives.lm.chunked`'s whole head).

    The maximum is finite, as `jax.nn.logsumexp` takes one: an infinite maximum shifts by 0, so a row
    holding +inf scores +inf, and an all -inf row's partition is -inf, never inf - inf.
    """
    largest = jnp.max(logits, axis=-1)
    peak = jnp.where(jnp.isfinite(largest), largest, 0)
    shifted = jnp.exp(logits - peak[..., None])
    return peak, jnp.sum(shifted, axis=-1), shifted


def label_logit(logits: jax.Array, labels: jax.Array) -> jax.Array:
    """Each row's logit at its label over the last axis, 0 for a label outside the row's columns, which
    picks none: a padding id past the vocabulary, or another tile's or shard's column."""
    columns = logits.shape[-1]
    inside = (labels >= 0) & (labels < columns)
    return jnp.where(inside, jnp.take_along_axis(
        logits, jnp.clip(labels, 0, columns - 1)[..., None], axis=-1)[..., 0], 0.0)


def _label_terms(logits: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Each row's label cross entropy over the last axis and its log partition, of logits taken as they
    are (`widened` by the callers): the one rule of the family for both, whose derivatives are the
    label's (`label_derivative`) and the row's probabilities, the probabilities taken once from the
    row's partition (`partition`), a protected span (`label_terms`, `dew.nn.derivatives.declared_tangent`).
    `cross_entropy` and the whole-logits head (`dew.objectives.lm.chunked.logits_cross_entropy`) read it.
    A label outside the row (`label_logit`) takes the log partition, its derivative the probabilities."""
    peak, mass, _ = partition(logits)
    return target_loss(peak, mass, label_logit(logits, labels)), peak + jnp.log(mass)


def _label_terms_tangent(primals, tangents):
    logits, labels = primals
    losses, log_partition = label_terms(logits, labels)
    _, mass, shifted = partition(logits)
    probability = shifted / mass[..., None]
    return (losses, log_partition), (jnp.sum(label_derivative(probability, labels) * tangents[0], axis=-1),
                                     jnp.sum(probability * tangents[0], axis=-1))


label_terms = contracted("test_the_label_terms_hold_every_order")(
    declared_tangent(Protected(), _label_terms, _label_terms_tangent))


def label_entry(share: jax.Array, others: jax.Array) -> jax.Array:
    """The derivative of `-log p` in the label's own logit, from the label's `share` of its row and
    the `others`' share summed: `share - 1` while the label holds at most half the row, else minus
    the others' sum (arXiv:2610.31642, eq. 7). Past a half `share - 1` cancels, and rounds to 0 once
    the share rounds to 1, where the others' sum keeps it and the row's derivative sums to zero in
    any rounding; below a half `1 - share` is at least a half and `share - 1` rounds once, where the
    others' sum carries each class's share of the partition's rounding, which left an unconfident
    label's entry two to three times as far from float64. Every head's label entry is this one rule
    (`label_derivative`, `dew.objectives.lm.chunked`)."""
    return jnp.where(share > 0.5, -others, share - 1)


def label_derivative(probability: jax.Array, labels: jax.Array) -> jax.Array:
    """The derivative of `-log p[labels]` in its row's logits, from the row's `probability` over the
    last axis: each other class's probability, and at the label `label_entry`'s. A label outside the
    row one-hots to nothing, and its row's derivative is the probabilities."""
    label = jax.nn.one_hot(labels, probability.shape[-1], dtype=bool)
    others = jnp.where(label, 0.0, probability)
    share = jnp.sum(jnp.where(label, probability, 0.0), axis=-1, keepdims=True)
    return jnp.where(label, label_entry(share, jnp.sum(others, axis=-1, keepdims=True)), others)


def soft_cross_entropy(logits: jax.Array, targets: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`-sum_k t_k log p_k` over the last axis against the distribution `targets`, a class of no target
    mass contributing nothing, whatever its log probability. Its derivative in `logits`, `p T - t` for
    target mass `T`, is `p (T - t) - t (1 - p)`, each class's `1 - p` by the label's rule (`label_entry`:
    past a half, the other classes' probability summed), and the class of the most target mass's `T - t`
    the other classes' targets summed: a one-hot target's derivative is `cross_entropy`'s, bit for bit
    (arXiv:2610.31642, eq. 7), where `p - t` rounds to 0, and targets as confident as the logits keep its
    sum 0."""
    return _soft_loss(widened(logits, where), targets)


def _soft_value(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """`-sum_k t_k log p_k` over the last axis, a class of no target mass adding nothing; `_soft_loss`
    declares its derivative in the logits `soft_cross_entropy`'s (a protected span,
    `dew.nn.derivatives.declared_tangent`)."""
    return -jnp.sum(jnp.where(targets > 0, targets * jax.nn.log_softmax(logits, axis=-1), 0.0), axis=-1)


def _soft_loss_tangent(primals, tangents):
    logits, targets = primals
    d_logits, d_targets = tangents
    value = _soft_value(logits, targets)
    tangent = jnp.zeros_like(value)
    if not isinstance(d_targets, SymbolicZero):
        tangent = jax.jvp(lambda targets: _soft_value(logits, targets), (targets,), (d_targets,))[1]
    if isinstance(d_logits, SymbolicZero):
        return value, tangent
    probability = jax.nn.softmax(logits, axis=-1)
    # Each class's `1 - p`, the label's rule: only a class past a half, the most probable, takes the others'
    # sum, the rest `1 - p` rounded once.
    top = jax.nn.one_hot(jnp.argmax(probability, axis=-1), logits.shape[-1], dtype=bool)
    others = jnp.sum(jnp.where(top, 0.0, probability), axis=-1, keepdims=True)
    rest = -label_entry(probability, jnp.where(top, others, 0.0))
    mass = jnp.where(targets > 0, targets, 0).astype(probability.dtype)
    # `T - t`, the other classes' target mass: summed directly for the class that holds most of it, whose
    # difference would round, as `rest` is for the most probable class.
    held = jax.nn.one_hot(jnp.argmax(mass, axis=-1), logits.shape[-1], dtype=bool)
    beside = jnp.where(held, jnp.sum(jnp.where(held, 0.0, mass), axis=-1, keepdims=True),
                       mass.sum(axis=-1, keepdims=True) - mass)
    derivative = probability * beside - mass * rest
    return value, tangent + jnp.sum(derivative * d_logits, axis=-1)


_soft_loss = contracted("test_the_categorical_losses_hold_every_order")(
    declared_tangent(Protected(), _soft_value, _soft_loss_tangent, symbolic_zeros=True))


def kl_divergence(logits: jax.Array, reference: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`KL(q || p)` over the last axis, `p` the categorical of `logits` and `q` that of the `reference`
    logits (Optax's `kl_divergence` of the two), the classes `where` excludes adding no term.

    Its derivative in `logits`, `p - q`, is taken from the two rows' difference in log space, as Barron,
    Gnanapragasam and Tschannen take it (arXiv:2610.31642, eq. 9), not by subtracting two softmaxes
    (eq. 8), which near each other keep only their own rounding: logits equal to the reference's have
    derivative exactly zero, and near them it keeps the difference's precision. A row where a class is
    -inf in one and not the other takes `p - q`, a row holding no class 0; the derivative in
    `reference` is autodiff's."""
    return _divergence(widened(logits, where), widened(reference, where), where)


def _divergence_value(logits: jax.Array, reference: jax.Array, where: jax.Array | None) -> jax.Array:
    """Optax's `KL(q || p)` over the last axis, the classes `where` excludes adding no term; `_divergence`
    declares its derivative in the logits `kl_divergence`'s (a protected span,
    `dew.nn.derivatives.declared_tangent`)."""
    log_p, q = jax.nn.log_softmax(logits, axis=-1), jax.nn.softmax(reference, axis=-1)
    if where is None:
        return optax.kl_divergence(log_p, q)
    # An excluded class enters Optax's sum as log 1 against a log probability of 0, so neither its value
    # nor its gradient meets 0 * inf.
    return optax.kl_divergence(jnp.where(where, log_p, 0.0), jnp.where(where, q, 1.0), where=where)


def _divergence_tangent(primals, tangents):
    logits, reference, where = primals
    d_logits, d_reference, _ = tangents
    value = _divergence_value(logits, reference, where)
    tangent = jnp.zeros_like(value)
    if not isinstance(d_reference, SymbolicZero):
        tangent = jax.jvp(lambda reference: _divergence_value(logits, reference, where), (reference,),
                          (d_reference,))[1]
    if isinstance(d_logits, SymbolicZero):
        return value, tangent
    return value, tangent + jnp.sum(_divergence_derivative(logits, reference) * d_logits, axis=-1)


_divergence = contracted("test_the_categorical_losses_hold_every_order")(
    declared_tangent(Protected(), _divergence_value, _divergence_tangent, symbolic_zeros=True))


def _divergence_derivative(logits: jax.Array, reference: jax.Array) -> jax.Array:
    """`p - q` over the last axis, `p` the softmax of `logits`, `q` of `reference`, from their difference
    (arXiv:2610.31642, eq. 9, its `p` here `q` and its `q` here `p`): `delta`, the rows' difference,
    taken of the rows each moved to its own largest held logit where it overflows, which neither softmax
    reads, less its value at `q`'s most probable class; `d`, `delta` less its mean under `q`;
    `s = log(p / q)`, `d` less the log of `q`'s mean of `exp(d)`, through `log1p` of the mean of
    `expm1(d)` where every `d` is within 1 of 0 and as a log-sum-exp where one is not; `u = q expm1(s)`;
    and `u` less `p` times its sum, which makes the derivative sum to zero. A row whose `delta` or `d`
    overflows, its rows at opposite extrema, or whose `s` rounds a class's `log q + s`, its `log p`,
    above 0, holds distributions too far apart for a subtraction of their softmaxes to cancel, and takes
    `p - q`; the centring reads such a `delta` as 0 and holds such an exponent at 0, so no derivative of
    either meets the overflow."""
    empty = jnp.all(jnp.isneginf(logits) & jnp.isneginf(reference), axis=-1, keepdims=True)
    logits, reference = jnp.where(empty, 0.0, logits), jnp.where(empty, 0.0, reference)
    both = jnp.isfinite(logits) & jnp.isfinite(reference)
    alike = jnp.all(both | (jnp.isneginf(logits) & jnp.isneginf(reference)), axis=-1, keepdims=True)

    def moved(row: jax.Array) -> jax.Array:
        top = jnp.max(jnp.where(both, row, -jnp.inf), axis=-1, keepdims=True)
        return jnp.where(both, row - jnp.where(jnp.isfinite(top), top, 0.0), 0.0)

    log_q = jax.nn.log_softmax(reference, axis=-1)
    q, p = jnp.exp(log_q), jax.nn.softmax(logits, axis=-1)
    # Subtracted directly, the difference of near rows is exact; a row whose difference overflows takes
    # it of the rows moved to their maxima, which shifts it by a constant `d` removes.
    direct = jnp.where(both, logits - reference, 0.0)
    overflow = jnp.any(~jnp.isfinite(direct), axis=-1, keepdims=True)
    delta = jnp.where(overflow, moved(logits) - moved(reference), jnp.where(overflow, 0.0, direct))
    # Taken from its value at q's most probable class, the difference's mean under q is a mean of the
    # difference's own differences, which a uniform offset leaves exactly 0.
    delta = delta - jnp.take_along_axis(delta, jnp.argmax(log_q, axis=-1, keepdims=True), axis=-1)
    finite = jnp.all(jnp.isfinite(delta), axis=-1, keepdims=True)
    delta = jnp.where(finite, delta, 0.0)
    mean = jnp.sum(q * delta, axis=-1, keepdims=True)
    # Halved, the difference of two finite values is finite, and it overflows whole where its half
    # reaches half the largest value.
    centred = finite & jnp.all(jnp.abs(delta / 2 - mean / 2) < jnp.finfo(delta.dtype).max / 2, axis=-1,
                               keepdims=True)
    d = jnp.where(centred, delta - mean, 0.0)
    near = jnp.max(jnp.abs(d), axis=-1, keepdims=True) < 1
    small, large = jnp.where(near, d, 0.0), jnp.where(near, 0.0, d)
    normalizer = jnp.where(near, jnp.log1p(jnp.sum(q * jnp.expm1(small), axis=-1, keepdims=True)),
                           jax.nn.logsumexp(log_q + large, axis=-1, keepdims=True))
    s = d - normalizer
    # `log q + s` is `log p`, at most 0; a class past it is one whose difference rounded by more than its
    # whole log probability, which only rows far apart reach, and its row takes `p - q`.
    rounded = jnp.any((s >= 1) & (log_q + s > 0), axis=-1, keepdims=True)
    u = _scaled_expm1(q, log_q, s)
    return jnp.where(alike & centred & ~rounded, u - p * jnp.sum(u, axis=-1, keepdims=True), p - q)


def _scaled_expm1(q: jax.Array, log_q: jax.Array, x: jax.Array) -> jax.Array:
    """`q expm1(x)`: through `expm1` where `x` is small, whose precision is the point, and as
    `exp(log q + x) - q` where it is large, so a class whose `q` underflowed meets no `0 * inf`, its
    exponent, the log of a probability, held at most 0, which rounding may overshoot. Each branch reads
    `x` only where it is taken, so neither's derivative meets the other's overflow."""
    small = x < 1
    return jnp.where(small, q * jnp.expm1(jnp.where(small, x, 0.0)),
                     jnp.exp(jnp.minimum(log_q + jnp.where(small, 0.0, x), 0.0)) - q)


def entropy(logits: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`-sum_k p_k log p_k` over the last axis, a class of no probability (a -inf logit, or one `where`
    excludes) adding no term, in value or gradient."""
    log_p = log_probs(logits, where)
    held = jnp.where(jnp.isneginf(log_p), 0.0, log_p)
    return -(jnp.exp(log_p) * held).sum(axis=-1)


def smoothed(targets: jax.Array, where: jax.Array | None = None, share: float = 0.0) -> jax.Array:
    """`targets` over the last axis with `share` of their mass spread evenly over the classes `where`
    holds, `(1 - share) t_k + share / K` for a row of K classes (`optax.smooth_labels`), and nothing on
    the others; integer targets in the floating type a Python number promotes them to (float64 under
    x64)."""
    targets = jnp.asarray(targets)
    if not jnp.issubdtype(targets.dtype, jnp.floating):
        targets = targets.astype(jnp.result_type(targets, 1.0))
    held = jnp.ones(targets.shape, bool) if where is None else where
    return jnp.where(held, optax.smooth_labels(targets, share, where=held), 0.0)


def brier(logits: jax.Array, targets: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """The quadratic score as a charge, `sum_k (p_k - t_k)^2` over the last axis, between 0 and 2."""
    p = probabilities(logits, where)
    gaps = (p - targets) ** 2
    return jnp.sum(gaps if where is None else jnp.where(where, gaps, 0.0), axis=-1)


def spherical(logits: jax.Array, targets: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """The spherical score as a charge, `1 - (t . p) / |p|` over the last axis, between 0 and 1."""
    p = probabilities(logits, where)
    return 1.0 - jnp.sum(targets * p, axis=-1) / jnp.linalg.norm(p, axis=-1)


def ranked_probability(logits: jax.Array, targets: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """The ranked probability score of classes that are ordered levels: the squared gaps between the
    forecast's and the target's cumulative distributions over the K - 1 cuts between a row's K levels,
    `sum_k (P_k - T_k)^2 / (K - 1)` over the last axis, the levels `where` holds leading the row."""
    p = probabilities(logits, where)
    held = jnp.ones(targets.shape, bool) if where is None else where
    # The target's cumulative sum at the forecast's precision or wider, never a bfloat16 target's own.
    target = jnp.where(held, targets, 0.0).astype(jnp.result_type(p.dtype, targets.dtype))
    gaps = (jnp.cumsum(p, axis=-1) - jnp.cumsum(target, axis=-1)) ** 2
    cuts = jnp.maximum(jnp.sum(held, axis=-1) - 1, 1)
    # The last cut, past every level, is always zero.
    return jnp.sum(jnp.where(held, gaps, 0.0), axis=-1) / cuts


def group_divergence(logits: jax.Array, groups: jax.Array, classes: jax.Array,
                     where: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Each member's share of its group's generalized Jensen-Shannon divergence, and its share of the
    group, `[..., M]` arrays whose members sum to each group's divergence and to one a group.

    `logits` `[..., M, K]` are M members' categoricals, each over its own K classes (`where` masks those
    it does not hold); `groups` `[..., M]` names each member's group among the M (-1: none); and
    `classes` `[..., M, K]` each class's shared class, in `[0, K)` (-1: none), as questions that ask
    one thing with their options re-ordered or reworded share their options. A member's answer is its
    probabilities (`probabilities`) over its classes that map to a shared one, summed onto them; a
    group's divergence is the mean of each member's KL divergence from the members' mean answer, zero
    exactly where they agree, at most the log of the member count, computed in at least float32 and
    finite at any finite logits. A shared class of no probability adds no term, in value or gradient;
    the gradient is autodiff's, through the probabilities' own derivative, which a confident member
    keeps. A member in no group, or with no class that maps, has share zero and takes no part."""
    width, count = logits.shape[-1], logits.shape[-2]
    held = jnp.ones(logits.shape, bool) if where is None else jnp.broadcast_to(where, logits.shape)
    mapped = held & (classes >= 0)
    # A member of no mapped class normalizes over nothing: it reads zeros instead, which its answer then
    # takes no part of, so neither its value nor its gradient is NaN.
    any_mapped = jnp.any(mapped, axis=-1, keepdims=True)
    member_probabilities = probabilities(jnp.where(any_mapped, logits, 0.0), mapped | ~any_mapped)
    slots = jnp.where(mapped, classes, width)

    def summed(row_probabilities, row_slots):
        return jax.ops.segment_sum(row_probabilities, row_slots, num_segments=width + 1)[:width]

    rows = (-1, count, width)
    answer = jax.vmap(jax.vmap(summed))(jnp.where(mapped, member_probabilities, 0.0).reshape(rows),
                                        slots.reshape(rows))
    # A member stands in its group where it holds a class that maps: one of none has no answer to share.
    member = ((groups >= 0) & any_mapped[..., 0]).reshape(-1, count)
    ids = jnp.where(member, groups.reshape(-1, count), count)

    def window(answer, ids, member):
        sizes = jax.ops.segment_sum(member.astype(answer.dtype), ids, num_segments=count + 1)[:count]
        total = jax.ops.segment_sum(jnp.where(member[:, None], answer, 0.0), ids, num_segments=count + 1)
        size = sizes[jnp.minimum(ids, count - 1)]
        mean = total[jnp.minimum(ids, count - 1)] / jnp.maximum(size, 1.0)[:, None]
        # A shared class of no probability adds no term, nor does a non-member's, whose mean is no
        # group's: their logarithms read one, not zero, so no derivative meets 0 * inf.
        held = (answer > 0) & member[:, None]
        each = optax.kl_divergence(jnp.log(jnp.where(held, mean, 1.0)), jnp.where(held, answer, 1.0),
                                   where=held)
        return (jnp.where(member, each / jnp.maximum(size, 1.0), 0.0),
                jnp.where(member, 1.0 / jnp.maximum(size, 1.0), 0.0))

    divergence, shares = jax.vmap(window)(answer, ids, member)
    return divergence.reshape(groups.shape), shares.reshape(groups.shape)


def _wide(*operands: jax.Array) -> tuple[jax.Array, ...]:
    """`operands` in their common dtype at least float32."""
    dtype = at_least_fp32(jnp.result_type(*operands))
    return tuple(jnp.asarray(operand).astype(dtype) for operand in operands)


def rescaled(maximum: jax.Array, total: jax.Array, larger: jax.Array) -> jax.Array:
    """A sum of exponentials moved from its own maximum to the larger one, as a blockwise partition
    combines its blocks: where the two agree the shift is exactly 0 and the sum unchanged, its derivative
    still the moved sum's, so two blocks whose maxima tie each move by their own maximum's tangent less
    the larger's; two sums whose maximum is -inf add as they are rather than turn NaN."""
    maximum, total, larger = _wide(maximum, total, larger)
    empty = (maximum == larger) & ~jnp.isfinite(larger)
    return jnp.where(empty, total, total * jnp.exp(jnp.where(empty, 0, maximum - larger)))


def target_loss(peak: jax.Array, mass: jax.Array, target: jax.Array) -> jax.Array:
    """A label's cross entropy from its row's maximum `peak`, the sum of exponentials scaled to it
    `mass`, and its label's logit: log(mass) - (target - peak), as `cross_entropy` takes it, so neither
    term is rounded at the logits' magnitude before the subtraction that cancels it does."""
    peak, mass, target = _wide(peak, mass, target)
    return jnp.log(mass) - (target - peak)


def segment_partition(logits: jax.Array, segments: jax.Array, count: int
                      ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each segment's maximum `[count]` of a ragged row of logits `[C]`, `segments` naming each entry's
    (`count` for an entry of none): its first maximal entry's logit, through which it is differentiated;
    the sum of its other entries' exponentials scaled to it (its excess over the maximum's own 1), each
    rounding at its own precision where a mass of 1 plus them rounds them at 1's; and whether the
    maximum is finite: a segment of no entry, or of -inf entries alone, is absent, its maximum 0 and
    excess 0. An entry's log probability within its segment is `(logit - maximum) - log1p(excess)`,
    rounding at the likelihood's magnitude, never the logits' (row 16005); its derivative is each other
    entry's probability, and at the maximal entry the others' share, never `1 - p`, which cancels once
    the entry holds nearly all of the mass. The maximal entry is found by comparing the logits with their
    segment's maximum, as rounded, never by a difference that compiles into a fused multiply-add."""
    logits = widened(logits)
    real = segments < count
    largest = jax.ops.segment_max(jnp.where(real, jax.lax.stop_gradient(logits), -jnp.inf), segments,
                                  num_segments=count + 1)
    present = jnp.isfinite(largest)
    at = jnp.arange(logits.shape[-1])
    maximal = real & present[segments] & (jax.lax.stop_gradient(logits) == largest[segments])
    first = jax.ops.segment_min(jnp.where(maximal, at, logits.shape[-1]), segments, num_segments=count + 1)
    own = maximal & (at == first[segments])
    peak = jax.ops.segment_sum(jnp.where(own, logits, 0.0), segments, num_segments=count + 1)
    # An entry of no segment, the maximal entry and a -inf entry exponentiate -inf, so no overflowed
    # entry reaches the backward.
    others = jnp.where(real & ~own & present[segments], logits - peak[segments], -jnp.inf)
    excess = jax.ops.segment_sum(jnp.exp(others), segments, num_segments=count + 1)[:count]
    return peak[:count], excess, present[:count]


def _supported_likelihoods(logits: jax.Array, segments: jax.Array, matched: jax.Array, count: int
                           ) -> jax.Array:
    """Each segment's matched entry's log probability within it `[count]`, `(logit - maximum) -
    log1p(excess)` (`segment_partition`); a segment matching none, its log partition negated."""
    logits = widened(logits)
    peak, excess, present = segment_partition(logits, segments, count)
    # Only a present segment's matched entry is read: an absent one's may be -inf.
    chosen = matched & jnp.append(present, False)[segments]
    target = jax.ops.segment_sum(jnp.where(chosen, logits, 0.0), segments, num_segments=count + 1)[:count]
    return jnp.where(present, (target - peak) - jnp.log1p(excess), 0.0)


def _supported_likelihoods_tangent(count, primals, tangents):
    logits, segments, matched = primals
    likelihoods = supported_likelihoods(logits, segments, matched, count)
    logits = widened(logits)
    peak, excess, present = segment_partition(logits, segments, count)
    # Each entry's probability within its segment, the absent segment past them none.
    held = jnp.append(present, False)[segments]
    scale = jnp.append(1 + excess, 1.0)[segments]
    shifted = jnp.where(held, logits - jnp.append(peak, 0.0)[segments], 0.0)
    probability = jnp.where(held, jnp.exp(shifted) / scale, 0.0)
    share = jax.ops.segment_sum(jnp.where(matched, probability, 0.0), segments, num_segments=count + 1)
    others = jax.ops.segment_sum(jnp.where(matched, 0.0, probability), segments, num_segments=count + 1)
    # The matched entry's `-label_entry`: its others' share once it holds past a half (row 16005); an absent
    # segment's entries none.
    entry = jnp.where(held, jnp.where(matched, -label_entry(share, others)[segments], -probability), 0.0)
    return likelihoods, jax.ops.segment_sum(entry * tangents[0], segments, num_segments=count + 1)[:count]


supported_likelihoods = contracted("test_the_supported_likelihoods_hold_every_order")(declared_tangent(
    Protected(), _supported_likelihoods, _supported_likelihoods_tangent, nondiff_argnums=(3,)))
"""Each segment's matched entry's log probability within its segment of a ragged row of logits `[C]`
(`segments` naming each entry's, `count` for an entry of none; `matched` each segment's target entry),
`[count]`, as the sampler's own likelihood takes it (`token_log_probs`): its value `(logit - maximum) -
log1p(excess)` (`segment_partition`), rounding at the likelihood's magnitude; its derivative each other
entry's probability negated and, at the matched entry, `label_entry`'s negated, the others' share once it
holds past a half, never `1 - p`, which cancels there (row 16005: a recorded support's rescoring). A segment
matching none takes its log partition negated, an absent segment's 0."""


def segment_log_partition(logits: jax.Array, segments: jax.Array, count: int) -> tuple[jax.Array, jax.Array]:
    """The log partition `[count]` of each segment of a ragged row of logits `[C]` (`segment_partition`'s
    maximum plus `log1p` of its excess), and whether its maximum is finite, an absent segment's log
    partition 0. An entry's log probability is taken from `segment_partition`'s terms, not as its
    logit less this, which rounds at the logits' magnitude."""
    peak, excess, present = segment_partition(logits, segments, count)
    return jnp.log1p(excess) + peak, present
