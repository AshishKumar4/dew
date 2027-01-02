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
import math
from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import optax

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.float_bits import exact_power2
from dew.nn.precision import at_least_fp32, widened_reduction

__all__ = ["TokenGate", "brier", "cross_entropy", "entropy", "group_divergence", "highest_token",
           "kl_divergence", "label_derivative", "label_entry", "label_logit", "label_terms", "likeliest",
           "log_probs", "parted_softmax", "partition", "probabilities", "ranked_probability", "rescaled",
           "segment_log_partition", "segment_partition", "smoothed", "soft_cross_entropy",
           "softmax_tangent", "spherical", "supported_likelihoods", "tangent_at_logits", "target_loss",
           "token_gate", "token_log_probs"]

TokenGate = Literal["none", "entropy_top20", "entropy_full", "probability"]
"""Per-token detached cross-entropy gate: uniform (`none`), EAFT top-20 normalized entropy (`entropy_top20`,
2026.findings-emnlp.703 §3.3 Eq. 3), clipped full-vocab entropy at the ln(20) scale (`entropy_full`), or
DFT/ASFT target probability (`probability`)."""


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
    `p (dz - sum p dz)`, PyTorch's softmax backward; under the accurate forms, at the most probable class
    the other classes' derivative summed, negated, so a row's derivative sums to zero: softmax's own
    subtracts two near-equal terms there once its probability nears one, keeping only their rounding (as a
    label's `p - 1` does, arXiv:2610.31642, eq. 4), while the others' sum keeps their precision: its
    reverse mode's first order (`softmax_tangent`), its forward mode and every higher order JAX's of the
    softmax."""
    from dew.nn.kernels.generation import numerics

    # The reverse its forward's forms take, whenever its pullback runs (`softmax_tangent`'s `accurate`).
    return _probabilities[numerics().accurate](widened(logits, where))


def parted_softmax(parts: Sequence[jax.Array], axis: int) -> list[jax.Array]:
    """The one softmax along `axis` over logits that lie in `parts`, each part's probabilities in turn: the
    parts share one maximum and one mass, so none is normalized apart and merged after, and none is copied
    beside another. Some entry of each row is finite; a part may hold none of the axis."""
    peak = jax.lax.stop_gradient(functools.reduce(jnp.maximum, (
        jnp.max(part, axis=axis, keepdims=True, initial=-jnp.inf) for part in parts)))
    shares = [jnp.exp(part - peak) for part in parts]
    mass = functools.reduce(jnp.add, (jnp.sum(share, axis=axis, keepdims=True) for share in shares))
    return [share / mass for share in shares]


def _softmax(logits: jax.Array) -> jax.Array:
    """The softmax over the last axis, `probabilities`' meaning (`_probabilities`)."""
    return jax.nn.softmax(logits, axis=-1)


def softmax_tangent(probability: jax.Array, d_logits: jax.Array, *,
                    accurate: bool | None = None) -> jax.Array:
    """A softmax's tangent over the last axis at its `probability` along `d_logits`, `p (dz - sum p dz)`
    (`probabilities`): the one statement of it, every softmax of Dew's differentiated by it at its first
    order (`tangent_at_logits`). The map is `diag(p) - p p^T`, symmetric, so reverse mode runs this same
    expression on the cotangent (`generation.linear_map`): under the default forms as written, PyTorch's
    softmax backward, a product, a sum and a difference an entry (`_softmax_direct`; row 16500: every
    router's backward took the accurate form's exact arithmetic); under the accurate forms each entry from
    its difference to the most probable class's (the pivot), so a constant direction, whatever the
    probabilities' rounded sum, maps to zero exactly, and the pivot's entry the others' summed and negated,
    so a row's derivative sums to zero; a constant cotangent pulls back to zero as a constant direction maps
    there (centering on `sum p dz` gave `[0, -17]`'s constant cotangent near float32's end a gradient of
    2^79), each entry centered on its own value at its own scale (`_softmax_moved`). The direction is typed
    as the probabilities vary and placed, so its cotangent is summed back to its own (a replicated direction
    beside split probabilities took a split cotangent). `accurate` the forms the map takes, the run's in
    effect where None; a pullback's those its primal ran under (`probabilities`)."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import linear_map, numerics

    moving = sharding.placed_like(sharding.varying_like(d_logits, probability), probability)
    accurate = numerics().accurate if accurate is None else accurate
    moved = _softmax_moved if accurate else _softmax_direct
    return linear_map(moved, moved, probability, moving)


def _softmax_direct(probability: jax.Array, moving: jax.Array) -> jax.Array:
    """`softmax_tangent`'s map of `moving` at `probability` under the default forms, its own transpose:
    PyTorch's softmax backward, `p (m - sum p m)` (`_softmax_backward_data`), in the probabilities'
    precision, at least float32 (`widened`)."""
    return probability * (moving - jnp.sum(probability * moving, axis=-1, keepdims=True))


def tangent_at_logits(logits: jax.Array, probability: jax.Array, d_logits: jax.Array) -> jax.Array:
    """A softmax's tangent at its `logits`, whose probabilities are `probability`, along `d_logits`:
    `softmax_tangent`'s value, bit for bit, its derivatives JAX's of the softmax's own tangent in the logits
    (`derivatives.bind` by its meaning), never through the probabilities, whose cotangent at a second order
    lies past the range where the logits' does not (row 14098). The tangent a softmax rule of Dew's states
    (a router's, `kernels.router.routed`'s)."""
    return _at_logits(logits, probability, d_logits)


def _at_logits_meaning(logits: jax.Array, probability: jax.Array, d_logits: jax.Array) -> jax.Array:
    """`tangent_at_logits`' meaning: the softmax's tangent in its logits as JAX takes it."""
    softmax = functools.partial(jax.nn.softmax, axis=-1)
    tangent = jax.jvp(softmax, (logits,), (d_logits.astype(logits.dtype),))[1]
    return tangent.astype(jnp.result_type(probability, d_logits))


def _at_logits_value(logits: jax.Array, probability: jax.Array, d_logits: jax.Array) -> jax.Array:
    """`tangent_at_logits`' value: `softmax_tangent`'s map."""
    del logits
    return softmax_tangent(probability, d_logits)


_at_logits = bind(Statement("test_a_softmaxs_pullback_of_a_cotangent_near_the_largest_holds_every_order",
                            meaning=_at_logits_meaning), Realization(_at_logits_value))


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


def _softmax_forward(logits: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`_probabilities`' value and what its reverse reads: the probabilities."""
    probability = _softmax(logits)
    return probability, probability


def _softmax_pulled(probability: jax.Array, operands, cotangent: jax.Array, live: tuple[int, ...], *,
                    accurate: bool) -> tuple:
    """`_probabilities`' first-order reverse: the softmax's map, its own transpose, on the cotangent
    (`softmax_tangent`), at the forms its primal was bound under (`accurate`)."""
    del operands
    return tuple(softmax_tangent(probability, cotangent, accurate=accurate) for _ in live)


_probabilities = {accurate: bind(Statement("test_the_categorical_losses_hold_every_order", meaning=_softmax),
                                 Realization(_softmax, forward=_softmax_forward,
                                             pulled=functools.partial(_softmax_pulled, accurate=accurate)))
                  for accurate in (False, True)}
"""The softmax, its first-order reverse `softmax_tangent`'s at the default forms (False) and the accurate
ones (True), which `probabilities` chooses as its primal runs, so a pullback applied under other forms
takes its primal's (`probabilities`), its forward mode and every higher order JAX's of the softmax
(`derivatives.bind`'s stated reverse)."""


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


def highest_token(logits: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's likeliest token over the last axis (int32, the first of several tied), and, each
    `[..., 1]`, its logit and whether that is finite, which is whether the row holds a distribution
    (`dew._distributions.wellformed`): one walk of the row, whose argmax lies at its maximum, a NaN's or an
    infinity's place where it holds one."""
    token = jnp.argmax(logits, axis=-1).astype(jnp.int32)
    peak = jnp.take_along_axis(logits, token[..., None], axis=-1)
    return token, peak, jnp.isfinite(peak)


def likeliest(logits: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's likeliest token over the last axis (int32), its log probability as `token_log_probs` takes
    it, and whether the row holds a distribution: two walks of the row, the argmax (`highest_token`), whose
    logit is the row's maximum, and the sum of exponentials scaled to it."""
    logits = widened(logits)
    token, peak, held = highest_token(logits)
    mass, = widened_reduction(lambda rows, peak: (jnp.log(jnp.sum(jnp.exp(rows - peak), axis=-1)),),
                              logits, jnp.where(held, peak, 0))
    return token, -mass, held[..., 0]


def partition(logits: jax.Array, over=None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's maximum over the last axis, the sum of its exponentials scaled to it, and those
    exponentials: the terms every whole-row label loss takes its log partition from (`target_loss`;
    `cross_entropy`, `dew.objectives.lm.chunked`'s whole head). Within a map whose axes `over` split the last
    axis, `logits` are the entries a shard holds, and the maximum and the sum the whole row's.

    The maximum is finite, as `jax.nn.logsumexp` takes one: an infinite maximum shifts by 0, so a row
    holding +inf scores +inf, and an all -inf row's partition is -inf, never inf - inf.
    """
    largest = jnp.max(logits, axis=-1)
    if over is not None:
        largest = jax.lax.pmax(largest, over)
    peak = jnp.where(jnp.isfinite(largest), largest, 0)
    shifted = jnp.exp(logits - peak[..., None])
    total = jnp.sum(shifted, axis=-1)
    return peak, total if over is None else jax.lax.psum(total, over), shifted


def label_logit(logits: jax.Array, labels: jax.Array) -> jax.Array:
    """Each row's logit at its label over the last axis, 0 for a label outside the row's columns, which
    picks none: a padding id past the vocabulary, or another tile's or shard's column."""
    columns = logits.shape[-1]
    inside = (labels >= 0) & (labels < columns)
    return jnp.where(inside, jnp.take_along_axis(
        logits, jnp.clip(labels, 0, columns - 1)[..., None], axis=-1)[..., 0], 0.0)


def _scored_rows(rows, targets=None, *, save: bool = True):
    """Use one rounding for both soft and hard target probabilities, including one-hot targets."""
    peak, mass, shifted = partition(rows)
    terms = () if targets is None else (target_loss(peak, mass, label_logit(rows, targets)),
                                         peak + jnp.log(mass))
    return (*terms, shifted / mass[..., None]) if save else terms


def _label_terms(logits: jax.Array, labels: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Whole-row loss and log partition. Keep the probabilities only for the reverse pass."""
    loss, log_z = widened_reduction(functools.partial(_scored_rows, save=False), logits, labels)
    return loss, log_z


def _label_forward(logits: jax.Array, labels: jax.Array):
    """`label_terms`' value and what its reverse reads: the row's probabilities, from its partition taken
    once, and the labels."""
    loss, log_z, probability = widened_reduction(_scored_rows, logits, labels)
    return (loss, log_z), (probability, labels)


def _label_pulled(saved, operands, cotangent, live: tuple[int, ...]) -> tuple:
    """`label_terms`' first-order reverse in its logits: the label's derivative (`label_derivative`) and the
    probabilities, under the losses' and the log partitions' cotangents; the labels are integers."""
    probability, labels = saved
    losses, partitions = cotangent
    pulled = label_derivative(probability, labels) * losses[..., None] + probability * partitions[..., None]
    return tuple(pulled.astype(operands[0].dtype) for _ in live)


label_terms = bind(Statement("test_the_label_terms_hold_every_order", meaning=_label_terms),
                   Realization(_label_terms, forward=_label_forward, pulled=_label_pulled))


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


def logits_cotangent(exponentials: jax.Array, masses: jax.Array, rests: jax.Array, d_first: jax.Array,
                     d_partition: jax.Array, *, picked: bool = False) -> tuple[jax.Array, jax.Array]:
    """A row tile's logits' cotangent, `(share, target)`: each column's, its share of the row times the
    loss's and the partition's cotangents (`d_first`, `d_partition`, a row each), and the target's column's,
    from the tile's `exponentials` scaled to the whole row's maximum, the row's sum of them (`masses`) and
    the rest of its row (`rests`, the target's column left out). The target's loss part is its label entry
    (`label_entry`) of its share and the rest's; its partition's part its own share. With `picked`, the
    first output is the target's logit: the share takes the partition's cotangent alone and the target's
    `(d_first + d_partition) * p_t - d_first * label_entry`. Every head schedule's one rule: the chunked
    head's (`chunked._softmax_cotangent`) and a template's product epilogue (`linear_ce`)."""
    coefficient = d_partition if picked else d_first + d_partition
    share = exponentials * (coefficient / masses)[:, None]
    entry = label_entry(exponentials / masses[:, None], (rests / masses)[:, None])
    target = (exponentials * ((d_first + d_partition) / masses)[:, None] - d_first[:, None] * entry if picked
              else exponentials * (d_partition / masses)[:, None] + d_first[:, None] * entry)
    return share, target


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
    """`-sum_k t_k log p_k` over the last axis, a class of no target mass adding nothing: `_soft_loss`'
    meaning, its first-order reverse in the logits `soft_cross_entropy`'s (`_soft_derivative`)."""
    return -jnp.sum(jnp.where(targets > 0, targets * jax.nn.log_softmax(logits, axis=-1), 0.0), axis=-1)


def _soft_derivative(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """`soft_cross_entropy`'s derivative in its logits, `p (T - t) - t (1 - p)`."""
    (probability,) = widened_reduction(_scored_rows, logits)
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
    return probability * beside - mass * rest


def _soft_pulled(saved, operands, cotangent: jax.Array, live: tuple[int, ...]) -> tuple:
    """`_soft_loss`' first-order reverse: the logits' by `_soft_derivative`, the targets' the meaning's."""
    del saved
    logits, targets = operands

    def pulled(index):
        if index == 0:
            return _soft_derivative(logits, targets) * cotangent[..., None]
        return jax.vjp(lambda targets: _soft_value(logits, targets), targets)[1](cotangent)[0]
    return tuple(pulled(index) for index in live)


_soft_loss = bind(Statement("test_the_categorical_losses_hold_every_order", meaning=_soft_value),
                  Realization(_soft_value, pulled=_soft_pulled))


def kl_divergence(logits: jax.Array, reference: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`KL(q || p)` over the last axis, `p` the categorical of `logits` and `q` that of the `reference`
    logits (Optax's `kl_divergence` of the two), the classes `where` excludes adding no term: an excluded
    class enters Optax's sum as log 1 against a log probability of 0, so neither its value nor its gradient
    meets 0 * inf. Its derivatives are autodiff's, `p - q` in the logits, as the references take them."""
    logits, reference = widened(logits, where), widened(reference, where)
    log_p, q = jax.nn.log_softmax(logits, axis=-1), jax.nn.softmax(reference, axis=-1)
    if where is None:
        return optax.kl_divergence(log_p, q)
    return optax.kl_divergence(jnp.where(where, log_p, 0.0), jnp.where(where, q, 1.0), where=where)


def entropy(logits: jax.Array, where: jax.Array | None = None) -> jax.Array:
    """`-sum_k p_k log p_k` over the last axis, a class of no probability (a -inf logit, or one `where`
    excludes) adding no term, in value or gradient."""
    log_p = log_probs(logits, where)
    held = jnp.where(jnp.isneginf(log_p), 0.0, log_p)
    return -(jnp.exp(log_p) * held).sum(axis=-1)


def token_gate(logits: jax.Array, losses: jax.Array, gate: TokenGate,
               where: jax.Array | None = None) -> jax.Array:
    """Detached per-token cross-entropy gate in `[0, 1]` over untempered `logits` (`TokenGate`)."""
    dtype = at_least_fp32(losses.dtype)
    if gate == "none":
        return jnp.ones(losses.shape, dtype)
    if gate == "probability":
        return jax.lax.stop_gradient(jnp.exp(-losses.astype(dtype)))
    kept = min(20, logits.shape[-1])
    if kept <= 1:
        return jnp.zeros(losses.shape, dtype)
    scale = jnp.asarray(1.0 / math.log(kept), dtype)
    if gate == "entropy_top20":
        top_logits, _ = jax.lax.top_k(widened(logits, where), kept)
        return jax.lax.stop_gradient(jnp.clip(entropy(top_logits).astype(dtype) * scale, 0.0, 1.0))
    if gate == "entropy_full":
        return jax.lax.stop_gradient(jnp.clip(entropy(logits, where).astype(dtype) * scale, 0.0, 1.0))
    raise ValueError(f"unknown token gate {gate!r}")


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
    the gradient is autodiff's, through the row's partition (`partition`), whose maximum's reverse sums
    the other classes' derivative onto a confident member's most probable class, as a softmax written out
    does (its logarithmic cotangents over a confident member took 1.65 times that error through PyTorch's
    softmax backward, the default forms' `probabilities`, row 16500); under the accurate forms through
    `probabilities`' exact derivative. A member in no group, or with no class that maps, has share zero
    and takes no part."""
    from dew.nn.kernels.generation import numerics

    width, count = logits.shape[-1], logits.shape[-2]
    mapped, member, ids = _membership(groups, classes, where, logits.shape)
    # A member of no mapped class normalizes over nothing: it reads zeros instead, which its answer then
    # takes no part of, so neither its value nor its gradient is NaN.
    any_mapped = jnp.any(mapped, axis=-1, keepdims=True)
    shown = jnp.where(any_mapped, logits, 0.0)
    if numerics().accurate:
        member_probabilities = probabilities(shown, mapped | ~any_mapped)
    else:
        _, mass, shifted = partition(widened(shown, mapped | ~any_mapped))
        member_probabilities = shifted / mass[..., None]
    slots = jnp.where(mapped, classes, width)

    def summed(row_probabilities, row_slots):
        return jax.ops.segment_sum(row_probabilities, row_slots, num_segments=width + 1)[:width]

    rows = (-1, count, width)
    answer = jax.vmap(jax.vmap(summed))(jnp.where(mapped, member_probabilities, 0.0).reshape(rows),
                                        slots.reshape(rows))

    def window(answer, ids, member):
        size = _group_size(ids, member, answer.dtype)
        total = jax.ops.segment_sum(jnp.where(member[:, None], answer, 0.0), ids, num_segments=count + 1)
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


def group_shares(groups: jax.Array, classes: jax.Array, where: jax.Array | None = None, *,
                 dtype: jax.typing.DTypeLike = jnp.float32) -> jax.Array:
    """Each member's share of its group, `group_divergence`'s second result, from its group and classes alone
    (no logits): one over its group's size where it holds a class that maps, else zero; what a loss that
    weighs each group's divergence by its members states as its mass before any forward reads logits."""
    _, member, ids = _membership(groups, classes, where, classes.shape)

    def shared(ids, member):
        return jnp.where(member, 1.0 / jnp.maximum(_group_size(ids, member, dtype), 1.0), 0.0)

    return jax.vmap(shared)(ids, member).reshape(groups.shape)


def _membership(groups: jax.Array, classes: jax.Array, where: jax.Array | None, shape: tuple[int, ...]
                ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`group_divergence`'s members: each class a member holds that maps to a shared one (`[..., M, K]`), and
    per row of M members whether each stands in its group (it holds such a class) and its group's id there,
    the count M for one that stands in none."""
    count = shape[-2]
    held = jnp.ones(shape, bool) if where is None else jnp.broadcast_to(where, shape)
    mapped = held & (classes >= 0)
    member = ((groups >= 0) & jnp.any(mapped, axis=-1)).reshape(-1, count)
    return mapped, member, jnp.where(member, groups.reshape(-1, count), count)


def _group_size(ids: jax.Array, member: jax.Array, dtype: jax.typing.DTypeLike) -> jax.Array:
    """Each of a row's members' group's size (`_membership`'s `ids` and `member`)."""
    count = ids.shape[-1]
    sizes = jax.ops.segment_sum(member.astype(dtype), ids, num_segments=count + 1)[:count]
    return sizes[jnp.minimum(ids, count - 1)]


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


def _supported_entries(logits: jax.Array, segments: jax.Array, matched: jax.Array, count: int) -> jax.Array:
    """Each entry's derivative of its segment's supported likelihood (`supported_likelihoods`): each other
    entry's probability within its segment negated and, at the matched entry, `label_entry`'s negated, the
    others' share once it holds past a half (row 16005); an absent segment's entries and an entry of none
    0."""
    logits = widened(logits)
    peak, excess, present = segment_partition(logits, segments, count)
    # Each entry's probability within its segment, the absent segment past them none.
    held = jnp.append(present, False)[segments]
    scale = jnp.append(1 + excess, 1.0)[segments]
    shifted = jnp.where(held, logits - jnp.append(peak, 0.0)[segments], 0.0)
    probability = jnp.where(held, jnp.exp(shifted) / scale, 0.0)
    share = jax.ops.segment_sum(jnp.where(matched, probability, 0.0), segments, num_segments=count + 1)
    others = jax.ops.segment_sum(jnp.where(matched, 0.0, probability), segments, num_segments=count + 1)
    return jnp.where(held, jnp.where(matched, -label_entry(share, others)[segments], -probability), 0.0)


def supported_likelihoods(logits: jax.Array, segments: jax.Array, matched: jax.Array, count: int
                          ) -> jax.Array:
    """Each segment's matched entry's log probability within its segment of a ragged row of logits `[C]`
    (`segments` naming each entry's, `count` for an entry of none; `matched` each segment's target entry),
    `[count]`, as the sampler's own likelihood takes it (`token_log_probs`): its value `(logit - maximum) -
    log1p(excess)` (`segment_partition`), rounding at the likelihood's magnitude; its first-order reverse
    each other entry's probability negated and, at the matched entry, `label_entry`'s negated, the others'
    share once it holds past a half, never `1 - p`, which cancels there (row 16005: a recorded support's
    rescoring; `_supported_entries`); its forward mode and higher orders JAX's of the value's formula. A
    segment matching none takes its log partition negated, an absent segment's 0."""
    return _supported(count)(logits, segments, matched)


@functools.cache
def _supported(count: int):
    """`supported_likelihoods` over `count` segments, bound once a count (`derivatives.bind`'s stated
    reverse)."""
    def meaning(logits, segments, matched):
        return _supported_likelihoods(logits, segments, matched, count)

    def pulled(saved, operands, cotangent, live):
        del saved
        logits, segments, matched = operands
        entries = _supported_entries(logits, segments, matched, count) * jnp.append(cotangent, 0.0)[segments]
        return tuple(entries.astype(logits.dtype) for _ in live)
    return bind(Statement("test_the_supported_likelihoods_hold_every_order", meaning=meaning),
                Realization(meaning, pulled=pulled))


def segment_log_partition(logits: jax.Array, segments: jax.Array, count: int) -> tuple[jax.Array, jax.Array]:
    """The log partition `[count]` of each segment of a ragged row of logits `[C]` (`segment_partition`'s
    maximum plus `log1p` of its excess), and whether its maximum is finite, an absent segment's log
    partition 0. An entry's log probability is taken from `segment_partition`'s terms, not as its
    logit less this, which rounds at the logits' magnitude."""
    peak, excess, present = segment_partition(logits, segments, count)
    return jnp.log1p(excess) + peak, present
