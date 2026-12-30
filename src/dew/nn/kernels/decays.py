"""A recurrence's decays over a chunk of its tokens (docs/design/algebra.md §6.9): the exponentials of its log
decays' sums over every span (`chunk_decays`), cut where a document starts or a decay vanishes (`vanished`,
`crossed`), the pairs of tokens they weigh (`paired`, `spread`), a state's turns (`rotated`, `turned`) and a
prefix of either compensated (`compensated`). The portable route's chunk forms read them
(`recurrence_forms`), as do the walks of log-linear attention, PaTH attention, forgetting attention and a
turned call's frames (`recurrence_turned`).

Each span's decay sum is its own float32 sum, as transformers' Mamba-2 `segment_sum` takes it, one masked
cumsum, never a difference of two prefixes, which loses about 1e-6 of a deep decay (ledger 2098). A token a
reset marks (a packed document's first) takes the exponent `RESET_DECAY` in place of its own, so every decay
spanning it is zero and every other its own."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.lax import lax as lax_internal
from jax.custom_batching import custom_vmap

from dew.nn import float_bits
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.nested import nested
from dew.nn.precision import (
    accurate_exp,
    at_least_fp32,
    compensated_add,
    renormalized_add,
    rounding_alone,
    twice_scaled,
    uncontracted,
    vanishing,
)
from dew.nn.sharding import placed_like

from . import recurrence_algebra
from .recurrence_algebra import issued, portable_einsum

RESET_DECAY = -1e4
"""The exponent a reset token's decay takes in place of its own: the state entering it is multiplied by
`exp(-1e4)`, which is 0 in fp32. A token's own exponent is never positive, so every span holding a reset
sums to at most this and decays to exactly 0, and a span without one never sees it. Finite, so a span's
exponent is a difference of finite partials (an infinity less an infinity is a NaN), and a kernel's segment
sums formed as a matmul against a 0/1 triangle stay finite (an infinity times 0 is a NaN); thousands of
resets in a walk's sum stay far inside fp32's range. A reset's exponent is past `vanishing`'s, so a span's
sum takes its token as zero (`vanished`)."""


def scalar_case_batch(function: Callable, size: int, batched, *operands):
    """Front one batch axis so the dispatch can choose a single scalar branch for all its rows."""
    def front(value, mapped):
        return value if mapped else jnp.broadcast_to(value, (size, *value.shape))

    placed = jax.tree.map(front, operands, tuple(batched))
    chosen = function(*placed)
    return chosen, jax.tree.map(lambda _: True, chosen)


class Decays(NamedTuple):
    """A chunk's decays from its tokens' exponents (`chunk_decays`), each per key: `entering`, the decay from
    the chunk's start through each token, `exp(G_i)`; `to_last`, from after each token to the chunk's end,
    `exp(G_last - G_j)`; `whole`, the chunk's, `exp(G_last)`; `entering_before`, `entering`'s a token back,
    through the token before each (`exp(G_{i-1})`, one at the first); `between`, from after token `j`
    through token `i`, `exp(G_i - G_j)` for `j <= i` and zero above the diagonal, which pairs take beside
    their reads; and `between_before`, its a token back (`exp(G_{i-1} - G_j)` for `j < i`), as corrections
    reading the state a token enters read them: shifted from them, never a token's exponent taken away. Each
    one exponential, as a reference's decay is: a decay past the format's least normal flushes what it
    multiplies."""

    entering: jax.Array
    to_last: jax.Array
    whole: jax.Array
    entering_before: jax.Array
    between: jax.Array
    between_before: jax.Array


def chunk_decays(exponents) -> Decays:
    """The decays (`Decays`, `exp` of the sums) of a chunk's tokens' exponents `[C, K]`, each of a span's sum
    (`_spans`) within a segment, its own sum: every exponent taken is at most zero, so each stays finite at
    any decay, at `tokens^2 keys` elementwise work a chunk; every derivative is JAX's through them. A token
    whose exponent vanishes (`vanishing`, its decay and every decay through it zero) ends one segment and
    starts the next, taken as 0 within it, so no span's sum holds a vanished token's (a prefix holding -2**127
    twice is -inf; one holding -2**70 loses a later -1 to its rounding, its decay 1 in place of `exp(-1)`),
    and each span through one is zero."""
    live, cut = vanished(exponents)
    segments = jnp.cumsum(cut.astype(jnp.int32), axis=0)
    count = exponents.shape[0]
    below = (jnp.arange(count)[:, None] >= jnp.arange(count)[None, :])[:, :, None]
    # A span holds a vanished token where its ends lie in two segments, or its start in the first's.
    joined = below & (segments[:, None] == segments[None, :])
    pairs, prefix, suffix, total = _spans(live, joined)
    opening, ending = segments == 0, segments == segments[-1]
    # A span's exponent zero across a vanished token (`_spans`: no sum of a live span's, `exp(100)`
    # unselected infinite and its derivative's zero times it NaN), and its decay negative zero, which no
    # exponential is (`crossed`).
    between = jnp.where(joined, exp(pairs), -0.0)
    entering = _kept_decay(prefix, opening)
    return Decays(entering=entering, to_last=_kept_decay(suffix, ending),
                  whole=_kept_decay(total, opening[-1]), between=between,
                  # A token back, `entering`'s and `between`'s shifted a row: through the tokens before the
                  # reader's alone, so a key whose decay vanishes at the reader is read whole (a document's
                  # start cuts them where the walk declares its resets, `started`).
                  entering_before=shifted_back(entering, first=1.0),
                  between_before=shifted_back(between, first=-0.0))


def _spans(live, joined) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The sums of a chunk's tokens' values `live` `[C, K]` over its spans: each pair's from after token `j`
    through token `i` (`[C, C, K]`, zero outside `joined`: `i < j`, or its ends in two segments), each
    token's prefix through it, its suffix after it, and the whole. Each is its own float32 sum, a pair's its
    span's terms summed in one masked cumsum, as transformers' Mamba-2 `segment_sum` takes them, never a
    difference of two prefixes, which loses a span's sum to its prefixes' magnitude (about 1e-6 of a deep
    decay, ledger 2098): a vanished token's `live` zero, so a sum within a segment is its segment's, and a
    span across one the walk's to cut (`chunk_decays`). Its derivative is JAX's, a reverse cumsum of the
    spans' cotangents, no difference of two sums either."""
    count = live.shape[0]
    after = (jnp.arange(count)[:, None] > jnp.arange(count)[None, :])[:, :, None]
    spans = jnp.cumsum(jnp.where(after, live[:, None], 0.0), axis=0)
    return jnp.where(joined, spans, 0.0), jnp.cumsum(live, axis=0), spans[-1], jnp.sum(live, axis=0)


def started(decays: Decays, resets) -> Decays:
    """`decays` with their token-back decays (`entering_before`, `between_before`) cut at each document's
    start, `resets` `[C]` the walk's reset operand (none where None): a correction reading the state a token
    enters reads a reset's zero, where its own exponent (`RESET_DECAY`) is no mark of one, a saturated gate's
    as deep."""
    if resets is None:
        return decays
    at = jnp.asarray(resets, bool)[:, None]
    return decays._replace(entering_before=jnp.where(at, -0.0, decays.entering_before),
                           between_before=jnp.where(at[:, None], -0.0, decays.between_before))


def shifted_back(array, first):
    """`array` a token back along its first axis (row `i` its row `i - 1`), its first row `first`."""
    return jnp.concatenate([jnp.full_like(array[:1], first), array[:-1]], axis=0)


def crossed(decay: jax.Array) -> jax.Array:
    """Where a chunk's decay (`chunk_decays`') is cut: a span through a vanished token (a document's start,
    or a decay that alone underflows), or a pair's future, negative zero, which a live span's decay that
    underflows (positive zero) is not: the one reading the readout's select and the pairs' take."""
    # The sign bit read as the integer of its width's: `jnp.signbit` shifts by a constant, which a checked
    # `shard_map` refuses beside a varying decay.
    bits = jax.lax.bitcast_convert_type(decay, jnp.dtype(f"int{jnp.finfo(decay.dtype).bits}"))
    return (decay == 0) & (bits < 0)


def exp(x):
    """A decay `e^x` to fp32's rounding under every form, not the run's (`numerics.Numerics.forms`,
    `precision.accurate_exp`): the default path must meet its upstream's bound, and a v5e's default fp32 exp
    held Mamba-2's portable scan far past its float32 on a CPU and its layer cell past transformers' bound,
    where accurate the scan is near it (row 7062); a CPU's default is as accurate."""
    return accurate_exp(x)


def _kept_decay(exponent, kept) -> jax.Array:
    """`exp(exponent)` where `kept`, else a crossed decay's negative zero (`crossed`); the exponent masked
    before its exponential."""
    return jnp.where(kept, exp(jnp.where(kept, exponent, 0.0)), -0.0)


def scaled_exp(value, exponent):
    """`value` times `exp(exponent)`, `exponent` in natural units and at most 0 (a decay's: a walk's, a
    span's): one exponential to fp32's rounding (`precision.accurate_exp`), as a reference decays a value, its
    derivatives JAX's; an exponent of -inf zeroes a finite value and keeps a NaN or an infinite one NaN. The
    exponential is taken in the exponent's dtype, or in the product's where that is wider (an operand of
    another dtype, the product's as its arithmetic makes it), widened to it first: a wider value's decay in a
    16-bit exponent's dtype rounded to zero a factor its product keeps (the 2026-11-27 audit's K01)."""
    exponent = exponent if isinstance(exponent, jax.Array) else jnp.asarray(exponent)
    held = value if isinstance(value, jax.Array) else jnp.asarray(value)
    if held.dtype != exponent.dtype:
        # The product's own type (`_by_exp`: a TPU's exponential strong, a weak pair of one dtype keeping
        # it, which `jnp.result_type` reads as the current default's), its real lane: the exponent stays real.
        product = jnp.finfo(jax.eval_shape(_by_exp, held, exponent).dtype).dtype
        if product.itemsize > exponent.dtype.itemsize:
            # Weak where the exponent is: its factor's type in the product is the parent's.
            exponent = lax_internal._convert_element_type(exponent, product,
                                                          weak_type=jax.typeof(exponent).weak_type)
    return _by_exp(value, exponent)


def _by_exp(value, exponent):
    """`value` by `exponent`'s exponential (`scaled_exp`'s product): the type it has (one callable, so its
    type trace is reused)."""
    return value * accurate_exp(exponent)


def span_decays(exponents) -> jax.Array:
    """`exponents` `[T, K]`'s decays of the spans after token `j` through token `i`, `[T, T, K]`, zero above
    the diagonal (`chunk_decays`' `between`): compensated within each segment, a vanished token ending one,
    so no span's sum holds a -2**70 or two -2**127."""
    return chunk_decays(exponents).between


def vanished(exponents) -> tuple[jax.Array, jax.Array]:
    """`(live, cut)` of `exponents` (decays' natural logarithms): `live` the exponents with each vanished
    token's (`precision.vanishing`'s threshold: its decay zero) set to 0, and `cut` where a span restarts, at
    each vanished token. A prefix sums `live` and restarts at a `cut`, and a span reaching through a cut is
    zero, so no sum holds a vanished token's (two of -2**127 summed are -inf; one of -2**70 loses a later -1
    to its rounding). The one reading of the threshold: a chunk's spans (`chunk_decays`), a log-linear walk's
    levels and a turned call's turns' gradient (`recurrence_turned`) go through it, where three copies of it
    left the turned gradient's prefixes summing vanished tokens (row 8426)."""
    cut = exponents <= vanishing(exponents.dtype)
    return jnp.where(cut, 0.0, exponents), cut


@functools.partial(nested, static_argnames=("axis", "reverse", "wrap", "chunk"), inline=True)
def compensated(values, *, low=None, axis: int = 0, reverse: bool = False, restarts=None,
                wrap: Callable | None = None, chunk: int | None = None) -> tuple[jax.Array, jax.Array]:
    """`values`' inclusive prefix sums along `axis` (suffix sums where `reverse`), each a float and its
    rounding error (a compensated scan), each restarting where `restarts` holds (a segmented scan: an
    element of it the first of its segment's, in either direction: a suffix sums to its segment's last).
    `low`, where given, is each value's own low part, the values then double floats themselves (an exact
    product's pair, `two_product`: Mamba-3's turns). Each pair joined renormalized (`renormalized_add`), the
    hand math's sum: a pair left unrenormalized held a residual that a product XLA:CPU fused into its sum (a
    rated decay's `rate * beta`, an FMA) had left wrong, 1.5e-5 off a 16-token prefix (row 1966).
    A nested program (`dew.nn.nested`), traced once for its arguments' types within a trace: the associative
    scan otherwise traces its protected additions afresh at every level on every call, each chunk's walked
    sum among them. `wrap`, where given, maps each sum of two pairs to an equal one modulo its period (an
    angle less its whole turns, `recurrence_turned`'s frames). `chunk`, where given, walks the
    prefixes in chunks of that many elements (`_chunk_walked`), every element read once, where an associative
    scan reads each at every level (Mamba-3's frames took a step past its kernels on a GH200 so, row
    7402): prefixes alone, a reverse scan's none."""
    low = jnp.zeros_like(values) if low is None else low
    # The segmentation broadcast to the values and placed as they are (`placed_like`): every selection
    # between sums reads flags placed as its sums are, where flags typed whole (a document's starts, Mamba-3's
    # frames') met sums an Explicit axis splits (a gathered loop's rows) and the selection refused them.
    if restarts is not None:
        restarts = placed_like(jnp.broadcast_to(jnp.asarray(restarts, bool), jnp.shape(values)), values)
    # Each value read as one where it is made (`uncontracted`, or its additions marked to round alone), once:
    # the scan's partial sums are its additions', which its combine reads unfenced (`renormalized_add`), where
    # a fence at every level split its fusions (row 8498). A wrapped sum is no addition's, so a scan that
    # wraps its sums fences each combine's (`compensated_add`).
    with rounding_alone():
        (values,) = uncontracted(values)

    def renormalized(left, right):
        with rounding_alone():
            return renormalized_add(left, right)

    joined = renormalized if wrap is None else (lambda left, right: wrap(compensated_add(left, right)))
    if chunk is not None:
        if reverse:
            raise ValueError("compensated's chunk walks prefixes alone: a reverse scan takes chunk=None")
        return _chunk_walked(values, low, axis, restarts, joined, chunk)

    def combine(left, right):
        summed = joined(left[:2], right[:2])
        if restarts is None:
            return summed
        # Where the right part restarts, the left's sums are not its segment's.
        kept = right[2]
        return (jnp.where(kept, right[0], summed[0]), jnp.where(kept, right[1], summed[1]),
                left[2] | right[2])

    if restarts is None:
        return lax.associative_scan(combine, (values, low), reverse=reverse, axis=axis)
    if reverse:
        # A reverse scan combines its elements from the last, so a segment restarts there at its last
        # element: the one before each segment's first, and the last of all (none of an empty axis).
        before = (slice(None),) * (axis % jnp.ndim(restarts))
        restarts = jnp.concatenate([restarts[(*before, slice(1, None))],
                                    jnp.ones_like(restarts[(*before, slice(0, 1))])], axis=axis)
    high, low, _ = lax.associative_scan(combine, (values, low, restarts), reverse=reverse, axis=axis)
    return high, low


def _chunk_walked(values, low, axis: int, restarts, joined: Callable,
                  chunk: int) -> tuple[jax.Array, jax.Array]:
    """`compensated`'s prefixes walked in chunks of `chunk` elements along `axis`, each pair `joined` to the
    next: each chunk's own a walk of its elements, each chunk's entering the walk of the chunks' ends, a
    segment's first (`restarts`) starting its sums from zero within its chunk and the chunks' walk from its
    chunk's end. Each sum the walks carry starts from zeros made like the values they sum (`zeros_like`), and
    an absent segmentation is false like them too (a given one placed as they are, `compensated`): a carry
    typed as its terms where they lie split (rows an Explicit mesh axis places), where fresh zeros typed
    whole met a step's sum typed as its terms and the scan refused them."""
    restarts = jnp.zeros_like(values, dtype=bool) if restarts is None else restarts
    values, low, restarts = (jnp.moveaxis(x, axis, 0) for x in (values, low, restarts))
    length, rest = values.shape[0], values.shape[1:]
    if length == 0:
        return jnp.moveaxis(values, 0, axis), jnp.moveaxis(low, 0, axis)
    pad = (-length) % chunk
    chunks = (length + pad) // chunk

    def laid(x):
        x = jnp.pad(x, [(0, pad)] + [(0, 0)] * len(rest))
        return jnp.moveaxis(jnp.reshape(x, (chunks, chunk, *rest)), 1, 0)

    def within(total, token):
        value, part, restart = token
        total = tuple(jnp.where(restart, jnp.zeros((), each.dtype), each) for each in total)
        total = joined(total, (value, part))
        return total, total

    tokens, flags = laid(values), laid(restarts)
    zero = jnp.zeros_like(tokens[0])
    _, local = lax.scan(within, (zero, zero), (tokens, laid(low), flags))

    def across(entering, end):
        sums, broke = end
        leaving = joined(entering, sums)
        return tuple(jnp.where(broke, e, part) for e, part in zip(sums, leaving, strict=True)), entering

    ends = tuple(part[-1] for part in local)
    entering = jnp.zeros_like(ends[0][0])
    _, offsets = lax.scan(across, (entering, entering), (ends, jnp.any(flags, axis=0)))
    seen = jnp.cumsum(flags.astype(jnp.int32), axis=0) > 0
    summed = joined(local, tuple(part[None] for part in offsets))
    high, low = (jnp.where(seen, part, whole) for part, whole in zip(local, summed, strict=True))

    def unlaid(part):
        return jnp.moveaxis(jnp.reshape(jnp.moveaxis(part, 0, 1), (chunks * chunk, *rest))[:length], 0, axis)

    return unlaid(high), unlaid(low)


def rotated(x, cos, sin, *, axis: int = -1):
    """`x` with each adjacent pair `(2j, 2j + 1)` of its first `2 A` entries along `axis`, the complex number
    `x_2j + i x_2j+1`, multiplied by `cos_j + i sin_j` (`cos`, `sin` `[..., A]`, broadcast against `x`'s pairs
    with `axis` moved last), the rest as given: a turned state's rotation (`Hooks.turns`), RoPE's adjacent
    pairs' arithmetic (`dew.nn.rope.rotate`) as a kernel's body runs it (`kernel`), on every pair's row at
    once."""
    from dew.nn import rope

    moved = jnp.moveaxis(x, axis, -1)
    pairs = cos.shape[-1]
    rows = moved.reshape(-1, moved.shape[-1])
    cos, sin = (jnp.broadcast_to(part, (*moved.shape[:-1], pairs)).reshape(-1, pairs) for part in (cos, sin))
    return jnp.moveaxis(rope.rotate(rows, cos, sin, pairs="adjacent", kernel=True).reshape(moved.shape), -1,
                        axis)


def turned(x, turn, *, axis: int = -1):
    """`x` turned by `turn` `[..., A]` (`Hooks.turns`): each of its first `A` pairs along `axis` times
    `e^{-i turn}`, `(a, b) -> (a cos + b sin, b cos - a sin)` (`rotated`), at any size of turn its
    backend's sine and cosine take (their full-range reduction)."""
    return rotated(x, jnp.cos(turn), -jnp.sin(turn), axis=axis)


def within_pi(turns):
    """Each turn as an angle within pi of zero (a turned call's frames take them so,
    `recurrence_turned.frames`): itself where it is, else read back from its rotation (`atan2` of
    its sine and cosine, their backend's full-range reduction), so a prefix of them stays within its `n pi`
    however far a turn reaches. Summed whole, a turn of 2^26 left every later prefix 2.4e-7 radians off, a
    double float's precision there (the chunk's final state past the token scan's worst row); taken off
    by 2 pi's float32 pair, a turn of 2^127 overflowed its product's split (NaN), and one of 2^50 drifted
    7.7 radians by the pair's own rounding."""
    return jnp.where(jnp.abs(turns) <= np.pi, turns, jnp.arctan2(jnp.sin(turns), jnp.cos(turns)))


def rotation(high, low=None) -> tuple[jax.Array, jax.Array]:
    """`(cos, sin)` of the angle `high + low` (a double float, a chunk's prefix of turns within pi of zero,
    `within_pi`), the rotation by it composed of its two parts' (`e^{i hi} e^{i lo}`), each unit: read as
    `cos(high) - low sin(high)`, a low part past a radian left the rotation's magnitude 1.41. An angle of
    one part (`low` None, a plain prefix's) its own sine and cosine alone."""
    cos, sin = jnp.cos(high), jnp.sin(high)
    if low is None:
        return cos, sin
    cos_low, sin_low = jnp.cos(low), jnp.sin(low)
    return cos * cos_low - sin * sin_low, sin * cos_low + cos * sin_low


def paired(left, right, between, role: str = "scores", *, apart: int = 0, back: bool = False,
           stride: int = 1):
    """Each pair's decayed contraction over keys, `sum_k left_ik right_jk between_ijk` `[C, C]`: a decay a
    key dimension's over the pairs' every key; a scalar decay's (`between` `[C, C, 1]`) the keys' product
    decayed after it, `(left right^T) between`, issued as `role` (`recurrence_algebra.issued`), which spans
    no `[C, C, K]` tensor (Qwen3.5-27B's derived forward paid for spanning it on an H100). A per-key decay's
    pairs factor around each sub-chunk's reference (`_factored`): a product of the rows decayed to it by the
    keys decayed from it, the diagonal sub-chunks' alone elementwise. A pair no decay joins (`between` zero,
    a token's future) is zero, selected, not multiplied: its product, or its cotangent, may be infinite near
    float32's largest (a future corrected write's), whose product by a zero decay is NaN in every query's
    gradient the pair reads (the chunked op's reverse mode, near the largest) and in the decays'. A pairing
    `apart` by groups of that many tokens pairs no two of one group (`j // apart < i // apart`: a gram's own
    token, a group of one; a readout's group, `Hooks.ranks`). A pair is out where its decay is crossed
    (`crossed`), not where it rounds to zero: a live pair's that underflows reads a NaN as the recurrence
    does, and any other product as zero (`_kept`). Decays a token `back` (`Decays.between_before`) factor
    as `_factored` states. A strided readout's `left` (`stride`, every `stride`-th update reading) pairs
    with every update's `right` through the chunk's whole `between` `[C, C, d]`, its rows the reading
    updates' (`read_at`): a scalar decay's taken there, a per-key decay's keeping their own reference
    rows (`_factored`), whatever the keys' width."""
    joined = between
    if apart:
        rows = jnp.arange(between.shape[0])[:, None] // apart
        columns = jnp.arange(between.shape[1])[None, :] // apart
        joined = jnp.where((rows > columns)[:, :, None], between, -0.0)
    read = read_at(joined, stride)
    active = jnp.any(~crossed(read), axis=-1)
    if between.shape[-1] == 1:
        products = jnp.where(active, issued(role, left, right.T), 0.0)
        return _kept(products, read, ~jnp.isnan(products))[..., 0] * read[..., 0]
    return jnp.where(active, _factored(left, right, between, joined, back=back, stride=stride), 0.0)


def read_at(rows, stride: int):
    """A chunk's `rows` (its updates', the first axis) a strided readout reads at (`stride`: every
    `stride`-th update, the last of each group), all of them at a stride of one."""
    return rows if stride == 1 else rows[stride - 1::stride]


def _ordinary_pairs(left, right, decay, after) -> jax.Array:
    """One group's pairs by a dot of its decayed factors, as a reference forms them: a decayed factor that
    flushes is the reference's flush."""
    if after is None:
        return portable_einsum("...ik,...ijk->...ij", left, right[..., None, :, :] * decay)
    return portable_einsum("...ik,...jk->...ij", left * decay, right * after)


def _meant_pairs(left, right, decay, after) -> jax.Array:
    """One group's pairs as the walk means them: the dot of its factors' finite parts, a crossed key's term
    zero, selected (`crossed`), so a NaN or infinite factor beside a reset reaches no derivative, and a live
    +0 decay multiplies as it is."""
    def finite(x):
        return jnp.where(jnp.isfinite(x), x, 0.0)

    if after is None:
        decayed = jnp.where(crossed(decay), 0.0, finite(right)[..., None, :, :] * decay)
        return portable_einsum("...ik,...ijk->...ij", finite(left), decayed)
    first, second = (jnp.where(crossed(scale), 0.0, finite(factor) * scale)
                     for factor, scale in ((left, decay), (right, after)))
    return portable_einsum("...ik,...jk->...ij", first, second)


def _row_power(x: jax.Array) -> jax.Array:
    """Each row's power of two of its largest finite magnitude along its last axis (kept), one where that is
    no normal float: the scale a rescued pair's factor is taken by (`_rescued_pairs`), exact."""
    largest = jax.lax.stop_gradient(jnp.max(jnp.where(jnp.isfinite(x), jnp.abs(x), 0.0), axis=-1,
                                            keepdims=True))
    normal = largest >= jnp.finfo(x.dtype).tiny
    power = float_bits.exact_power2(jnp.where(normal, float_bits.binade_of(largest), 0), x.dtype)
    return jnp.where(normal, power, jnp.ones_like(power))


def _rescued_pairs(left, right, decay, after) -> jax.Array:
    """One group's pairs where a dot passed the format before its terms cancelled: each row of each factor by
    its largest's power of two (`_row_power`), the products summed (a crossed key's none, `crossed`), the
    powers applied again in turn, so a pair overflows only where its value does."""
    if after is None:
        first, second, cut = left, right, crossed(decay)
    else:
        first, second = left * decay, right * after
        cut = crossed(decay)[..., :, None, :] | crossed(after)[..., None, :, :]
    rows, columns = _row_power(first), _row_power(second)
    terms = (first / rows)[..., :, None, :] * (second / columns)[..., None, :, :]
    if after is None:
        terms = terms * decay
    summed = jnp.sum(jnp.where(cut, 0.0, terms), axis=-1)
    return summed * rows * jnp.swapaxes(columns, -1, -2)


@custom_vmap
def _pair_dispatch(*groups):
    ordinary = tuple(_ordinary_pairs(*group) for group in groups)
    # A dot can overflow one channel before another cancels it: its nonfinite entries alone take the rescued
    # sum (`_rescued_pairs`), every group's formed at once where any is nonfinite, the default's finiteness.
    nonfinite = functools.reduce(jnp.logical_or, (jnp.any(~jnp.isfinite(pairs)) for pairs in ordinary))
    rescued = lax.cond(nonfinite, lambda: tuple(_rescued_pairs(*group) for group in groups),
                       lambda: ordinary)
    return tuple(jnp.where(jnp.isfinite(pairs), pairs, kept)
                 for pairs, kept in zip(ordinary, rescued, strict=True))


_pair_dispatch.def_vmap(functools.partial(scalar_case_batch, _pair_dispatch))


def _meant_groups(*groups) -> tuple:
    """Each group's pairs as the walk means them (`_meant_pairs`): the pairs' meaning, its derivatives the
    dots' own."""
    return tuple(_meant_pairs(*group) for group in groups)


portable_pairs = bind(Statement("test_a_decayed_pair_holds_its_derivatives", meaning=_meant_groups),
                      Realization(_pair_dispatch))
"""Pairs `sum_k left_ik right_jk decay_ijk` (or `left_ik decay_ik right_jk after_jk` where `after` is
given) of each of its groups `(left, right, decay, after)`, a tuple of each group's: a dot of the decayed
factors, its nonfinite entries rescued with a crossed key's terms out (`_rescued_pairs`); its derivatives
the meant dots' (`_meant_pairs`)."""


def _factored(left, right, between, joined, *, back: bool = False, stride: int = 1):
    """A per-key decay's pairs `sum_k left_ik right_jk between_ijk` over update-space `SUB` tiles
    (`recurrence_algebra.SUB`), keeping exact reference rows `p = first * SUB - 1` for `stride > 1` so no
    strided tile shifts a decay boundary into early underflow, while enumerating only emitting queries."""
    rows_count, cols_count = left.shape[0], right.shape[0]
    work = at_least_fp32(jnp.result_type(left, right, joined))
    if rows_count == 0:
        return jnp.zeros((0, cols_count), work)
    sub = recurrence_algebra.SUB
    blocks = -(-cols_count // sub)
    pad_cols = blocks * sub - cols_count
    if pad_cols:
        right = jnp.pad(right, ((0, pad_cols), (0, 0)))
        between, joined = (jnp.pad(x, ((0, pad_cols), (0, pad_cols), (0, 0)), constant_values=-0.0)
                            for x in (between, joined))
    if stride == 1:
        if pad_cols:
            left = jnp.pad(left, ((0, pad_cols), (0, 0)))
        sub_rows, active, tile_counts = sub, list(range(blocks)), [sub] * blocks
        own_left = left.reshape(blocks, sub, left.shape[-1])
        row_positions: list = [slice(first * sub, (first + 1) * sub) for first in range(blocks)]
    else:
        sub_rows = -(-sub // stride)
        spans = [(f, rs) for f in range(blocks)
                 if (rs := range((f * sub) // stride, min(rows_count, ((f + 1) * sub) // stride)))]
        active, tile_counts = [f for f, _ in spans], [len(rs) for _, rs in spans]
        row_positions = [[r * stride + stride - 1 for r in rs] for _, rs in spans]
        left_pad = jnp.concatenate([left, jnp.zeros((1, left.shape[-1]), left.dtype)], axis=0)
        own_left = jnp.stack([left_pad[jnp.asarray([*rs, *([rows_count] * (sub_rows - len(rs)))], jnp.int32)]
                              for _, rs in spans])
    own_right = right.reshape(blocks, sub, right.shape[-1])
    diag_right = own_right if len(active) == blocks else own_right[jnp.asarray(active, jnp.int32)]
    earlier = [(pos, first, start) for pos, first in enumerate(active) for start in range(first)]

    def row_slice(x, pos):
        where = row_positions[pos]
        if isinstance(where, slice):
            return x[where]
        taken = x[jnp.asarray(where, jnp.int32)]
        return jnp.pad(taken, ((0, sub_rows - len(where)), *((0, 0) for _ in range(x.ndim - 1))),
                       constant_values=-0.0)

    decay = jnp.stack([row_slice(joined, pos)[:, first * sub:(first + 1) * sub]
                       for pos, first in enumerate(active)])
    groups: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]] = [
        (own_left, diag_right, decay, None)]
    if earlier:
        rows = jnp.stack([own_left[pos] for pos, _, _ in earlier])
        keys = jnp.stack([own_right[start] for _, _, start in earlier])
        before = jnp.stack([row_slice(between, pos)[:, first * sub - 1] for pos, first, _ in earlier])
        after = jnp.stack(
            [between[first * sub - 1 + back, start * sub:(start + 1) * sub] for _, first, start in earlier])
        groups.append((rows, keys, before, after))
    diagonal, *off = portable_pairs(*(tuple(None if x is None else x.astype(work) for x in group)
                                      for group in groups))
    off = off[0] if earlier else []
    placed = {(first, start): index for index, (_, first, start) in enumerate(earlier)}
    zeros = jnp.zeros((sub_rows, sub), work)
    blocks_out = [jnp.concatenate([off[placed[first, start]] if start < first else
                                   diagonal[pos] if start == first else zeros
                                   for start in range(blocks)], axis=1)[:tile_counts[pos]]
                  for pos, first in enumerate(active)]
    return jnp.concatenate(blocks_out, axis=0)[:rows_count, :cols_count]


def spread(readers, values, keys, between, *, weights=None, issue: Callable | None = None, stride: int = 1):
    """Each token's earlier writes read along the state's values and decayed to it along its keys, `sum_{j <=
    i} (readers_i . values_j) keys_jk between_ijk` `[C, K]`: the reads a product `issue` makes (`scores`; the
    portable math's where None, `recurrence_algebra.issued`), a pair no decay joins (a token's future, or one
    through a vanished decay) selected out. `weights` `[C, C]`, each pair's read multiplied before it is
    applied (log-linear's level weights, kernel-templates.md Appendix B), none where None. A strided
    readout's `readers` (`stride`, `paired`'s) read through the chunk's whole `between`. A scalar decay's
    pairs decay the reads, then a product applies them; a decay a key dimension's factor around each
    sub-chunk's reference as `_factored`'s (`recurrence_algebra.SUB`): an earlier sub-chunk's keys decayed to
    the reference `p` before the row's sub-chunk and read, the row's decay from it after, each factor at most
    1; a sub-chunk's own pairs elementwise over its keys.

    A read that overflows, formed before its decay (the token order's, row 5426's contract), reads zero
    through a decay that underflows to zero, each key's by the pair's whole decay at that key (`_kept`): the
    term the recurrence decays to its range there, which float32's scores-then-decay order cannot form,
    where infinity times that zero was NaN (rows 9547 and 9631). A NaN read reads NaN."""
    issue = issue or issued
    read = read_at(between, stride)
    active, scalar = jnp.any(~crossed(read), axis=-1), between.shape[-1] == 1
    reads = jnp.where(active, issue("scores", readers, values.T), 0.0)
    if scalar:
        # Out before a weight multiplies it: an overflowing product times a level's zero weight is NaN.
        reads = _kept(reads, read, ~jnp.isnan(reads))[..., 0]
    if weights is not None:
        reads = reads * weights
    if scalar:
        return issue("apply", reads * read[..., 0], keys)
    return each_decayed(reads, keys, between, stride=stride)


def each_decayed(reads, rows, between, *, stride: int = 1):
    """`sum_{j <= i} reads_ij rows_jk between_ijk` `[R, K]`: pairs' reads `[R, C]` applied to the earlier
    tokens' `rows` `[C, K]`, each column decayed to the reader by its own `between` `[C, C, K]` (`spread`'s
    keys, a weighed readout's values along a decay across them), a strided readout's reader `i` at update
    `i stride + stride - 1` (`paired`'s `stride`), factored around each sub-chunk's reference
    (`recurrence_algebra.SUB`): an earlier sub-chunk's rows decayed to the reference `p` before the row's
    sub-chunk and read a column at a time, the row's decay from it after, each factor at most 1, which keeps a
    pair whose whole decay underflows; an overflowed read zero at each column its whole decay underflows
    (`_kept`)."""
    count = rows.shape[0]
    sub = recurrence_algebra.SUB
    found = []
    for first in range(0, count, sub):
        end = min(first + sub, count)
        own = slice(first, end)
        # The sub-chunk's readers, by their own row and by the update they read at.
        readers = slice((first + stride) // stride - 1, end // stride)
        reading = slice((first + stride) // stride * stride - 1, end, stride)
        if readers.start >= readers.stop:
            continue
        mine = reads[readers, own]
        row = _summed_pairs(_kept(mine, between[reading, own], jnp.isinf(mine)), rows[own],
                            between[reading, own])
        if first:
            # The earlier sub-chunks' rows decayed to the reference before the row's sub-chunk, each pair's
            # read then the row's decay from the reference, each factor at most 1.
            reference, earlier = first - 1, reads[readers, :first]
            kept = _kept(earlier, between[reading, :first], jnp.isinf(earlier))
            row = row + _summed_pairs(kept, rows[:first] * between[reference, :first],
                                      between[reading, reference][:, None, :])
        found.append(row)
    return jnp.concatenate(found, axis=0)


def _summed_pairs(reads, rows, decays):
    """`sum_j reads_ijk rows_jk decays_ijk` `[R, K]`, each pair's product formed before the sum in the order
    whose intermediate is finite (`precision.twice_scaled`): its read times its row, or times its
    decay first, so a pair's term overflows only where it does. Its rows read and summed first, two reads of
    2^127 under a decay of 1/4 to the reader summed past the largest before it, where each pair's term is
    2^125 (row 9029)."""
    return jnp.sum(twice_scaled(reads, rows[None], decays), axis=1)


def _kept(reads, between, dropped):
    """Pairs' reads `[R, C]` a key at a time `[R, C, K]`, each of `dropped` `[R, C]` zero where that key's
    decay (`between` `[R, C, K]`, a scalar decay's `K` one) is zero, selected before the decay multiplies it:
    a live pair's decay that underflows (`crossed`'s positive zero) weighs its read to zero, which, formed
    before that decay, may overflow, infinity times zero (a query's and a key's 2^70 under decays of
    exp(-160)). A scalar decay's pairs drop every read but a NaN, which reads NaN as the recurrence's; a
    decay a key's the overflowed reads alone, each key's other reads its factors' product, which its whole
    decay loses (row 9549), across a sub-chunk too, where a read
    zeroed only at a decay zero at every key was NaN at a key whose decay alone was (row 9631)."""
    return jnp.where(dropped[..., None] & (between == 0), 0.0, reads[..., None])
