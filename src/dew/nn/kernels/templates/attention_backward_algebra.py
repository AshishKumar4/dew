"""The attention backward's declared algebra (docs/design/algebra.md §6.9) and its derived forms, which its
mainloops compute by: a backward tile's softmax cotangents (`softmax_cotangents`, `derived_cotangents`),
each mainloop's backward launch's, and the whole backward's gradients walked over key or query tiles
(`softmax_gradients`, `backward_declaration`, `derived_backward`). The template's own forms are
`attention_algebra`'s."""

import functools

import jax
import jax.numpy as jnp

from dew.algebra import SATURATION, derive, softmax_law, walks
from dew.algebra.forms import Derived
from dew.nn.float_bits import stored_zero
from dew.nn.kernels.templates import attention_algebra as algebra, attention_gradient as gradient
from dew.nn.kernels.templates.attention import LOG2E, REFERENCE_PRECISION
from dew.nn.precision import float32_einsum


def _per_query(x, keys_first: bool):
    return x[None, :] if keys_first else x[:, None]


def _softmax_weights(logits, peak, total, *, keys_first: bool = False,
                     how: algebra.Recompute = algebra.PLAIN, accurate: bool = False,
                     inverted: bool = False):
    """Return `(e, weights, over)` for `softmax_weights` and `softmax_cotangents`."""
    e = gradient.below(logits, _per_query(peak if accurate or inverted else gradient.safe_peak(peak),
                                          keys_first), how, safe=not accurate)
    over = _per_query(total if inverted else 1.0 / jnp.where(total == 0, 1.0, total), keys_first)
    return e, e * over, over


def softmax_weights(logits, peak, total, *, keys_first: bool = False,
                    how: algebra.Recompute = algebra.PLAIN, accurate: bool = False,
                    inverted: bool = False):
    """A backward tile's unnormalized and normalized attention weights (`softmax_cotangents`'s first half):
    depends on `logits`, `peak`, and `total` alone, so `S`'s softmax can run while `dP = dO Vᵀ` is in
    flight (`attention_mosaic_fused._overlapped_fused_step`). When `inverted` is True, `peak` is
    already sanitized (`gradient.safe_peak` in the fast form) and `total` is already `1 / where(total == 0,
    1, total)`, hoisted out of query-walked inner loops."""
    e, weights, _ = _softmax_weights(logits, peak, total, keys_first=keys_first, how=how,
                                     accurate=accurate, inverted=inverted)
    return e, weights


def folded_rows(peak, total, anchor, delta, *, peak_scale: float) -> tuple[jax.Array, jax.Array]:
    """Each query's two statistics in the folded fast form (`folded_weights`, `folded_cotangents`), from the
    forward's four: its log2 normalizer `L = m a log2(e) + log2(T)` (`a`, `peak_scale`, the peak's scale
    into the scaled products' units; +inf where the query saw nothing, `gradient.safe_peak`, so its weights
    are 0) and its centre `D = c + (D - c)` about its anchor `c`, summed once a row."""
    safe_total = jnp.where(stored_zero(total), jnp.float32(1.0), total)
    normalizer = gradient.safe_peak(peak) * jnp.float32(peak_scale * LOG2E) + jnp.log2(safe_total)
    return normalizer, anchor + delta


def beyond_fold(peak, total, *, peak_scale: float) -> jax.Array:
    """Whether any query that saw a key holds a log2 normalizer `folded_rows` leaves past the fold's exact
    reach, `|m a log2(e)| + log2(T)` at `FOLD_REACH` or past it (or not finite): there its rounding, half an
    ulp of a normalizer past 2^16 at least 2^-8, can lift `s k - L` above 0 by more than a weight's error,
    and past 2^24 overflow its exponential, so the call's backward takes the 4-statistic form."""
    seen = ~stored_zero(total)
    reach = (jnp.abs(peak * jnp.float32(peak_scale * LOG2E))
             + jnp.log2(jnp.where(seen, total, jnp.float32(1.0))))
    return jnp.any(seen & ~(reach < algebra.FOLD_REACH))


def folded_weights(products, normalizer, seen=None, *, multiplier: float, keys_first: bool = False):
    """The folded fast form's normalized weights (`folded_rows`), FlashAttention's: `exp2(s k - L)` from the
    tile's raw products `s`, `k` the call's scale times `log2(e)` and `L` each query's log2 normalizer, 0
    where `seen` masks the tile; one fused multiply-add and an exponential an element, the mask past the
    multiply-add so nothing falls between its product and its sum. The 4-statistic form
    (`softmax_weights`: the accurate form's and a hooked call's) keeps an exact largest weight of 1; this
    rounds `s k - L` once."""
    exponent = products * jnp.float32(multiplier) - _per_query(normalizer, keys_first)
    return jnp.exp2(gradient.where_seen(seen, exponent, -jnp.inf))


def folded_cotangents(weights, products, centre, seen=None, *, keys_first: bool = False):
    """The folded fast form's score cotangents (`folded_rows`), FlashAttention's: `P (dP - D)` about each
    query's centre `D` (its anchor and the anchor's residual summed once a row), zero where unseen."""
    return gradient.where_seen(seen, weights * (products - _per_query(centre, keys_first)), 0.0)


def softmax_from_weights(weights, products, anchor, delta, seen=None, at_anchor=None, *,
                         keys_first: bool = False):
    """Undropped fast-form score cotangents from normalized `weights` and `dP` (`products`)
    (`softmax_cotangents`'s second half, runnable while `dV = Pᵀ dO` is in flight): the softmax law's
    cotangent (`softmax_law.cotangent`) of the weights' cotangent `dP` about the anchor `c`, its inner product
    the residual rows' `D - c` (`delta`), the keys of a row never held together."""
    score = _score(weights, products, anchor, delta, keys_first, at_anchor)
    return gradient.where_seen(seen, score, 0.0)


def _score(weights, products, anchor, delta, keys_first, at_anchor, over=None):
    centred = products - _per_query(anchor, keys_first)
    if at_anchor is not None:
        # Only dP_c - c is identically zero. Its score cotangent still includes -p_c * (D - c).
        centred = jnp.where(at_anchor, 0.0, centred)
    return softmax_law.cotangent(weights, centred, inner=_per_query(delta, keys_first), over=over)


def softmax_cotangents(logits, products, peak, total, anchor, delta, keep=None, seen=None, at_anchor=None,
                       *, keys_first: bool = False, how: algebra.Recompute = algebra.PLAIN,
                       accurate: bool = False, inverted: bool = False):
    """A backward tile's softmax algebra (`derived_cotangents`): each query's
    unnormalized weights `e = exp(s - m)` from its `logits` (the hooked, scaled logits the template forms,
    natural, -inf where unseen) at its maximum `peak` (at least the least finite where it saw nothing), those
    weights over its denominator `total` (`T`, 1 where it saw nothing), and its score cotangents
    `e ((dP - c) - (D - c)) / T` about its anchor `c` (`anchor`, `D - c` its `delta`, the reference's order)
    with its products `dP = dO Vᵀ` times the dropout multipliers `keep` where the call drops, zero where the
    tile's mask `seen` says its query sees no key (`where_seen`: an empty query's weight is
    0 while its product may overflow, `0 * inf`); the tile's queries its rows, or its columns where it holds
    its keys first (`Coords.keys_first`). Its weights recomputed in the forward's units (`how`, the
    template's own `gradient.below`: raw products' difference scaled after it, an exact largest weight of 1),
    the fast form's maximum safe where a query saw nothing (`gradient.safe_peak`); the `accurate` form's
    maximum taken as given and its anchor key's own `dP - c` exactly 0 where `at_anchor` marks it."""
    e, weights, over = _softmax_weights(logits, peak, total, keys_first=keys_first, how=how,
                                        accurate=accurate, inverted=inverted)
    dropped = gradient.dropped_products(products, keep)
    scaled = accurate or at_anchor is not None

    def scored(factor: float | None = None):
        left, centre, shift = (dropped, anchor, delta) if factor is None else (
            dropped * factor, anchor * factor, delta * factor)
        return _score(e if scaled else weights, left, centre, shift, keys_first, at_anchor,
                      over if scaled else None)

    # Fast Mosaic reuses normalized `weights` (FlashAttention's order); anchored/accurate forms scale by
    # `over` after subtracting `delta` so subnormal weights `e / T` do not underflow non-zero cotangents.
    cotangents = scored()
    if keep is not None:
        # Guard against fp32 overflow in `(dP - c) - (D - c)` on dropped rows by retrying at 1/4 scale.
        quartered = scored(0.25)
        cotangents = jnp.where(algebra.finite(cotangents), cotangents, quartered * 4.0)
    return e, weights, gradient.where_seen(seen, cotangents, 0.0)

@functools.cache
def derived_cotangents(keys_first: bool, dropped: bool, masked: bool, how: algebra.Recompute = algebra.PLAIN,
                       accurate: bool = False, anchored: bool = False, inverted: bool = False) -> Derived:
    """The backward tile's derived softmax algebra (`softmax_cotangents`' forms, the fast class): each
    mainloop's backward launch forms its
    tile's products and logits and takes its weights and score cotangents from these forms, its mask an
    operand where the tile has one (`masked`), in the recomputation's units (`how`) and the `accurate`
    form's, its anchor keys' mask an operand there and where a fast form's mainloop holds the anchor's own
    term exactly 0 as its hand form does (`anchored`: portable's and Triton's, not Mosaic's FA3 math)."""
    tile = ("keys", "rows") if keys_first else ("rows", "keys")
    axes = {"logits": tile, "products": tile, "peak": ("rows",), "total": ("rows",), "anchor": ("rows",),
            "delta": ("rows",), **({"keep": tile} if dropped else {}), **({"seen": tile} if masked else {}),
            **({"at_anchor": tile} if accurate or anchored else {})}
    declared = functools.partial(softmax_cotangents, keys_first=keys_first, how=how, accurate=accurate,
                                 inverted=inverted)
    return walks.derive(derive.Reduction(declared, axes, walked="keys", exponent="e"), accurate=accurate,
                         saturation=SATURATION)

@functools.cache
def derived_weights(keys_first: bool, how: algebra.Recompute = algebra.PLAIN,
                    accurate: bool = False, inverted: bool = False) -> Derived:
    """Derived form of `softmax_weights` (`derived_cotangents`'s first half)."""
    tile = ("keys", "rows") if keys_first else ("rows", "keys")
    axes = {"logits": tile, "peak": ("rows",), "total": ("rows",)}
    declared = functools.partial(softmax_weights, keys_first=keys_first, how=how, accurate=accurate,
                                 inverted=inverted)
    return walks.derive(derive.Reduction(declared, axes, walked="keys", exponent="e"), accurate=accurate,
                         saturation=SATURATION)


@functools.cache
def derived_from_weights(keys_first: bool, masked: bool, *, anchored: bool = False) -> Derived:
    """Derived form of `softmax_from_weights` (`derived_cotangents`'s second half)."""
    tile = ("keys", "rows") if keys_first else ("rows", "keys")
    axes = {"weights": tile, "products": tile, "anchor": ("rows",), "delta": ("rows",),
            **({"seen": tile} if masked else {}), **({"at_anchor": tile} if anchored else {})}
    declared = functools.partial(softmax_from_weights, keys_first=keys_first)
    return walks.derive(derive.Reduction(declared, axes, walked="keys", exponent="e"), accurate=False,
                         saturation=SATURATION)

def softmax_gradients(logits, q, k, values, dout, peak, total, anchor, delta, slope=None, seen=None,
                      keep=None, at_anchor=None, *, scale: float, how: algebra.Recompute = algebra.PLAIN,
                      accurate: bool = False, normalized_values: bool = False):
    """Attention's gradients from its residuals, whole (`backward_declaration`): each tile's weights and score
    cotangents (`softmax_cotangents`) with `dP = dO Vᵀ`, the cotangents through the score hook by its `slope`
    (its derivative, `scored`) where a hook reads the logits, each masked where the tile's queries do not see
    its keys (`seen`: an empty query's product, or a padded query's hook derivative, need not be finite), and
    the queries', keys' and values' gradients their products at `scale` (dV from the dropped unnormalized
    weights against `dO / T`, `value_weights`' order; with `normalized_values`, bf16's, the dropped normalized
    weights against `dO` as it is, FlashAttention's order, which avoids holding a `dO / T` tile), each product
    Dew's (`float32_einsum`), the `accurate` form's cotangents where it asks (`softmax_cotangents`). Returns
    dQ, dK, dV, and each tile's unnormalized weights and score cotangents, which the template's hook
    parameters and D's refinement read (`gradient.pulled`, `dq_rows`)."""
    products = float32_einsum("qd,kd->qk", dout, values, precision=REFERENCE_PRECISION,
                              preferred_element_type=jnp.float32)
    e, weights, ds = softmax_cotangents(logits, products, peak, total, anchor, delta, keep, seen, at_anchor,
                                        how=how, accurate=accurate)
    over = 1.0 / jnp.where(total == 0, 1.0, total)
    # The cotangents at the scale before their products, the reference's order: two keys of 2**127 whose
    # cotangents' quarter cancels in the product overflow it unscaled.
    scaled = (ds if slope is None else gradient.pulled(ds, (slope,), seen, ())[0]) * scale
    if normalized_values:
        # bf16's normalized weights narrowed, as the reference rounds its probabilities and every tensor-core
        # mainloop's dV takes them (`algebra.value_weights`), matching the reference's bf16 rounding near 1.
        held = weights if keep is None else weights * keep
        values_operands = (held.astype(dout.dtype) if dout.dtype == jnp.bfloat16 else held), dout
    else:
        values_operands = (e if keep is None else e * keep), dout * over[:, None]
    return (float32_einsum("qk,kd->qd", scaled, k, precision=REFERENCE_PRECISION),
            float32_einsum("qk,qd->kd", scaled, q, precision=REFERENCE_PRECISION),
            float32_einsum("qk,qd->kd", *values_operands, precision=REFERENCE_PRECISION,
                           preferred_element_type=jnp.float32), e, ds)


@functools.cache
def derived_backward(scale: float, walked: str, hooked: bool = False, dropped: bool = False,
                     how: algebra.Recompute = algebra.PLAIN, accurate: bool = False,
                     anchored: bool = False, normalized_values: bool = False) -> Derived:
    """The backward's derived forms (`backward_declaration`'s, of the fast class or `accurate`'s), walked over
    the keys for dQ, over the queries
    for dK and dV, each walked sum's product the mainloop's to issue where it takes the step
    (`Derived.step`'s `stepped`, `Accumulated`: the accurate form's keyed sums and split products); dV's
    operands bf16's where `normalized_values` (`softmax_gradients`)."""
    return walks.derive(backward_declaration(scale=scale, walked=walked, hooked=hooked, dropped=dropped,
                                              how=how, accurate=accurate, anchored=anchored,
                                              normalized_values=normalized_values),
                         accurate=accurate, saturation=SATURATION)


def backward_declaration(*, scale: float, walked: str, hooked: bool = False, dropped: bool = False,
                         how: algebra.Recompute = algebra.PLAIN, accurate: bool = False,
                         anchored: bool = False, normalized_values: bool = False):
    """Attention's backward declaration (`softmax_gradients`), walked over its key tiles
    (`walked="keys"`, queries first: dQ the walk's sum, dK and dV each tile's own) or its query tiles
    (`"rows"`, keys first: dK and dV the walk's sums, dQ each tile's own), from the forward's natural
    residual rows and its D and the tile's mask, its hook's slopes an operand where a score hook reads the
    logits and its dropout multipliers where the call drops, its weights recomputed in the forward's units
    (`how`: from raw products, its logits then the raw products and its maximum theirs); with its anchor
    keys' mask (`at_anchor`, the tile's as `seen`) in the `accurate` form's and where a fast form's
    mainloop holds the anchor's own term exactly 0 (`anchored`)."""
    tile = ("rows", "keys")
    axes = {"logits": tile, "q": ("rows", "width"), "k": ("keys", "width"), "values": ("keys", "values"),
            "dout": ("rows", "values"), "peak": ("rows",), "total": ("rows",), "anchor": ("rows",),
            "delta": ("rows",), "seen": tile, **({"slope": tile} if hooked else {}),
            **({"keep": tile} if dropped else {}), **({"at_anchor": tile} if accurate or anchored else {})}
    return derive.Reduction(functools.partial(softmax_gradients, scale=scale, how=how, accurate=accurate,
                                              normalized_values=normalized_values),
                            axes, walked=walked, exponent="e")
