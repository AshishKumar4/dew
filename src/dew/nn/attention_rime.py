"""Attention on Rime's launch (`rime.attention`, `dew._rime.composites.attention.attention_surface`): a call's
visibility (`attention_masks.KeySpans`) as Rime's static mask and its spans, its bias in one of Rime's forms
(`rime_attention.Bias`), a hidden key's fill, dropout at the call's global places (`rime_attention.Dropping`),
a head's or a query's sinks, a softcap and values within the keys, forward and backward. A GPU runs Rime's
native kernel; every other host its XLA meaning, which walks the keys a block at a time (`rime_attention`), so
no host holds a call's whole scores."""

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import rime as _rime
from jax.ad_checkpoint import checkpoint_name

from dew._devices import deterministic_ops_requested
from dew._rime.composites import attention as rime_attention, common as rime_common
from dew._rime.composites.attention import LOG2E, stored_output_dtype
from dew._rime.rows_dispatch import on_device, target_sm
from dew.nn.derivatives import Realization, Statement, bind, zero_cotangent
from dew.nn.kernels import generation
from dew.nn.kv_formats import KVDtype, format_of
from dew.nn.residuals import Residual

from .attention_masks import KeySpans


def dropout_seed(dropout_rng) -> jax.Array:
    """A call's dropout seed, two words (`rime_attention.Dropping.seed`) drawn from `dropout_rng`."""
    return jax.random.bits(dropout_rng, (2,), jnp.uint32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DropPlaces:
    """A call's global batch rows `[B]`, query heads `[H]`, and its queries' `[Q]` and keys' `[K]` places
    where they are not their own positions (a sequence or head exchange's slice of a call), which its dropout
    draws at (`rime_attention.Dropping`)."""

    rows: jax.Array
    heads: jax.Array
    queries: jax.Array | None = None
    keys: jax.Array | None = None


def dropout_keep(seed: jax.Array, rate: float, shape, places: DropPlaces | None = None) -> jax.Array:
    """Whether each probability of a call of `shape` `[..., H, Q, K]` is kept, drawn at its global `places`
    (its own positions where None) as Rime's launch draws it (`rime_attention.Dropping.weights`)."""
    *rows, heads, queries, keys = shape
    if places is None:
        places = DropPlaces(jnp.arange(math.prod(rows)), jnp.arange(heads))
    dropping = rime_attention.Dropping(rate, seed, places.rows.reshape(-1), places.heads, places.queries,
                                       places.keys)
    return (dropping.weights(queries, jnp.arange(keys, dtype=jnp.int32)) != 0).reshape(shape)


class Statics(NamedTuple):
    """What a call's launch states beside its operands (its attributes), static to its derivative: its
    static mask, natural scale, softcap, a hidden key's fill, its bias's form, the values' width within the
    keys where they are its leading columns, whether a row seeing no key reads zeros (else NaN, as jax.nn's
    softmax over no mass reads), its dropout's rate, its output gate's activation and scale, its queries'
    prologue's own statics (`rime_attention.Prologue`'s, its operands none) and whether it norms them, its
    keys' rotation's pairing and span where they arrive to be rotated (`attend`'s `key_angles`) and its
    launches' products' precision ("highest": an fp32 call declaring IEEE fp32 products,
    `rime_attention.attention_surface`'s), forward, delta and backward alike. Its launches' forms are the
    run's, which each composite states itself (`rime_common.FORMED`)."""

    mask: str
    window_size: int
    scale: float
    softcap: float | None
    fill: float | None
    form: str | None
    value_dim: int | None
    excluded: bool
    dropout: float | None
    gate: tuple[str, float] | None = None
    prologue: rime_attention.Prologue | None = None
    queries_normed: bool = False
    key_rope: tuple[str, str] | None = None
    precision: str = "default"
    reads: int | None = None
    """The most keys any query sees where its spans state one (`KeySpans.reads`), its launches' stated
    work's bound."""
    reached: tuple[int, int] = (-1, -1)
    """The keys left and right of its own a query reaches beside its spans (`KeySpans.reached`: its static
    causality and window, which its static mask, full over spans, does not state), its launches' stated
    work's bound."""
    rounded: bool = False
    """Whether its caller rounds its output to the queries' dtype as the call returns it, nothing between
    (`attend`'s `rounded`)."""
    meaning: bool = False
    """Whether forward ran inside `rime_common.meaning()` (`attention_kernels.BLOCKWISE`), so its reverse
    traces the blockwise decompositions too instead of failing `CompositeDeclined`."""


class Parts(NamedTuple):
    """A call's operands no gradient reaches: its spans, a band bias's origins, its dropout's seed and
    places (`rime_attention.Dropping`'s arrays, its rate the call's statics') and its prologues' rotary angles
    (the queries' and the keys', constants of their positions)."""

    spans: rime_attention.Spans | None
    origins: jax.Array | None
    drops: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None] | None
    angles: tuple[tuple[jax.Array, jax.Array] | None, tuple[jax.Array, jax.Array] | None] = (None, None)

    def dropping(self, statics: Statics) -> rime_attention.Dropping | None:
        if self.drops is None or statics.dropout is None:
            return None
        return rime_attention.Dropping(statics.dropout, *self.drops)

    def prologue(self, statics: Statics, norm: jax.Array | None) -> rime_attention.Prologue | None:
        """The queries' prologue with its norm's weight `norm` and its angles, None without one."""
        if statics.prologue is None:
            return None
        return statics.prologue._replace(norm=norm, angles=self.angles[0])

    def rotary(self, statics: Statics) -> rime_attention.Rotary | None:
        """Rime's backward has one rotary layout. Keys need it there. A query's last rotation
        can share its pairing, span, table rows and width. The rest stays in `_query_pulled`."""
        query, key = self.angles
        prologue = statics.prologue
        if (query is not None and prologue is not None
                and (not statics.queries_normed or prologue.order == "norm_rope")):
            geometry = (prologue.rope, prologue.span)
            # Tables [batch or 1, sequence, pairs] may differ only in sequence length.
            if key is None or (geometry == statics.key_rope and query[0].shape[::2] == key[0].shape[::2]):
                return rime_attention.Rotary(query, key, *geometry)
        return None if statics.key_rope is None else rime_attention.Rotary(None, key, *statics.key_rope)

    def gate(self, statics: Statics, values: jax.Array | None) -> rime_attention.Gate | None:
        """The call's output gate over its `values`, None without one."""
        return None if statics.gate is None or values is None else rime_attention.Gate(values, *statics.gate)


def rime_spans(spans: KeySpans) -> tuple[str, int, rime_attention.Spans | None]:
    """Preserve static tile bounds even when IDs or per-query intervals narrow them further."""
    left, right = spans.reached
    if spans.form == "sliding_window":
        return spans.form, left + 1, None
    if spans.form != "spans":
        return spans.form, 0, None
    mask = "full" if right != 0 else "causal" if left < 0 else "sliding_window"
    held = spans.per_query()

    def words(each: jax.Array | None) -> jax.Array | None:
        return None if each is None else each.astype(jnp.int32)

    return mask, left + 1 if mask == "sliding_window" else 0, rime_attention.Spans(
        held.start.astype(jnp.int32), held.end.astype(jnp.int32),
        words(held.query_ids), words(held.key_ids), words(held.bits))


def attend(query: jax.Array, key: jax.Array, value: jax.Array | None, spans: KeySpans, *,
           bias: rime_attention.Bias | None = None, fill: float | None = None,
           dropout: rime_attention.Dropping | None = None, sinks: jax.Array | None = None,
           softcap: float | None = None, scale: float | None = None, value_dim: int | None = None,
           gate: rime_attention.Gate | None = None, prologue: rime_attention.Prologue | None = None,
           key_angles: tuple[jax.Array, jax.Array] | None = None,
           key_rope: tuple[str, str] = ("half", "leading"),
           precision: str = "default", rounded: bool = False) -> tuple[jax.Array, jax.Array]:
    """A call on Rime's launch over bshd `[B, S, H, D]` operands (`value` None where the values are the
    keys' leading `value_dim` columns): its output `[B, Q, H, Dv]` (f32, or the queries' 16-bit dtype where
    the launch stores it so, `stored_output_dtype`) and its softmax's natural log-sum-exp `[B, H, Q]`, each
    differentiable; `bias`'s terms, `sinks`, the `gate`'s values, the queries' `prologue`'s
    norm weight and the operands take their gradients in their own dtypes, the rotary angles none (constants
    of their positions). `scale` defaults to the head width's inverse root. The queries enter their
    `prologue` (QK-norm, RoPE) and the output its `gate` in the launch; the keys arrive normed, are rotated at
    `key_angles` (`key_rope`'s pairing and span) before it, and their gradient is rotated back in it. Its
    products at `precision` (`attention.products_precision`), forward and backward. `rounded` where its
    caller rounds the output to the queries' dtype
    as it returns it, nothing between (`dew.nn.attention.rime_attention`'s cast), so its cotangent reaches the
    launch in that dtype, which a 16-bit call's launches take."""
    mask, window, held = rime_spans(spans)
    statics = Statics(mask, window, float(query.shape[-1] ** -0.5 if scale is None else scale), softcap, fill,
                      None if bias is None else bias.form, value_dim, spans.excluded,
                      None if dropout is None else float(dropout.rate),
                      None if gate is None else (gate.activation, float(gate.scale)),
                      None if prologue is None else prologue._replace(norm=None, angles=None),
                      prologue is not None and prologue.norm is not None,
                      None if key_angles is None else key_rope, precision, spans.reads, spans.reached,
                      rounded, rime_common.in_meaning())
    drops = None if dropout is None else (dropout.seed, dropout.rows, dropout.heads, dropout.queries,
                                          dropout.keys)
    parts = Parts(held, None if bias is None else bias.origins, drops,
                  (None if prologue is None else prologue.angles, key_angles))
    terms = () if bias is None else bias.terms
    out, lse = _route(statics)(query, key, value, None if gate is None else gate.values, terms, sinks,
                               None if prologue is None else prologue.norm, parts)
    if not statics.excluded:
        out = massless_nan(out, jnp.moveaxis(lse, 1, 2))
    return out, lse


def spans_apart(spans: KeySpans, low: int, high: int) -> KeySpans:
    """`spans` over the keys `[low, high)` alone, as a call over those keys reads them: each query's runs
    within them, counted from `low`, stated as runs (its static form's bounds are the joined keys'), and
    the keys' ids theirs."""
    width = high - low
    start, end = (jnp.clip(bound - low, 0, width) for bound in (spans.start, spans.end))
    return dataclasses.replace(spans, start=jnp.minimum(start, end), end=end, keys=width, form="spans",
                               reads=None, reached=(-1, -1),
                               key_ids=None if spans.key_ids is None else spans.key_ids[..., low:high])


def bias_apart(bias: rime_attention.Bias | None, low: int, high: int) -> rime_attention.Bias | None:
    """`bias` over the keys `[low, high)` alone: each term a key indexes (`Bias.keyed`) cut to them, one
    every key shares (an extent of one) as it is, a band's origins counted from `low`."""
    if bias is None:
        return None
    terms = tuple(term[..., low:high] if keyed and term.shape[-1] > 1 else term
                  for term, keyed in zip(bias.terms, bias.keyed, strict=True))
    return bias._replace(terms=terms, origins=None if bias.origins is None else bias.origins - low)


def attend_apart(query, key, value, spans: KeySpans, first: int, dropping, sinks, gate, *, bias, softcap,
                 fill: float | None, value_dim: int | None, precision: str, fused: dict) -> jax.Array:
    """A call whose keys lie in two sources, the first `first` of them (`scaled_dot_product_attention`'s
    `key_sources`), on Rime's launches without joining them: each source's launch, its output unrounded
    and its log-sum-exp, the first's with the sinks, merged as the convex mean of finished states
    (`means.merged_state`: each weighed by its mass, a source a row reads nothing of none), which
    differentiates as the joined softmax; f32 `[B, Q, H, Dv]`, which the caller rounds once. The output
    `gate`, a factor of each output entry, is each launch's own, so it gates their mean as it would the
    joined output. Each
    key's dropout drawn at its place among both, its `bias` each source's own (`bias_apart`), a hidden key's
    `fill` its logit in either, as the joined call's; the queries' prologue each launch's, the keys' rotation
    at each source's own angles (`fused`, `rope.rime_prologues`')."""
    from dew.nn import means

    total = key.shape[1]
    outputs, anchors = [], []
    for low, high, held in ((0, first, sinks), (first, total, None)):
        drops = None
        if dropping is not None:
            places = jnp.arange(total, dtype=jnp.int32) if dropping.keys is None else dropping.keys
            drops = dropping._replace(keys=places[low:high])
        angles = fused.get("key_angles")
        prologued = {**fused, **({} if angles is None else {"key_angles": tuple(
            table[:, low:high] for table in angles)})}
        out, lse = attend(query, key[:, low:high], None if value is None else value[:, low:high],
                          dataclasses.replace(spans_apart(spans, low, high), excluded=True), fill=fill,
                          bias=bias_apart(bias, low, high), dropout=drops, sinks=held, softcap=softcap,
                          value_dim=value_dim, gate=gate, precision=precision, **prologued)
        outputs.append(out.astype(jnp.float32))
        anchors.append(jnp.moveaxis(lse, 1, 2))
    anchors = jnp.stack(anchors, axis=-1)
    if not spans.excluded:
        # Each source neutral where it holds no mass, the call's own policy over both, as `attend`'s: a row
        # of no mass in either NaN, its derivative reaching each source's launch as the joined launch's.
        outputs = [massless_nan(out, jnp.max(anchors, axis=-1)) for out in outputs]
    totals = jnp.where(jnp.isneginf(anchors), 0.0, 1.0)
    merged, _, anchor = means.merged_state(jnp.stack(outputs, axis=-2), totals, anchors, means.Units(),
                                           axis=-1)
    return merged if spans.excluded else massless_nan(merged, anchor)


def massless_nan(out: jax.Array, anchor: jax.Array) -> jax.Array:
    """A call's output `[B, Q, H, D]` whose row of no mass (its anchor `[B, Q, H]` -inf) reads NaN, as
    jax.nn's softmax reads it where the call hides no key: its value and its derivative, a factor of 1 or NaN,
    no divide on every output."""
    return out * jnp.where(jnp.isneginf(anchor), jnp.nan, 1.0).astype(out.dtype)[..., None]


def _bias(statics: Statics, terms, parts: Parts) -> rime_attention.Bias | None:
    """The call's bias in Rime's form, its terms in f32, None without one."""
    return None if statics.form is None else rime_attention.Bias(statics.form, tuple(
        term.astype(jnp.float32) for term in terms), parts.origins)


def _rotated_keys(statics: Statics, key: jax.Array, parts: Parts) -> jax.Array:
    """The keys as the launch takes them: rotated at their angles in f32 and rounded, where they arrive to
    be (`Statics.key_rope`)."""
    if statics.key_rope is None:
        return key
    rope, span = statics.key_rope
    return rime_attention.Prologue(angles=parts.angles[1], rope=rope, span=span).applied(key)


def _launch(statics: Statics, query, key, value, gate, terms, sinks, norm, parts: Parts, *, kept: bool):
    """The forward's launch over its keys as given (rotated): its output, natural log-sum-exp, base-2
    log-sum-exp and that's tail, and where it is `kept` for a backward its ungated output (the output
    itself without a gate) and its prologued queries (the queries themselves without a prologue)."""
    prologue = parts.prologue(statics, norm)
    with (rime_common.meaning() if statics.meaning else contextlib.nullcontext()):
        found = rime_attention.attention_surface(
            query, key, value, scale=statics.scale, mask=statics.mask, window_size=statics.window_size,
            softcap=statics.softcap,
            spans=parts.spans, bias=_bias(statics, terms, parts), fill=statics.fill,
            dropout=parts.dropping(statics), sinks=sinks, value_dim=statics.value_dim,
            gate=parts.gate(statics, gate), keeps_ungated=kept, prologue=prologue, keeps_prologued=kept,
            precision=statics.precision, reads=statics.reads, reached=statics.reached,
            rounded=statics.rounded and not kept)
    out, lse2, tail = found[0], found[1], found[2]
    rest = list(found[3:])
    ungated = rest.pop(0) if kept and statics.gate is not None else out
    prologued = rest.pop(0) if kept and prologue is not None else query
    return out, lse2 / jnp.float32(LOG2E), lse2, tail, ungated, prologued


@functools.cache
def _route(statics: Statics) -> Callable:
    """A call of `statics` on Rime's launch as the binder takes it (`derivatives.bind`): its first-order
    reverse the launch's own backward (`_attend_backward`), each gradient at the leaves a reverse pass
    differentiates (`live`); its forward mode and every higher order the call's meaning, the same launch,
    whose composites' tangents are their decompositions' (`rime_common._emit`)."""
    def forward(query, key, value, gate, terms, sinks, norm, parts):
        keys = _rotated_keys(statics, key, parts)
        out, lse, lse2, tail, ungated, prologued = _launch(statics, query, keys, value, gate, terms, sinks,
                                                           norm, parts, kept=True)
        # What the launch formed that its backward reads, named for a rung to keep beside the context
        # (`Residual.ATTENTION_KEPT`, `attention._named_context`): kept, the backward replays no launch.
        formed = [out, lse2, tail, *([ungated] if statics.gate is not None else []),
                  *([prologued] if statics.prologue is not None else [])]
        out, lse2, tail, *rest = checkpoint_name(tuple(formed), Residual.ATTENTION_KEPT)
        ungated = rest.pop(0) if statics.gate is not None else out
        prologued = rest.pop(0) if statics.prologue is not None else query
        lse = lse2 / jnp.float32(LOG2E)
        residuals = (query, prologued, keys, value, gate, terms, sinks, norm, parts, ungated, lse2, tail)
        # Its value in the dtype its meaning's returns (`value_of`, whose launch stores it narrow where the
        # call is rounded), its delta reading the f32 output kept above.
        return (out.astype(stored_output_dtype(query, rounded=statics.rounded)), lse), residuals

    def value_of(query, key, value, gate, terms, sinks, norm, parts):
        keys = _rotated_keys(statics, key, parts)
        return _launch(statics, query, keys, value, gate, terms, sinks, norm, parts, kept=False)[:2]

    def pulled(saved, operands, cotangents, live):
        if statics.meaning:
            with rime_common.meaning():
                gradients = _attend_backward(statics, saved, cotangents)
        else:
            gradients = _attend_backward(statics, saved, cotangents)
        leaves = [leaf for gradient, operand in zip(gradients, operands, strict=True)
                  for leaf in _aligned(gradient, operand)]
        return tuple(leaves[index] for index in live)

    return bind(Statement("test_a_fused_attention_kernel_holds_every_order", meaning=value_of),
                Realization(value_of, launch=True, forward=forward, pulled=pulled, primal=value_of,
                            nested=False, zero_cotangents=True))


def _aligned(gradient, operand) -> list:
    """`gradient` an operand's leaf for each of `operand`'s leaves, a zero cotangent of each where no
    gradient reaches it (`zero_cotangent`: its parts' rotary angles, constants of their positions, which a
    reverse pass still differentiates where its operands all move, an offloaded pass scan's switch)."""
    if gradient is None:
        return [zero_cotangent(leaf) for leaf in jax.tree.leaves(operand)]
    return list(jax.tree.leaves(gradient))


def _attend_backward(statics: Statics, residuals, cotangents):
    """The launch's reverse over its prologued queries and its rotated keys: its `D` from the ungated
    output, or with sinks or dropout from its keys' weights (`attention_surface_delta`, a natural
    log-sum-exp's cotangent among its terms, a gate's cotangent and gradient beside it), then its backward
    from the base-2 log-sum-exp and that's tail and that `D`, the
    keys and any compatible queries rotated back in it (`Parts.rotary`); the
    queries' then pulled back through the rest of their prologue (`_query_pulled`), and a sink's gradient
    formed from the rows' statistics and `D` (`initial_gradients`) at the cotangent through the gate."""
    query, prologued, keys, value, gate, terms, sinks, norm, parts, ungated, lse2, tail = residuals
    dout, dlse = cotangents
    # Only this full attention call knows whether the normalizer has another contributor.
    # An unused LSE has a symbolic zero. A supplied cotangent can be nonzero even at one key.
    output_only = dlse is None and sinks is None and statics.fill is None
    if dout is None:
        dout = zero_cotangent(ungated)
    # A caller that rounds the output already hands back a cotangent of that dtype.
    # The gated delta and backward consume the same effective cotangent. Keep the
    # gate pullback wide under accurate arithmetic and for unrounded callers.
    if statics.rounded and (statics.gate is None or not generation.numerics().accurate):
        dout = dout.astype(prologued.dtype)
    given = {"scale": statics.scale, "mask": statics.mask, "window_size": statics.window_size,
             "softcap": statics.softcap, "spans": parts.spans,
             "bias": _bias(statics, terms, parts), "fill": statics.fill, "dropout": parts.dropping(statics),
             "value_dim": statics.value_dim, "deterministic": deterministic_ops_requested(),
             "precision": statics.precision, "reads": statics.reads, "reached": statics.reached}
    gated = parts.gate(statics, gate)
    # A row a sink dominates holds a `dP - D` all but zero, which the output's rounding would swamp: its `D`
    # is its keys' weights' (the products form), as a dropping call's is.
    delta, *through = rime_attention.attention_surface_delta(
        prologued, keys, value, dout, ungated, lse2, tail,
        dlse=None if dlse is None else dlse.astype(jnp.float32) / jnp.float32(LOG2E),
        gate=gated, products=sinks is not None, **given)
    effective, dgate = through if gated is not None else (dout, None)
    rotary = parts.rotary(statics)
    found = rime_attention.attention_surface_backward(prologued, keys, value, effective, lse2, tail, delta,
                                                      rotary=rotary, output_only=output_only, **given)
    dq, dnorm = _query_pulled(statics, parts, query, norm, found[0], rotary)
    dk = found[1].astype(keys.dtype)
    dv = None if value is None else found[2].astype(value.dtype)
    dterms = tuple(each.astype(term.dtype) for each, term in zip(found[len(found) - len(terms):], terms,
                                                                  strict=True))
    dsinks = None
    if sinks is not None:
        (dsinks,) = rime_attention.initial_gradients(effective, delta, lse2, tail, sinks=sinks)
        dsinks = dsinks.astype(sinks.dtype)
    return dq.astype(query.dtype), dk, dv, dgate, dterms, dsinks, dnorm, None


def _query_pulled(statics: Statics, parts: Parts, query: jax.Array, norm: jax.Array | None, found: jax.Array,
                  rotary: rime_attention.Rotary | None) -> tuple[jax.Array, jax.Array | None]:
    """The queries' gradient `found` (the backward's: before their rotation where `rotary` rotated it back,
    else of the prologued queries) pulled back through the rest of their prologue in f32, and its norm
    weight's gradient, None without one."""
    prologue = parts.prologue(statics, norm)
    if prologue is None:
        return found, None
    remaining = (prologue._replace(angles=None) if rotary is not None and rotary.query_angles is not None
                 else prologue)
    if remaining.norm is None and remaining.angles is None:
        return found, None
    weights = () if norm is None else (norm.astype(jnp.float32),)
    _, pull = jax.vjp(lambda q, *weight: remaining.applied(q, *weight, rounded=False),
                      query.astype(jnp.float32), *weights)
    dquery, *dweight = pull(found.astype(jnp.float32))
    return dquery, None if norm is None else dweight[0].astype(norm.dtype)


@on_device
def decode_plans(sm: str, facts: tuple[int, int], rows: int, queries: int, keys: int, heads: int,
                 kv_heads: int, head_dim: int, value_dim: int, dtype: str, page_size: int, *, softcap: bool,
                 sinks: bool, ids: bool, accurate: bool) -> tuple[int, str | None]:
    """The splits Rime's plan takes a decode step's keys in on `sm` (`codegen_plan_attention_launch`'s
    `kv_splits`, the count left to it), and why it declines them (its verdict's reason, None where it takes
    them). A split's sinks join at its merge (`attention_decode_merge`, `decode`), so its parts are planned
    without them; one split is the direct launch, which takes them itself, as its own plan admits."""
    sms, shared = facts

    def planned(kind: str, has_sinks: bool):
        return _rime.codegen_plan_attention_launch(
            sm, rows, queries, keys, heads, kv_heads, head_dim, value_dim=value_dim, kind=kind, dtype=dtype,
            page_size=page_size, mask="full", softcap=softcap, has_sinks=has_sinks, has_doc_ids=ids,
            accurate=accurate, requested_splits=0, sm_count=sms, smem_per_block_optin=shared)

    split = planned("decode_split", has_sinks=False)
    if not split["admitted"]:
        return 0, split["reason"]
    if split["kv_splits"] == 1 and sinks:
        direct = planned("decode_direct", has_sinks=True)
        if not direct["admitted"]:
            return 0, direct["reason"]
    return split["kv_splits"], None


@on_device
def decode_tile(sm: str, facts: tuple[int, int], queries: int, keys: int, heads: int, kv_heads: int,
                head_dim: int, value_dim: int, dtype: str, page_size: int, *, softcap: bool,
                sinks: bool) -> int:
    """The queries of a row, at most its `queries`, that one tile of Rime's decode takes on `sm`: its plan's
    rows fit as many whole packs of query heads (`gqa_group_tile`) as possible, leaving unused rows
    where another pack would not fit. Vector kernels and unplanned calls take all the queries."""
    sms, shared = facts
    plan = _rime.codegen_plan_attention_launch(
        sm, 1, queries, keys, heads, kv_heads, head_dim, value_dim=value_dim, kind="decode_direct",
        dtype=dtype, page_size=page_size, mask="full", softcap=softcap, has_sinks=sinks,
        sm_count=sms, smem_per_block_optin=shared)
    if not plan["admitted"] or not plan["uses_tensor_core"]:
        return queries
    return min(queries, plan["block_q"] // plan["gqa_group_tile"])


def band_dtype(dtype, *, accurate: bool) -> jnp.dtype:
    """The dtype a decode step's relative band reaches Rime's launch in beside queries of `dtype`, in the
    run's `accurate` or fast forms (`generation.numerics`), which the step's price and launch read alike: bf16
    beside bf16 in the fast forms, which the launch reads two bytes a column of (its plan reads the operand's
    dtype), fp32 beside any other and in the accurate forms, whose logits keep the band's fp32 profile. A
    step's band is no derivative's: Rime differentiates a band in fp32 alone."""
    fast = jnp.dtype(dtype) == jnp.bfloat16 and not accurate
    return jnp.dtype(jnp.bfloat16 if fast else jnp.float32)


@dataclasses.dataclass(frozen=True, kw_only=True)
class DecodeStep:
    """A decode step as its selector asks Rime's planner of it (`decode_declined`): `queries` a row over
    `keys` keys, in pages of `page_size` or, at 0, its cache's rows, `sources` choosing them; each up to its
    row's length, or within `spans` of its own, its queries and keys `dtype` and its values `value_dtype`, the
    keys' leading columns where `in_key`, or codes and their scales in a cache's `quantized` format; its
    `sinks` a head's, or each query's own (`query_sinks`); from a `carried` state of keys read elsewhere; of
    whose keys a row walks at most `walks`, which its split is planned over (`planned_keys`); its output
    gated in its launch where it states the `gate`'s form (its values' own dtype, row 21572); its products at
    `precision` as `decode`'s launches take them (`attention.products_precision`). Its launch's operands are
    shape-only views (`operands`), laid as `decode` reads them (`views`): the planner is asked of the very
    query, cache and spans the launch reads (`_step_plan`)."""

    rows: int
    queries: int
    keys: int
    heads: int
    kv_heads: int
    head_dim: int
    value_dim: int
    dtype: str
    value_dtype: str
    precision: str
    page_size: int = 0
    softcap: bool = False
    sinks: bool = False
    query_sinks: bool = False
    spans: bool = False
    sources: bool = False
    in_key: bool = False
    quantized: KVDtype | None = None
    band_width: int | None = None
    walks: int | None = None
    carried: bool = False
    gate: rime_attention.GateForm | None = None

    def operands(self, *, accurate: bool) -> tuple:
        """The step's launch operands as shape-only views, in the order `views` takes them: its query, its
        pools, the table or sources choosing their rows, each query's span, each row's length, its sinks, its
        pools' scales, its band (in the run's forms, `accurate`), its carried state and its gate."""
        rows, queries, heads = self.rows, self.queries, self.heads
        held, whole = jax.ShapeDtypeStruct, functools.partial(jax.ShapeDtypeStruct, dtype=jnp.int32)
        if self.page_size:
            pages = self.keys // self.page_size
            lead, owner = (self.kv_heads, rows * pages, self.page_size), (rows, pages)
        else:
            lead, owner = (rows, self.keys, self.kv_heads), (rows,)
        form = None if self.quantized is None else format_of(self.quantized)
        widths = (self.head_dim,) if self.in_key else (self.head_dim, self.value_dim)
        pools = [(*lead, width) for width in widths]
        stored = (self.dtype,) if self.in_key else (self.dtype, self.value_dtype)
        scales = () if form is None else tuple(
            held(form.scale_shape(pool, paged=self.page_size > 0), form.scale_dtype) for pool in pools)
        band = (() if self.band_width is None else
                (held((rows, heads, queries, self.band_width), band_dtype(self.dtype, accurate=accurate)),
                 whole((rows, queries))))
        state = () if not self.carried else (*(held((rows, heads, queries), jnp.float32),) * 2,
                                             held((rows, queries, heads, self.value_dim), jnp.float32))
        gating = None if self.gate is None else held(
            (rows, queries, heads, 1 if self.gate.per_head else self.value_dim), self.gate.dtype)
        return (held((rows, queries, heads, self.head_dim), self.dtype),
                tuple(held(pool, kind if form is None else form.code_dtype)
                      for pool, kind in zip(pools, stored, strict=True)),
                whole(owner) if self.page_size or self.sources else None,
                whole((rows, queries)), whole((rows, queries)), whole((rows,)),
                held((rows, queries, heads) if self.query_sinks else (heads,), jnp.float32), scales, band,
                state, gating)

    def views(self, query, pools, owner, start, end, lengths, sink, scales, band, state, gating
              ) -> tuple[jax.Array, rime_attention.DecodeCache, KeySpans]:
        """`operands` (or arrays laid as they are) as `decode` reads its query, its `DecodeCache` and its
        `KeySpans`."""
        del sink, band, state, gating
        cache = rime_attention.DecodeCache(*pools, table=owner if self.page_size else None,
                                           sources=owner if self.sources else None, scales=scales or None,
                                           value_dim=self.value_dim if self.in_key else None)
        return query, cache, KeySpans(start, end, None, None, keys=self.keys,
                                      lengths=None if self.spans else lengths)

    def decoded(self, sm: str, *operands: jax.Array) -> jax.Array:
        """`decode`'s launches for `sm` of `operands` (`operands`'s, or arrays laid as they are), its sides
        (sinks, band, carried state, gate) as `decode` takes them."""
        query, cache, seen = self.views(*operands)
        *_, sink, _, band, state, gating = operands
        gate = (None if self.gate is None
                else rime_attention.Gate(gating, self.gate.activation, self.gate.scale))
        return _decoded(sm, query, cache, seen, sinks=sink if self.sinks else None,
                        bias=rime_attention.Bias("band", (band[0],), band[1]) if band else None,
                        softcap=1.0 if self.softcap else None, scale=None, precision=self.precision,
                        walks=self.walks, carried=rime_attention.Carried(*state) if state else None,
                        gate=gate)


def decode_declined(sm: str, step: DecodeStep) -> str | None:
    """Why Rime's planner declines on `sm` the launches `decode` makes of `step`: asked of its split
    (`_step_plan`, its verdict's reason), then of the launches themselves, traced abstractly on no mesh, as a
    device runs them (`rime_common.declined`, their verdicts' reasons), in the run's forms, which they state:
    a kernel for these heads may take one of those forms and not another. None where it takes them."""
    return _decode_declined(sm, step, accurate=generation.numerics().accurate)


@on_device
def _decode_declined(sm: str, facts: tuple[int, int], step: DecodeStep, *, accurate: bool) -> str | None:
    """`decode_declined`'s verdict on the device whose `facts` its launches' plans read (`decode_plans`,
    `rime_common._plan_of`), in the run's forms (`accurate`) its launches state."""
    del facts
    operands = step.operands(accurate=accurate)
    _, reason = _step_plan(sm, *step.views(*operands), walks=step.walks, softcap=step.softcap,
                           sinks=step.sinks, accurate=accurate)
    if reason is not None:
        return reason
    launch = functools.partial(step.decoded, sm)
    return generation.unplaced(lambda: rime_common.declined(sm, launch, *operands))


def _step_plan(sm: str, query, cache: rime_attention.DecodeCache, spans: KeySpans, *, walks: int | None,
               softcap: bool, sinks: bool, accurate: bool) -> tuple[int, str | None]:
    """The splits Rime's plan takes a decode step's keys in on `sm`, and why it declines them
    (`decode_plans`), of the shapes its launch reads: `query`'s rows, queries, heads and width, `cache`'s keys
    as far as a row walks them (`planned_keys`), its key heads, value width and pages, and the ids `spans`
    carry. The one plan its selector (`decode_declined`) and its launch (`_decoded`) read, of arrays or their
    shape-only views."""
    rows, queries, heads, head_dim = query.shape
    return decode_plans(sm, rows, queries, planned_keys(cache.length, walks), heads, cache.kv_heads,
                        head_dim, cache.width, jnp.dtype(query.dtype).name, cache.page_size, softcap=softcap,
                        sinks=sinks, ids=spans.lengths is None and spans.query_ids is not None,
                        accurate=accurate)


def planned_keys(keys: int, walks: int | None) -> int:
    """The keys a decode step's split is planned over (`decode_plans`): the most a row of it walks (`walks`),
    of the `keys` its cache lends it, or all of those where no bound is known. The launch divides the span a
    row walks between its splits, so one planned over keys no query sees took more of them, each a launch's
    threads and a part to merge, than its walk fills."""
    return keys if walks is None else min(keys, walks)


def furthest(ends: jax.Array) -> jax.Array:
    """One past the furthest key any query of each row sees, `[B]`, of its spans' `ends` `[B, Q]` or
    `[B, Q, R]`."""
    return jnp.max(ends.reshape(ends.shape[0], -1), axis=-1).astype(jnp.int32)


def decode(query: jax.Array, cache: rime_attention.DecodeCache, spans: KeySpans, *,
           reach: jax.Array | None = None, sinks: jax.Array | None = None, softcap: float | None = None,
           scale: float | None = None, precision: jax.lax.PrecisionLike = None,
           bias: rime_attention.Bias | None = None, walks: int | None = None,
           carried: rime_attention.Carried | None = None,
           gate: rime_attention.Gate | None = None) -> jax.Array:
    """A decode step on Rime's launches: `query` `[B, T, H, D]` over each batch row's keys of `cache`
    (`rime_attention.DecodeCache`, read where they lie, codes dequantized in the walk) under `spans`
    (`KeySpans`, each query's interval as the step aligns it), from the layer's `sinks` (a head's `[H]`, or
    each query's own `[B, T, H]`): `[B, T, H, Dv]` in the query's dtype. A step its lengths alone bound reads
    those; any other its spans, to their furthest key: each row's `reach` `[B]` where its caller made it
    beside the spans (`KVStore.attend_rows`), which a loop over layers then makes once. Rime's plan sizes its
    split over the keys a row walks at most, `walks` where its caller bounds them (`_step_plan`,
    `planned_keys`): one runs `attention_decode_direct`, more `attention_decode_split` (its launches at that
    count and their merge, which folds the sinks and a carried state; its derivative the direct walk's); a
    host targeting no GPU runs the direct launch's meaning, which walks the keys once whatever the count. Its
    products at the call's `precision` (stated, or the run's: an fp32 call declaring IEEE fp32 products,
    `attention.products_precision`, at the highest, TF32's at the default), its launches' and their meaning's
    and its planner's probe alike. A `carried` state (`rime_attention.Carried`: `[B, H, T]` natural
    statistics, `[B, T, H, Dv]` values) is the softmax's before the cache's first key, the output rounded once
    after both: keys read elsewhere, as a loop's later pass reads its own window's beside its first pass's
    store (`pass_keys.carried`) and a block drafter its block's beside its context
    (`block_draft.block_state`). An output `gate` (`rime_attention.Gate`, a model's `activations.Gated` hook
    as `attention._rime_gate` takes it, in its own dtype) gates the output in f32 in the epilogue of the
    launch that rounds it once: the merge's where the step splits, the direct launch's where it does not (row
    21547)."""
    from dew.nn.attention import products_precision

    return _decoded(target_sm(), query, cache, spans, reach=reach, sinks=sinks, bias=bias, softcap=softcap,
                    scale=scale, precision=products_precision(query.dtype, precision), walks=walks,
                    carried=carried, gate=gate)


def _decoded(sm: str | None, query: jax.Array, cache: rime_attention.DecodeCache, spans: KeySpans, *,
             sinks: jax.Array | None, softcap: float | None, scale: float | None, precision: str,
             reach: jax.Array | None = None, bias: rime_attention.Bias | None = None,
             walks: int | None = None, carried: rime_attention.Carried | None = None,
             gate: rime_attention.Gate | None = None) -> jax.Array:
    """`decode`'s launches for `sm` (none for a host targeting no GPU), in the run's forms, their products at
    `precision`."""
    held = spans.per_query()
    head_dim = query.shape[-1]
    if held.lengths is not None:
        lengths, visible = held.lengths.astype(jnp.int32), None
    else:
        visible = rime_attention.Spans(*(each.astype(jnp.int32) for each in (held.start, held.end)),
                                       *(None if each is None else each.astype(jnp.int32)
                                         for each in (held.query_ids, held.key_ids, held.bits)))
        lengths = furthest(visible.end) if reach is None else reach
    scale = float(head_dim ** -0.5 if scale is None else scale)
    sinks = None if sinks is None else sinks.astype(jnp.float32)
    splits, reason = (1, None) if sm is None else _step_plan(
        sm, query, cache, spans, walks=walks, softcap=softcap is not None, sinks=sinks is not None,
        accurate=generation.numerics().accurate)
    if reason is not None:
        raise ValueError(f"a decode step reached Rime's launch its plan declines: {reason}")
    given = {"scale": scale, "spans": visible, "bias": bias, "softcap": softcap, "precision": precision,
             "sinks": sinks, "carried": carried}
    if splits == 1:
        return rime_attention.attention_decode_direct(query, cache, lengths, gate=gate, **given)[0]
    return rime_attention.attention_decode_split(query, cache, lengths, splits=splits, gate=gate, **given)

