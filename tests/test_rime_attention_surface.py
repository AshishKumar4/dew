"""Rime's attention surface (`dew._rime.composites.attention.attention_surface`) as XLA runs its
decomposition, the meaning Rime's launch holds to, against float64, forward and backward."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_rows_near

from dew._rime.composites import attention as rime_attention


def _surface_f64(q, k, v, *, scale, mask, seen=None, sinks=None, bias=None, fill=None, drop=None):
    """`rime.attention`'s forward in float64 over bshd `[B, S, H, D]` arrays: the normalized output and the
    base-2 log-sum-exp `[B, Hq, Sq]`, a key seen where the static mask and `seen` `[B, Sq, Skv]` both pass,
    `sinks` `[Hq]` a logit of no value each query head adds; `bias` `[B, H, Sq, Skv]` added to each logit, a
    hidden key's logit `fill` where given, and `drop`'s weights `[B, H, Sq, Skv]` on the probabilities within
    their product with the values alone."""
    q, k, v = (np.asarray(each, np.float64) for each in (q, k, v))
    group = q.shape[2] // k.shape[2]
    k, v = np.repeat(k, group, axis=2), np.repeat(v, group, axis=2)
    scores = np.einsum("bqhd,bkhd->bhqk", q, k) * scale
    scores = scores + (0.0 if bias is None else np.asarray(bias, np.float64))
    sq, skv = q.shape[1], k.shape[1]
    visible = np.ones((1, 1, sq, skv), bool)
    if mask == "causal":
        visible = np.arange(skv)[None, None, None, :] <= np.arange(sq)[None, None, :, None]
    if seen is not None:
        visible = visible & np.asarray(seen)[:, None]
    scores = np.where(visible, scores, -np.inf if fill is None else fill)
    peak = scores.max(axis=-1)
    if sinks is not None:
        peak = np.maximum(peak, np.asarray(sinks, np.float64)[None, :, None])
    shift = np.where(np.isfinite(peak), peak, 0.0)
    weights = np.exp(scores - shift[..., None])
    total = weights.sum(axis=-1) + (0.0 if sinks is None else np.exp(
        np.asarray(sinks, np.float64)[None, :, None] - shift))
    held = np.where(total > 0, total, 1.0).transpose(0, 2, 1)[..., None]
    out = np.einsum("bhqk,bkhd->bqhd", weights * (1.0 if drop is None else np.asarray(drop)), v) / held
    lse = np.where(total > 0, (shift + np.log(np.where(total > 0, total, 1.0))) / math.log(2), -np.inf)
    return out, lse


def _drawn_spans(rng: np.random.Generator, batch: int, queries: int, keys: int):
    """Two key runs a query, document ids and packed key bits, and what each query sees of the keys under
    them all (`[B, Sq, Skv]`); a query seeing no key among them."""
    start = rng.integers(0, keys, (batch, queries, 2))
    end = np.minimum(start + rng.integers(0, keys // 2, (batch, queries, 2)), keys)
    query_ids, key_ids = rng.integers(0, 3, (batch, queries)), rng.integers(0, 3, (batch, keys))
    bits = rng.random((batch, queries, keys)) < 0.8
    start[0, 0], end[0, 0] = 0, 0  # no run: the first query sees no key
    seen = np.zeros((batch, queries, keys), bool)
    for run in range(2):
        seen |= (np.arange(keys) >= start[..., run, None]) & (np.arange(keys) < end[..., run, None])
    seen &= query_ids[:, :, None] == key_ids[:, None, :]
    seen &= bits
    words = -(-keys // 32)
    padded = np.zeros((batch, queries, words * 32), bool)
    padded[..., :keys] = bits
    packed = (padded.reshape(batch, queries, words, 32).astype(np.int64) << np.arange(32)).sum(-1)
    packed = packed.astype(np.uint32).view(np.int32).transpose(0, 2, 1)
    spans = rime_attention.Spans(*(jnp.asarray(each, jnp.int32) for each in (start, end, query_ids, key_ids)),
                                 bits=jnp.asarray(packed))
    return spans, seen


class _SurfaceCall(NamedTuple):
    """One drawn `rime.attention` call the route witness holds (`_surface_call`): a GQA call's bshd operands,
    a head's sinks, each query's two key runs with document ids and packed key bits (`_drawn_spans`) and what
    they let it see, its scale, and the cotangents of its output and its log-sum-exp."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    sinks: np.ndarray
    spans: rime_attention.Spans
    seen: np.ndarray
    scale: float
    dout: jax.Array
    dlse: jax.Array

    def __call__(self, *operands, **given):
        return rime_attention.attention_surface(*map(jnp.asarray, operands), scale=self.scale, **given)

    def backward(self, q, k, v, dout, out, lse, tail, *, dlse=None, carried=None, dq_only=False,
                 products=False, **given):
        """The launch's reverse as its caller runs it: `D` from the output, or from its keys' weights where
        `products` (`attention_surface_delta`), then the backward from it; `(gradients, D)`."""
        (delta,) = rime_attention.attention_surface_delta(q, k, v, dout, out, lse, tail, scale=self.scale,
                                                     dlse=dlse, carried=carried, products=products, **given)
        return rime_attention.attention_surface_backward(q, k, v, dout, lse, tail, delta, scale=self.scale,
                                                         dq_only=dq_only, **given), delta


def _surface_call(rng: np.random.Generator) -> _SurfaceCall:
    batch, queries, keys, heads, kv_heads, width = 2, 12, 40, 4, 2, 16
    q, k, v = (rng.standard_normal(shape).astype(np.float32) for shape in (
        (batch, queries, heads, width), (batch, keys, kv_heads, width), (batch, keys, kv_heads, width)))
    sinks = rng.standard_normal((heads,)).astype(np.float32)
    spans, seen = _drawn_spans(rng, batch, queries, keys)
    dout = jnp.asarray(rng.standard_normal((batch, queries, heads, width)), jnp.float32)
    dlse = jnp.asarray(rng.standard_normal((batch, heads, queries)), jnp.float32)
    return _SurfaceCall(q, k, v, sinks, spans, seen, width ** -0.5, dout, dlse)


def _near(got, want, label: str, *, statistics: bool = False) -> None:
    """A composite's f32 result held to its truth (`assert_rows_near`, each row of its last axis within 2e-5
    of its magnitude, each entry of `statistics`, a log-sum-exp's, of its own), a log-sum-exp's minus
    infinities exactly where the truth's are."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert np.array_equal(np.isneginf(got), np.isneginf(want)), label
    width = 1 if statistics else max(want.shape[-1:], default=1)
    got, want = (np.where(np.isneginf(want), 0.0, each).reshape(-1, width) for each in (got, want))
    assert_rows_near(got, want, label, scaled=2e-5)


def _surface_forward_holds(call: _SurfaceCall) -> rime_attention.Carried:
    """The forward against float64 under spans and with a head's sinks, a query seeing no key its output
    zeros; a call over the later keys started from the earlier keys' state the call over every key, whose
    state it returns."""
    q, k, v, half = call.q, call.k, call.v, call.k.shape[1] // 2
    for label, (out, lse, _), (want, want_lse) in (
            ("spans", call(q, k, v, mask="causal", spans=call.spans),
             _surface_f64(q, k, v, scale=call.scale, mask="causal", seen=call.seen)),
            ("sinks", call(q, k, v, sinks=call.sinks),
             _surface_f64(q, k, v, scale=call.scale, mask="full", sinks=call.sinks))):
        assert out.dtype == lse.dtype == jnp.float32
        _near(out, want, f"{label} output")
        _near(lse, want_lse, f"{label} log-sum-exp", statistics=True)
    assert not call.seen[0, 0].any() and np.all(np.asarray(call(q, k, v, spans=call.spans)[0])[0, 0] == 0)
    whole, whole_lse, _ = call(q, k, v)
    early, early_lse, _ = call(q, k[:, :half], v[:, :half])
    carried = rime_attention.Carried(early_lse / rime_attention.LOG2E, jnp.ones_like(early_lse), early)
    late, late_lse, _ = call(q, k[:, half:], v[:, half:], carried=carried)
    _near(late, whole, "carried output")
    _near(late_lse, whole_lse, "carried log-sum-exp", statistics=True)
    return carried


def _surface_backward_holds(call: _SurfaceCall) -> None:
    """The backward the forward's gradient under spans, the values' in the keys' where they are the keys'
    leading columns, and the queries' alone where asked."""
    q, k, v, width = call.q, call.k, call.v, call.q.shape[-1]
    for values, given in ((v, {"mask": "causal", "spans": call.spans}), (None, {"value_dim": width // 2})):
        cotangent = call.dout if values is not None else call.dout[..., :width // 2]
        operands = (q, k) if values is None else (q, k, values)
        out, lse, tail = call(*operands, **given)
        _, pull = jax.vjp(lambda *each, given=given: call(*each, **given)[0], *map(jnp.asarray, operands))
        got, _ = call.backward(*map(jnp.asarray, (q, k)), None if values is None else jnp.asarray(values),
                               cotangent, out, lse, tail, **given)
        for each, expected in zip(got, pull(cotangent), strict=True):
            assert each.dtype == jnp.float32
            _near(each, expected, f"gradient, {sorted(given)}")
    whole, whole_lse, whole_tail = call(q, k, v)
    (dq,), _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, whole, whole_lse, whole_tail,
                             dq_only=True)
    _, pull = jax.vjp(lambda each: call(each, k, v)[0], jnp.asarray(q))
    _near(dq, pull(call.dout)[0], "the queries' gradient alone")


def _surface_bias_holds(call: _SurfaceCall, rng: np.random.Generator) -> None:
    """Each bias form added to the capped logits, its terms' gradients after the operands'; a hidden key's
    fill far below a logit, the first query's every key hidden: its row's total in the log-sum-exp's tail."""
    q, k, v = call.q, call.k, call.v
    batch, queries, heads = q.shape[:3]
    keys = k.shape[1]
    band, origins = rng.standard_normal((batch, 1, queries, 8)), rng.integers(-4, keys, (batch, queries))
    column = np.arange(keys)[None, None, :] - origins[:, :, None]
    banded = np.where((column >= 0) & (column < 8),
                      np.take_along_axis(band[:, 0], np.clip(column, 0, 7), axis=-1), 0.0)[:, None]
    rows_bias, columns_bias = rng.standard_normal((batch, heads, queries)), rng.standard_normal((1, 1, keys))
    forms = {"key": ((rng.standard_normal((batch, 1, keys)),), None),
             "dense": ((rng.standard_normal((1, heads, queries, keys)),), None),
             "separable": ((rows_bias, np.broadcast_to(columns_bias, (batch, heads, keys))), None),
             "band": ((band,), origins)}
    for form, (terms, at) in forms.items():
        bias = rime_attention.Bias(form, tuple(jnp.asarray(term, jnp.float32) for term in terms),
                                   None if at is None else jnp.asarray(at, jnp.int32))
        added = {"key": lambda t: t[0][:, :, None, :], "dense": lambda t: t[0],
                 "separable": lambda t: t[0][..., :, None] + t[1][..., None, :],
                 "band": lambda t: banded}[form]
        given = {"mask": "causal", "spans": call.spans, "fill": -1e9}
        out, lse, tail = call(q, k, v, bias=bias, **given)
        want, want_lse = _surface_f64(q, k, v, scale=call.scale, mask="causal", seen=call.seen,
                                      bias=added(terms), fill=-1e9)
        _near(out, want, f"{form} bias output")
        _near(lse, want_lse, f"{form} bias log-sum-exp", statistics=True)

        def biased(qi, ki, vi, *each, bias=bias, given=given):
            return call(qi, ki, vi, bias=bias._replace(terms=each), **given)[0]

        _, pull = jax.vjp(biased, *map(jnp.asarray, (q, k, v)), *bias.terms)
        got, _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, out, lse, tail, bias=bias, **given)
        for each, expected in zip(got, pull(call.dout), strict=True):
            _near(each, expected, f"{form} bias gradient")


def _surface_dropout_holds(call: _SurfaceCall) -> None:
    """Dropout at the call's global places, its draw `Dropping`'s (Dew's and Rime's one hash), the
    log-sum-exp undropped; a cotangent of the log-sum-exp beside the output's pulled back through `D`."""
    q, k, v = call.q, call.k, call.v
    batch, queries, heads = q.shape[:3]
    dropping = rime_attention.Dropping(0.25, jnp.asarray([7, 11], jnp.uint32), jnp.arange(batch) + 3,
                                       jnp.arange(heads) + 5, jnp.arange(queries) + 40)
    drop = np.asarray(dropping.weights(queries, jnp.arange(k.shape[1], dtype=jnp.int32)))
    assert 0 < np.mean(drop == 0) < 0.5
    out, lse, tail = call(q, k, v, mask="causal", dropout=dropping)
    want, want_lse = _surface_f64(q, k, v, scale=call.scale, mask="causal", drop=drop)
    _near(out, want, "dropped output")
    _near(lse, want_lse, "dropped log-sum-exp", statistics=True)
    _, pull = jax.vjp(lambda *each: call(*each, mask="causal", dropout=dropping)[:2],
                      *map(jnp.asarray, (q, k, v)))
    got, _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, out, lse, tail, mask="causal",
                           dropout=dropping, dlse=call.dlse)
    for each, expected in zip(got, pull((call.dout, call.dlse)), strict=True):
        _near(each, expected, "dropped gradient")


def _surface_initial_holds(call: _SurfaceCall, carried: rime_attention.Carried) -> None:
    """A call started from sinks or a carried state: the launch's backward from its log-sum-exp, which holds
    their mass, and their own gradients stated outside it from its rows' statistics."""
    half = call.k.shape[1] // 2
    q, late_k, late_v = jnp.asarray(call.q), jnp.asarray(call.k[:, half:]), jnp.asarray(call.v[:, half:])
    for start in ({"sinks": jnp.asarray(call.sinks)}, {"carried": carried}):
        (named, given), = start.items()
        out, lse, tail = call(q, late_k, late_v, **start)
        _, pull = jax.vjp(lambda qi, ki, vi, state, named=named: call(qi, ki, vi, **{named: state})[:2], q,
                          late_k, late_v, given)
        expected = pull((call.dout, call.dlse))
        # A sink's `D` from its keys' weights, as the route forms it (`attention_rime._attend_backward`).
        got, delta = call.backward(q, late_k, late_v, call.dout, out, lse, tail, dlse=call.dlse,
                                   carried=given if named == "carried" else None, products=named == "sinks")
        stated = rime_attention.initial_gradients(call.dout, delta, lse, tail, **start)
        for each, want in zip((*got, *stated), (*expected[:3], *jax.tree.leaves(expected[3])), strict=True):
            _near(each, want, f"{named} gradient")


def _surface_walk_holds(call: _SurfaceCall) -> None:
    """Its arithmetic walks the keys a block at a time: compiled forward and backward at 4096 keys, it holds
    no more of the scores than a block's, where the call's whole would be eight times more than it holds."""
    long = jax.ShapeDtypeStruct((1, 4096, 2, 64), jnp.float32)
    stats = jax.ShapeDtypeStruct((1, 2, 4096), jnp.float32)
    whole_scores = 4 * 2 * 4096 * 4096

    def backward(*each):
        return call.backward(*each, mask="causal")

    for walked, given in ((lambda *each: call(*each, mask="causal"), (long,) * 3),
                          (backward, (long,) * 5 + (stats, stats))):
        held = jax.jit(walked).lower(*given).compile().memory_analysis().temp_size_in_bytes
        assert held < whole_scores // 8, (held, whole_scores)


def test_rimes_attention_surface_holds_its_meaning_forward_and_backward():
    """`rime_attention.attention_surface` as XLA runs it (its decomposition, the meaning Rime's launch holds
    to) against float64 (check 1), and its backward against the forward's gradient: a GQA call over bshd
    operands under a causal mask and each query's two key runs, document ids and packed key bits, its output
    f32 and its log-sum-exp base 2, a query seeing no key its output zeros and its log-sum-exp minus infinity;
    with sinks a head, each a logit of no value; a call over a sequence's later keys started from its earlier
    keys' softmax state (`Carried`) the call over every key (`_surface_forward_holds`); the queries' gradient
    alone where asked, the values' in the keys' where they are the keys' leading columns
    (`_surface_backward_holds`); each bias form and a hidden key's fill (`_surface_bias_holds`); dropout at
    global places, a log-sum-exp's cotangent pulled back beside the output's (`_surface_dropout_holds`); a
    call started from sinks or a carried state (`_surface_initial_holds`); and its walk over key blocks'
    compiled memory (`_surface_walk_holds`)."""
    call = _surface_call(np.random.default_rng(1950))
    carried = _surface_forward_holds(call)
    _surface_backward_holds(call)
    _surface_bias_holds(call, np.random.default_rng(1951))
    _surface_dropout_holds(call)
    _surface_initial_holds(call, carried)
    _surface_walk_holds(call)
