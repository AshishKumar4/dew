"""RWKV4's WKV on Mosaic GPU (`kernels.rwkv4`'s kernels, row 1455), on the channel walk (`walks`): a program a
row, a span of its tokens and a warpgroup's channels, each thread its channel walking the span's tokens with
fla's carry, the numerator `alpha` and denominator `beta` scaled by `e^-eps`, `eps` their running maximum
(fla/ops/rwkv4/fused_recurrent.py; `rwkv4.recurrent_wkv4`, its arithmetic token by token):

    out_t = (e^{eps - tau} alpha + e^{u + k_t - tau} v_t) / (e^{eps - tau} beta + e^{u + k_t - tau}),
    tau = max(u + k_t, eps), then eps' = max(w + eps, k_t) and alpha', beta' rescaled to it.

A call over several spans summarises each span's carry from an empty past, XLA joins the summaries by the
portable scan's operator (`rwkv4.joined`) for each span's entering carry, and a launch walks each span from
its own, writing its outputs and its last carry.

The backward is fla's carried form (fused_recurrent.py's backward): the cotangent of the carry `(g_alpha,
g_beta, g_eps)` walked back a token at a time at each carry's own maximum's frame, each step's key and decay
gradients formed net of the frame's shift (`_token_back`), the running maximum's tie the later key's (`_won`).
A program a row and a block of channels walks the row's spans back in turn from the final carry's cotangent
(fla's backward's parallelism), recomputing each span's forward from its entering carry, a walk forward
keeping each turn's carry in shared memory.

A document's first token starts from an empty past, selected; outside the row a token leaves every carry as
it is. Every value is fp32, `w` and `u` gradients summed a program and across them by XLA in fp32, as fla's
fused recurrent backward sums them; compensated under the run's accurate forms (`generation.exact_sums`).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.algebra import scaled
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import mosaic, outputs, scan
from dew.nn.kernels.templates.recurrence import walks
from dew.nn.kernels.templates.recurrence.walks import (
    Program,
    Walk,
    added,
    cut,
    extended,
    launch,
    multiplied,
    per_span,
    per_token,
    refs_of,
    summed_on,
    valued,
)
from dew.nn.precision import compensated_add, compensated_sum, fp32_sum


def walk(rows: int, length: int, channels: int, family: mosaic.Family, interpret: bool) -> Walk:
    """The launches' facts for a call of `rows` rows of `length` tokens and `channels` channels: a channel a
    thread (the backward's walk holds a turn's carries and loads, three values a token), its tokens
    `walks.walk`'s, the backward keeping its carry of three values a turn (three fields)."""
    return walks.walk(rows, length, channels, scan.THREADS, 3, family, interpret)


def _empty(like):
    """An empty past's carry: no numerator or denominator, the running maximum -inf."""
    zero = jnp.zeros_like(like)
    return zero, zero, zero - jnp.inf


def _held(inside, new, old):
    """`new` where the token is inside the row, else `old`, each value of their trees selected."""
    return jax.tree.map(lambda one, other: jnp.where(inside, one, other), new, old)


def _entered(program: Program, token, carry: tuple, like) -> tuple:
    """The carry a token reads: an empty past's at a document's first token, selected."""
    first = program.first(token, like)
    return tuple(cut(first, value, empty) for value, empty in zip(carry, _empty(like), strict=True))


def _read(carry: tuple, k, v, u):
    """A token's output from the carry it reads, and the terms its backward reuses: `(out, past, present,
    denominator)`, `past = e^{eps - tau}` and `present = e^{u + k - tau}` at `tau = max(u + k, eps)`."""
    alpha, beta, eps = carry
    own = u + k
    tau = jnp.maximum(own, eps)
    past, present = jnp.exp(eps - tau), jnp.exp(own - tau)
    denominator = past * beta + present
    return (past * alpha + present * v) / denominator, past, present, denominator


def _weights(eps, k, w) -> tuple:
    """A token's step of the running maximum: `(kept, added, top)`, the past's weight `e^(w + eps - top)`
    and the token's `e^(k - top)` at the new maximum `top = max(w + eps, k)`, a tie the key's (`_won`)."""
    aged = w + eps
    top = jnp.where(_won(k, aged), k, aged)
    return jnp.exp(aged - top), jnp.exp(k - top), top


def _won(k, aged):
    """Whether a token's key sets the running maximum past it: at least the aged maximum, a tie the key's,
    as fla's backward takes it (fused_recurrent.py: the maximum's cotangent the decay's where `w + eps > k`):
    the later of tied maxima takes it, alike token by token and in any grouping of spans (`rwkv4.joined`),
    where a tie split in halves token by token and by a scan's tree split three tied keys apart."""
    return k >= aged


def _aged(carry: tuple, k, v, w) -> tuple:
    """The carry past a token: its past decayed by `e^w` and the token's `e^k v` and `e^k` added, rescaled
    to the larger maximum."""
    alpha, beta, eps = carry
    kept, added, top = _weights(eps, k, w)
    return kept * alpha + added * v, kept * beta + added, top


def _stepped(program: Program, token, carry: tuple, k, v, w) -> tuple:
    """`(carry read, carry after)` at `token`: its document's empty past at a first token, the carry aged by
    it inside the row and left as it is outside."""
    read = _entered(program, token, carry, k)
    return read, _held(program.inside(token, k), _aged(read, k, v, w), carry)


def _pairs(program, tokens, k_ref, v_ref):
    """Issue a turn's keys and values together before its first serial update."""
    ks = [program.channels(k_ref, t) for t in tokens]
    vs = [program.channels(v_ref, t) for t in tokens]
    return zip(tokens, ks, vs, strict=True)


@tuning.lowered_once(("shape",))
def summaries(k, v, w, starts, *, shape: Walk):
    """Each span's carry from an empty past, `(alpha, alpha scale, beta, eps)` `[B, spans, D]` fp32, its
    numerator a running sum (`walks.summed_on`)."""
    operands = (k, v, w, starts)

    def entry(*refs):
        (k_ref, v_ref, w_ref, starts_ref), made = refs_of(refs, operands)
        program = Program(shape, starts_ref)
        decay = program.parameter(w_ref)

        def body(_, tokens, carry):
            for t, k_t, v_t in _pairs(program, tokens, k_ref, v_ref):
                (numerator, scale), beta, eps = carry
                first = program.first(t, k_t)
                zero = jnp.zeros_like(k_t)
                numerator, scale, beta = (cut(first, value, zero) for value in (numerator, scale, beta))
                kept, added, top = _weights(cut(first, eps, zero - jnp.inf), k_t, decay)
                stepped = (summed_on((numerator, scale), kept, added * v_t, None),
                           kept * beta + added, top)
                carry = _held(program.inside(t, k_t), stepped, carry)
            return carry

        zero = jnp.zeros_like(decay)
        (numerator, scale), beta, eps = program.turns(body, ((zero, zero), zero, zero - jnp.inf))
        for ref, value in zip(made, (numerator, scale, beta, eps), strict=True):
            program.summarised(ref, value)

    return launch(entry, shape, "wkv4_summaries", tuple(per_span(k, shape) for _ in range(4)), operands)


@tuning.lowered_once(("shape",))
def walked(k, v, w, u, starts, alpha, beta, eps, *, shape: Walk):
    """Each token's output from its span's entering carry (`alpha`, `beta`, `eps` `[B, spans, D]` fp32),
    `[B, T, D]` in the common dtype of the keys and values, and each span's last carry."""
    operands = (k, v, w, u, starts, alpha, beta, eps)

    def entry(*refs):
        (k_ref, v_ref, w_ref, u_ref, starts_ref, *entering), (out_ref, *last_refs) = refs_of(refs, operands)
        program = Program(shape, starts_ref)
        decay, bonus = program.parameter(w_ref), program.parameter(u_ref)

        def body(_, tokens, carry):
            for t, k_t, v_t in _pairs(program, tokens, k_ref, v_ref):
                read, carry = _stepped(program, t, carry, k_t, v_t, decay)
                program.stored(out_ref, t, _read(read, k_t, v_t, bonus)[0])
            return carry

        carry = program.turns(body, tuple(program.summary(ref) for ref in entering))
        for ref, value in zip(last_refs, carry, strict=True):
            program.summarised(ref, value)

    out_type = (per_token(k, jnp.result_type(k, v)), *(per_span(k, shape) for _ in range(3)))
    return launch(entry, shape, "wkv4_walk", out_type, operands)


def _token_back(program: Program, t, k_t, v_t, dy_t, read, terms, decay, after):
    """One token walked back in fla's carried form (fused_recurrent.py's backward): `(cotangent of the carry
    before it, (dk, dv, dw, du) of it)` from `after`, the cotangent `(g_alpha, g_beta, g_eps)` of the carry
    past it, each at its own maximum's frame, each term in the reverse mode's own order
    (`rwkv4.recurrent_wkv4`'s), whose rounding check 1 holds it to, and contracted where that order parts past
    float32's range (`_finite_or`): a step's key and decay gradients net of the frame's shift, the maximum's
    cotangent less the past's share where the key sets the maximum (`_won`) and less the token's own where the
    past does, each share weighted by its step's factor first (`_contracted`), and the output's `v - out` and
    `alpha - v beta` weighted first. In the reverse mode's order a reset token's key gradient was the
    difference of two terms each past float32's largest (2^200 - 2^200, ReviewRecurrenceBatch); contracted
    throughout, a small call's decay and bonus gradients were 1.7 times the recurrence's error. A document's
    first token leaves the carry before it none; outside the row, the carry as it is and no gradient."""
    alpha, beta, eps = read
    out, past, present, denominator = terms
    g_alpha, g_beta, g_eps = after
    zero = jnp.zeros_like(g_eps)
    c = dy_t / denominator
    by_present, by_past = c * present, c * past
    du = _finite_or(by_present * (v_t - out), lambda: by_present * v_t - by_present * out)
    weighted = by_past * (present / denominator)
    eps_read = _finite_or(weighted * (alpha - v_t * beta), lambda: weighted * alpha - (weighted * v_t) * beta)
    won = _won(k_t, decay + eps)
    kept, added, _ = _weights(eps, k_t, decay)
    # Each share in the reverse mode's grouping (the recurrence's, `rwkv4.recurrent_wkv4`'s), weighted first
    # where that parts past float32's range; the maximum's cotangent net of them, never added and taken back.
    # A share whose step's factor is zero (the past's at a document's first token) is none, selected: an
    # infinite cotangent times it was NaN (ReviewRecurrenceBatch).
    past_share = _finite_or((g_alpha * alpha + g_beta * beta) * kept,
                            lambda: _contracted(kept, g_alpha, alpha, g_beta, beta))
    own_share = _finite_or((g_alpha * v_t + g_beta) * added,
                           lambda: _contracted(added, g_alpha, v_t, g_beta, 1.0))
    past_share = jnp.where(kept == 0.0, zero, past_share)
    own_share = jnp.where(added == 0.0, zero, own_share)
    dk = du + jnp.where(won, g_eps - past_share, own_share)
    dw = jnp.where(won, past_share, g_eps - own_share)
    dv = by_present + added * g_alpha
    before = (kept * g_alpha + by_past, kept * g_beta - by_past * out, dw + eps_read)
    first = program.first(t, k_t)
    before = tuple(cut(first, value, zero) for value in before)
    inside = program.inside(t, k_t)
    return _held(inside, before, after), tuple(jnp.where(inside, x, zero) for x in (dk, dv, dw, du))


def _finite_or(value, contracted):
    """`value` where finite, else `contracted()`, the same quantity formed so no term passes float32's range
    where it does not: `value` the reverse mode's own order, whose rounding check 1 holds the kernels to."""
    return jnp.where(jnp.isfinite(value), value, contracted())


def _contracted(factor, g_alpha, alpha, g_beta, beta):
    """`factor (g_alpha alpha + g_beta beta)`, each cotangent weighted by `factor` (at most one) first."""
    return (factor * g_alpha) * alpha + (factor * g_beta) * beta


def _added(total: tuple, term, exact: bool) -> tuple:
    """`term` added into a span's running sum of `w`'s or `u`'s gradient: its fp32 sum `(sum,)`, as fla's
    fused recurrent backward sums them, or where its sums are `exact` (the run's accurate forms,
    `generation.exact_sums`) its compensated pair (`precision.compensated_add`)."""
    if exact:
        return compensated_add(total, (term, jnp.zeros_like(term)))
    return (total[0] + term,)


@tuning.lowered_once(("shape",))
def walked_back(k, v, w, u, starts, alpha, beta, eps, dy, final_alpha, final_beta, final_eps, *, shape: Walk):
    """The gradients of `k` and `v` (`[B, T, D]` in their dtype), each span's of `w` and `u` (`[B, spans, D]`
    fp32, XLA sums them) and the cotangent of the carry entering the call (`[B, 1, D]` fp32 each), from the
    outputs' cotangent `dy`, each span's entering carry (`alpha`, `beta`, `eps` `[B, spans, D]`) and the final
    carry's cotangent (`final_*` `[B, 1, D]`): a program a row and a block of channels walks the row's spans
    back in turn from its last (fla's fused recurrent backward's parallelism), each span's forward recomputed
    from its entering carry. Its spans' maps composed apart from their own, each rounding its own way, a
    walk's cotangent was lost where the forward's frame rounded a decay away and a span's own constant passed
    float32's range where the walk's did not. A span's sums of `w`'s and `u`'s gradients are fp32, as fla's
    fused recurrent backward's, compensated under the run's accurate forms (`_added`)."""
    operands = (k, v, w, u, starts, alpha, beta, eps, dy, final_alpha, final_beta, final_eps)
    exact = generation.exact_sums()

    def entry(*refs):
        given, made = refs_of(refs, operands)
        k_ref, v_ref, w_ref, u_ref, starts_ref, *carries, dy_ref = given[:9]
        dk_ref, dv_ref, dw_ref, du_ref, *leaving_refs, kept_ref = made
        first = Program(shape, starts_ref, block=0)
        zero = jnp.zeros((shape.lanes,), jnp.float32)

        def span(i, after):
            program = Program(shape, starts_ref, block=shape.spans - 1 - i)
            decay, bonus = program.parameter(w_ref), program.parameter(u_ref)

            def inputs(tokens):
                return _pairs(program, tokens, k_ref, v_ref)

            def advance(t, carry, k_t, v_t):
                return _stepped(program, t, carry, k_t, v_t, decay)

            def adjoint(carried, t, read, dy_t, k_t, v_t):
                after, (dw_sum, du_sum) = carried
                terms = _read(read, k_t, v_t, bonus)
                before, grads = _token_back(program, t, k_t, v_t, dy_t, read, terms, decay, after)
                dk, dv, dw, du = grads
                program.stored(dk_ref, t, dk)
                program.stored(dv_ref, t, dv)
                return before, (_added(dw_sum, dw, exact), _added(du_sum, du, exact))

            entering = tuple(program.summary(ref) for ref in carries)
            empty = (zero,) * (1 + exact)
            before, sums = program.replay(kept_ref, entering, (after, (empty, empty)), dy_ref, inputs,
                                          advance, adjoint)
            # Each span contributes its own partial sums to XLA.
            for ref, parts in zip((dw_ref, du_ref), sums, strict=True):
                program.summarised(ref, sum(parts[1:], parts[0]))
            return before

        final = tuple(first.summary(ref) for ref in given[9:])
        leaving = jax.lax.fori_loop(0, shape.spans, span, final)
        for ref, value in zip(leaving_refs, leaving, strict=True):
            first.summarised(ref, value)

    once = outputs.output(jnp.float32, outputs.axis(k, 0), 1, outputs.axis(k, 2))
    out_type = (per_token(k, k.dtype), per_token(v, v.dtype), per_span(k, shape), per_span(k, shape),
                *(once for _ in range(3)))
    return launch(entry, shape, "wkv4_walk_backward", out_type, operands, scratch=(shape.checkpoints(),),
                  whole=True)


def _spans(shape: Walk, starts, like):
    """Each span's tokens in its row and whether a document starts in it, `[B, spans, D]` each as `like`
    (`rwkv4.SpanCarry`'s)."""
    tokens = jnp.broadcast_to(jnp.asarray(shape.tokens(), like.dtype)[None, :, None], like.shape)
    return tokens, jnp.broadcast_to(walks.fresh(shape, starts), like.shape)


class _Carry(NamedTuple):
    """`rwkv4.SpanCarry` as the template's join holds it: its numerator a scaled value (`walks.extended`,
    `dew.algebra.scaled.Scaled`), `rwkv4.joined` reading each field by its name alike."""

    numerator: jax.Array | scaled.Scaled
    denominator: jax.Array | scaled.Scaled
    top: jax.Array
    tokens: jax.Array
    fresh: jax.Array


def _weighed(kept, earlier, added_, later):
    """Two spans' scaled values (`walks.extended`) at their larger maximum, `rwkv4.joined`'s weighing."""
    return added(multiplied(earlier, extended(kept, 0)), multiplied(later, extended(added_, 0)))


def _joined(carries: tuple, given: tuple, decay, shape: Walk, starts) -> tuple:
    """Each span's carry as its walk enters it, `(alpha, beta, eps)` `[B, spans, D]`: `given` (the call's
    entering carry, `[B, D]` each) joined with the spans' (`carries`, from an empty past, the numerator a
    running sum's value and scale) by the portable scan's operator (`rwkv4.joined`) over XLA's associative
    scan, the numerators scaled (`walks.extended`): a span's from none is its last less its entering one's
    decayed share, past float32's largest where every value is in it."""
    from dew.nn.kernels import rwkv4

    numerator, scale, beta, top = carries
    tokens, fresh = _spans(shape, starts, top)
    spans = _Carry(extended(numerator, 64.0 * scale), beta, top, tokens, fresh)
    edge = _Carry(extended(given[0][:, None], 0), given[1][:, None], given[2][:, None],
                  jnp.zeros_like(tokens[:, :1]), jnp.zeros_like(fresh[:, :1]))
    ordered = jax.tree.map(lambda *parts: jnp.concatenate(parts, axis=1), edge, spans)
    joined = jax.lax.associative_scan(rwkv4.joined(decay, numerators=_weighed), ordered, axis=1)
    entered = jax.tree.map(lambda value: value[:, :-1], joined)
    return valued(entered.numerator), entered.denominator, entered.top


def _forward(k, v, w, u, state, starts, shape: Walk):
    """`(outputs, final carry [B, 3, D], each span's entering carry)`."""
    given = (state[:, 0], state[:, 1], state[:, 2])
    alpha, beta, eps = state[:, 0, None], state[:, 1, None], state[:, 2, None]
    if shape.spans > 1:
        alpha, beta, eps = _joined(summaries(k, v, w, starts, shape=shape), given, w, shape, starts)
    out, *last = walked(k, v, w, u, starts, alpha, beta, eps, shape=shape)
    final = jnp.stack([value[:, -1] for value in last], axis=1)
    return out, final, (alpha, beta, eps)


def _primal(k, v, w, u, state, starts, shape: Walk):
    return _forward(k, v, w, u, state, starts, shape)[:2]


def _forward_rule(k, v, w, u, state, starts, shape: Walk):
    out, final, entering = _forward(k, v, w, u, state, starts, shape)
    return (out, final), (k, v, w, u, starts, entering)


def _backward_rule(shape: Walk, residuals, cotangents):
    k, v, w, u, starts, entering = residuals
    dy, dfinal = cotangents
    final = tuple(dfinal[:, slot, None].astype(jnp.float32) for slot in range(3))
    dk, dv, dw, du, *leaving = walked_back(k, v, w, u, starts, *entering, dy, *final, shape=shape)
    dstate = jnp.stack([value[:, 0] for value in leaving], axis=1)
    # The spans' and rows' partials summed as their walk summed them: fp32, or compensated under the run's
    # accurate forms.
    summed = compensated_sum if generation.exact_sums() else fp32_sum
    return dk, dv, summed(dw, (0, 1)), summed(du, (0, 1)), dstate, None


_scan = derivatives.bind(
    derivatives.Statement("test_the_wkv4_scan_holds_its_orders",
                          law=derivatives.Reverse(_forward_rule, _backward_rule), nondiff_argnums=(6,)),
    derivatives.Realization(_primal, kind=derivative_kinds.KernelGlue()))


def wkv4(w, u, k, v, state, starts, *, family: mosaic.Family, interpret: bool = False):
    """`kernels.rwkv4.wkv4` on the kernels: the decay `w` and bonus `u` `[D]` fp32, keys and values `[B, T,
    D]` (`D` whole warpgroups of channels), the carry entering `state` `[B, 3, D]` fp32,
    `starts` `[B, T]` packed documents' first tokens or None. The output takes the common dtype of
    the keys and values. The final carry is `[B, 3, D]` fp32."""
    rows, length, channels = k.shape
    shape = walk(rows, length, channels, family, interpret)
    flags = None if starts is None else jnp.asarray(starts, jnp.int8)
    return _scan(k, v, w, u, state, flags, shape)
