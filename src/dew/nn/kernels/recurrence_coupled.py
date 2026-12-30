"""A coupled momentum's chunked op (`recurrence.Hooks.coupled`, row 1454; fla's momentum_delta_rule, which
has no kernel): Momentum DeltaNet's memory and momentum, a pair of states a head under a 2x2 triangular
transition of scalars, on the portable math's walk (`recurrence_mainloop.xla_mainloop`) of the chunk forms
written from its token map (`forms`), with the chunked op's own padding, packed documents' resets and token
entry.

The pair `(h, m)`, keys by values each, updated token by token, its second state's input reading the first
as the token enters it,

    m_t = mu_t m_{t-1} + B_t (U_t + C_t^T h_{t-1})^T,    h_t = alpha_t h_{t-1} + lam_t m_t,
    o_t = Q_t^T h_t + R_t,

`alpha = exp(g)`, `mu = exp(log_mu)` and `lam = -beta` scalars, `B` the keys, `U` the values negated and `C`
its erase keys (`_token_parts`): a 2x2 triangular transition on the pair beside the input's rank one. Over a
chunk from the pair `(h_0, m_0)` entering it, the inputs `w_t = U_t + C_t^T h_{t-1}` solve the unit
lower-triangular system

    (I - L) W = U + diag(A_{t-1}) C h_0 + diag(b_{t-1}) C m_0,    L_ts = g(s, t - 1) C_t . B_s  (s < t),
    o = diag(A) Q h_0 + diag(b) Q m_0 + (g o Q B^T) W + R,
    h_C = A_C h_0 + b_C m_0 + (B o g(., C))^T W,    m_C = m(0, C) m_0 + (B o m(., C))^T W,

with `A_t` the alphas' product to `t`, `m(s, t)` the mus' over `(s, t]`, `g(s, t) = sum_{s <= r <= t}
a(r, t) lam_r m(s, r)` and `b_t` its sum from the entering momentum (`_decayed_floats`). A 2x2 product has no
logarithm, so its sums are running products a token at a time. In the run's fast forms (the default,
`numerics.Numerics.forms`) each is a float, every product a matrix product and the solve one triangular solve
(`_floats_stepped`): the references' arithmetic (fla's `chunk_momentum_delta_rule`, in float32) at
their accuracy. In the accurate forms (`Numerics.accurate`) each sum is a scaled value (`dew.nn.scaled`)
held at its own range: a decay past float32's least normal is kept, and no sum is divided by another's
(`_exponential`). Each term a sum weighs is brought into it once, the memory's and the outputs' terms summed
in scaled arithmetic and landed once (`_sum`, `_summed`): a term past float32's range where the result is not
cancels before it is rounded, as the token walk's running state does, and a read of the entering pair
(`_read`) a key at a time, weighed after; each result the float computation's where it is its own (`_landed`).
The solve there is one forward substitution in scaled arithmetic (`_substituted`), its system's weights and
sides never landed, its step's (`Forms.step`'s `kept`), which the outputs read again. The chunk's adjoint is
its token walk's (`replay`), differentiated, as the single state's is, its faint decays never landed alone
(`_decayed`). A packed document's first token (`recurrence_forms.RESET`) enters a zero pair: its decays and
its correction zero, the walk's pair selected to zero. Its walks take no document's window or a walk's own
hooks: a coupled call walks no forked documents (`chunked`)."""

from __future__ import annotations

import functools
import math
import operator
import types
from collections.abc import Callable, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.custom_batching import custom_vmap
from typing_extensions import TypeIs

from dew.nn import scaled
from dew.nn.float_bits import exact_power2
from dew.nn.precision import power2, widened
from dew.nn.sharding import varying_like

from . import generation, recurrence, recurrence_mainloop
from .decays import exp, scalar_case_batch, shifted_back
from .recurrence_forms import (
    FORMS_HELD,
    RESET,
    Forms,
    Transition,
    carry_type,
    one_token,
    replay_backward,
    scaled_read,
)


def chunked(hooks: recurrence.Hooks, given: dict, query, key, value, g, beta, operands, *, chunk_size: int,
            scale: float, work, dtype):
    """A coupled momentum's chunked op (`recurrence.Hooks.coupled`, `recurrence_chunk.chunk`'s, after its
    prologue) on the portable math alone: `xla_mainloop` walking the pair's forms (`forms`), its erase key
    the keys' or its own (each key head's over its value heads), its packed documents' resets the walk's;
    `(output [B, S, Hv, Dv] in dtype, final pair [B, Hv, 2, Dk, Dv])`, the epilogue's norm in `work`."""
    if operands.loads is not None:
        raise ValueError("a coupled momentum's call walks no forked documents (`Chunk.loads`): its memory "
                         "and momentum enter a sequence's first token alone")
    wide_key = key.astype(work)
    erase = wide_key if hooks.erase == 'tied' else given['erase_key'].astype(work)
    erase = jnp.repeat(erase, value.shape[2] // erase.shape[2], axis=2)
    out, final = recurrence_mainloop.xla_mainloop(
        recurrence_mainloop.Tiles(chunk_size), query, wide_key, value, g, beta, operands.state,
        operands.starts, scale=scale, delta=True, dtype=work,
        coupled=(erase, given['momentum_decay'].astype(work)))
    return recurrence.normed(hooks, out, given, work).astype(dtype), final


@functools.lru_cache(maxsize=FORMS_HELD)
def forms(form: Transition) -> Forms:
    """A coupled pair's chunk forms (the module's account), `recurrence_forms.Forms`' contract over the pair
    `[2, keys, values]`, the memory first: `prepare(chunk)` a chunk's values that read no state, `step(pair,
    prepared)` the pair after the chunk and the inputs it solved, `mapped(prepared, pair, kept)` its outputs
    from the pair entering it, `replay(chunk, pair)` the chunk walked token by token and `backward(chunk,
    pair, d_pair, d_outputs)` its derivative."""
    reader_scale, magnified = form.reader

    def prepare(chunk):
        tokens = jax.vmap(lambda token: _chunk_parts(form, token, magnified))(chunk)
        return _prepared(*tokens, reader_scale=reader_scale)

    def replay(chunk, pair):
        return _replayed(form, chunk, pair, magnified, reader_scale)

    return Forms(prepare, _stepped, _mapped, replay, functools.partial(replay_backward, replay))


def _chunk_parts(form: Transition, token: Mapping, magnified) -> tuple:
    """One token's parts at its operands, each in float32 at least: the exponents of its decays `alpha` and
    `mu` and its second state's weight `lam = -beta`, scalars; its input's keys `B` and negated values `U`;
    its correction's erase keys `C`, zero where a document starts at it (`cut`, which it reads nothing of
    the pair entering); the reader `Q` (a magnifying scale's multiplied in, `Transition.reader`) and the free
    readout `R`, zero."""
    first, second = (jnp.reshape(widened(token[name]), ()) for name in ("g", "mu"))
    cut = jnp.asarray(token[RESET], jnp.bool_) if form.reset else jnp.zeros((), jnp.bool_)
    values = -widened(token["v"])
    reader = widened(token["q"])
    if magnified is not None:
        reader = jnp.asarray(magnified, reader.dtype) * reader
    return (first, second, -widened(token["beta"]), widened(token["k"]), values,
            jnp.where(cut, 0.0, widened(token["p"])), reader, jnp.zeros_like(values), cut)


def _decayed(state, exponent, cut) -> tuple:
    """`exp(exponent) state` as a factor and a term, `factor state + term`, zero where `cut`: the walk's own
    decay (`decays.exp`) the factor where it is a normal float, the token walk's rounding, its expression the
    walk's; beneath float32's least normal the factor zero and the term the remainder's exponential times the
    state scaled by the base-2 exponent's nearest integer power of two first (`precision.power2`), so the
    product and its derivative in the exponent stay what the decay of a large state leaves (exp(-120) over
    2^100), as the chunk's forms keep them (`_exponential`), never the decay landed alone, nor a cotangent
    scaled beneath the least normal before the state it meets (power2's pullback scales its cotangent
    first)."""
    decay = exp(exponent)
    # A faint decay's exponent above the least any finite state outlives (beneath it, an exact zero's -inf
    # or float32's least, the decay of the largest state underflows, read as none): neither arm reads -inf
    # less its own nearest integer, NaN, nor differentiates through it.
    limits = np.finfo(decay.dtype)
    outlived = -(limits.maxexp - limits.minexp + limits.nmant + 2) * math.log(2.0)
    faint = (jnp.abs(decay) < limits.tiny) & (exponent > outlived) & ~cut
    exponent = jnp.where(faint, exponent, 0.0)
    high, low = scaled.base2(exponent)
    whole = lax.stop_gradient(jnp.round(high))
    fraction = (high - whole) + low
    split = jnp.exp(fraction * np.asarray(math.log(2), fraction.dtype)) * power2(state, whole)
    return jnp.where(cut | faint, 0.0, decay), jnp.where(faint, split, 0.0)


FLOOR = -(1 << 16)
"""The least power of two a chunk's decayed sum is held at (`_floored`): one below it is zero, as each
term it weighs (a float32's or a float64's, at most `2^1024`) lands at zero beneath it."""

SUMS_REACH = -FLOOR + 1
"""The bound a decayed sum's exponent is held within (`scaled.Scaled.reach`): `FLOOR` below, and above the
sums' own, each a chunk's decays at most 1 weighing its tokens' write gates, at most a float64's `2^1024`
times its tokens."""


def _exponential(exponent, cut) -> scaled.Scaled:
    """`exp(exponent)` as a scaled value, zero where `cut` (a document's first token): the walk's own decay
    (`decays.exp`, fp32's rounding) where it is a normal float, exactly as a scaled value; else its power of
    two the base-2 exponent's nearest integer and its significand the remainder's exponential (`windows`'
    factors' form), zero below `FLOOR`: a decay past float32's least normal kept, and an ordinary one the
    token walk's own."""
    natural = exp(exponent)
    ordinary = jnp.isfinite(natural) & (natural >= np.finfo(natural.dtype).tiny)
    high, low = scaled.base2(exponent)
    held = (high > FLOOR) & ~cut
    high, low = jnp.where(held, high, 0.0), jnp.where(held, low, 0.0)
    whole = jnp.floor(high)
    whole = whole + (high - whole >= 0.5).astype(high.dtype)
    fraction = (high - whole) + low
    significand = jnp.where(held, jnp.exp(fraction * np.asarray(math.log(2), fraction.dtype)), 0.0)
    split = scaled.normalized(significand, whole.astype(jnp.int32), SUMS_REACH)
    exact = scaled.scaled(jnp.where(ordinary, natural, 0.0))
    return scaled.where(ordinary & ~cut, exact, split)


def _floored(value: scaled.Scaled) -> scaled.Scaled:
    """A decayed sum held within `SUMS_REACH`: zero below `FLOOR` (`FLOOR`'s account), its reach restated."""
    kept = value.exponent >= FLOOR
    return scaled.Scaled(jnp.where(kept, value.significand, 0.0), jnp.where(kept, value.exponent, 0),
                         SUMS_REACH)


ORDINARY = 2.0 ** -90
"""The least magnitude a float result is taken at for its scaled twin (`_taken`): every term it flushed,
under float32's least normal, at most 2^-118 together over 256 terms, beneath its rounding."""


def _taken(running, twin: scaled.Scaled):
    """Where a float result is its own (`_ordinary`, `_landed`): finite, and ordinary (`ORDINARY`) or zero
    where its scaled twin is; no term of it then overflowed, and those it flushed are beneath its rounding."""
    zero = (running == 0) & (twin.significand == 0)
    return jnp.isfinite(running) & ((jnp.abs(running) >= ORDINARY) | zero)


def _ordinary(running, twin: scaled.Scaled, faint) -> scaled.Scaled:
    """A decayed sum the float running product's (its FMA-contracted rounding, as the token walk's) where it
    is its own (`_taken`) and no decay of the chunk is `faint` (beneath float32's least normal, which the
    float's products would have read as zero); else its scaled twin's, past the float's range."""
    taken = _taken(running, twin) & ~faint
    exact = scaled.scaled(jnp.where(taken, running, 0.0))
    return scaled.Scaled(jnp.where(taken, exact.significand, twin.significand),
                         jnp.where(taken, exact.exponent, twin.exponent), SUMS_REACH)


def _landed(running, twin: scaled.Scaled, flushed=None):
    """A result the float computation's (matrix products' rounding, as the token walk's) where it is its own
    (`_taken`) and no decayed sum's product with a value it went on to multiply flushed (`flushed`,
    `_weighed`); else its scaled twin's landed once, past the float's range."""
    taken = _taken(running, twin)
    if flushed is not None:
        taken = taken & ~flushed
    return jnp.where(taken, running, scaled.landed(twin))


def _weighed(values, sums: scaled.Scaled):
    """`values` weighed by their decayed sums (`scaled.applied`: no intermediate leaves the range its result
    does not), and where a product flushed beneath float32's least normal though neither factor is zero, as
    0 or 1 (`_reached`)."""
    weighed = scaled.applied(values, sums)
    flushed = (values != 0) & (sums.significand != 0) & (jnp.abs(weighed) < np.finfo(weighed.dtype).tiny)
    return weighed, flushed.astype(weighed.dtype)


def _reached(product) -> jax.Array:
    """Which entries a matrix product of flushed products' indicators (`_weighed`) and nonzero values'
    reached (`_landed`'s `flushed`)."""
    return product > 0


def _decayed_floats(alpha, mu, lam) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A chunk's sums from its decays `alpha` and `mu` and weights `lam` `[C]` as floats, a token at a time,
    each a running product (its FMA-contracted rounding, as the token walk's): `g` `[C, C + 1]`, row t
    `g(s, t)` at column `s + 1` for token `s` (none past `t`) and `b_t` at column zero; the last token's
    `m(., C)` `[C + 1]` (`m(0, C)` at column zero), and `A` `[C]`. `m(s, t) = mu_t m(s, t - 1)`, one at
    `s = t`; `g(s, t) = alpha_t g(s, t - 1) + lam_t m(s, t)`."""
    tokens = lam.shape[-1]
    own = jnp.eye(tokens + 1, dtype=jnp.bool_)[1:]

    def token(carried, step):
        g, m, kept = carried
        a, u, weight, mine = step
        m = jnp.where(mine, 1.0, m * u)
        g = a * g + weight * m
        kept = kept * a
        return (g, m, kept), (g, kept)

    zeros = jnp.zeros((tokens + 1,), lam.dtype)
    carried = tuple(varying_like(x, alpha, mu, lam) for x in (zeros, zeros.at[0].set(1.0),
                                                                  jnp.ones((), lam.dtype)))
    (_, last, _), (g, kept) = lax.scan(token, carried, (alpha, mu, lam, own))
    return g, last, kept


def _decayed_sums(alpha: scaled.Scaled, mu: scaled.Scaled, lam
                  ) -> tuple[scaled.Scaled, scaled.Scaled, scaled.Scaled]:
    """A chunk's sums from its decays `alpha` and `mu` (scaled values) and weights `lam` `[C]`, a token at a
    time, each a running product of scaled values (`dew.nn.scaled`: a 2x2 product's sums reach past
    float32's range where the terms they weigh do not) beside its float twin (`_decayed_floats`), the float's
    where it is ordinary (`_ordinary`), in `_decayed_floats`' layout."""
    tokens = lam.shape[-1]
    # The sums in the widest of their factors' types (a float64 decay beside a float32 gate's, x64's).
    lam = lam.astype(jnp.result_type(alpha.significand, mu.significand, lam))
    own = jnp.eye(tokens + 1, dtype=jnp.bool_)[1:]
    weights = scaled.scaled(lam)
    floats = (scaled.landed(alpha).astype(lam.dtype), scaled.landed(mu).astype(lam.dtype))
    tiny = np.finfo(lam.dtype).tiny
    faint = jnp.any(jnp.stack([(jnp.abs(running) < tiny) & (twin.significand != 0)
                               for running, twin in ((floats[0], alpha), (floats[1], mu))]))

    def token(carried, step):
        g, m, kept = (scaled.Scaled(significand, exponent, SUMS_REACH) for significand, exponent in carried)
        a, u, weight, mine = step
        one = scaled.one_like(m.significand)
        m = _floored(scaled.where(mine, one, scaled.mul(m, u)))
        g = _floored(scaled.add(scaled.mul(a, g), scaled.mul(weight, m)))
        kept = _floored(scaled.mul(kept, a))
        held = tuple((x.significand, x.exponent) for x in (g, m, kept))
        return held, (held[0], held[2])

    # The carries typed as the tokens vary (a checked `shard_map`'s manual axes), as a step's outputs vary.
    def seeded(*parts):
        return tuple(varying_like(x, alpha.significand, mu.significand, lam) for x in parts)

    zeros, exponents = jnp.zeros((tokens + 1,), lam.dtype), jnp.zeros((tokens + 1,), jnp.int32)
    carried = (seeded(zeros, exponents), seeded(zeros.at[0].set(1.0), exponents),
               seeded(jnp.ones((), lam.dtype), jnp.zeros((), jnp.int32)))
    (_, (last, last_exponent), _), ((g, g_exponent), (kept, kept_exponent)) = lax.scan(
        token, carried, (alpha, mu, weights, own))
    g_f, last_f, kept_f = _decayed_floats(*floats, lam)
    return (_ordinary(g_f, scaled.Scaled(g, g_exponent, SUMS_REACH), faint),
            _ordinary(last_f, scaled.Scaled(last, last_exponent, SUMS_REACH), faint),
            _ordinary(kept_f, scaled.Scaled(kept, kept_exponent, SUMS_REACH), faint))


def _shifted(value: scaled.Scaled, first: float) -> scaled.Scaled:
    """`value` a token back along its first axis, the chunk's first token's `first` (zero or one), each part
    shifted as a float is (`decays.shifted_back`)."""
    return scaled.Scaled(shifted_back(value.significand, first), shifted_back(value.exponent, 0), value.reach)


def _sliced(value: scaled.Scaled, index) -> scaled.Scaled:
    """`value` at `index`."""
    return scaled.Scaled(value.significand[index], value.exponent[index], value.reach)


LOCAL_REACH = SUMS_REACH + 2048
"""The bound a chunk's scaled sum of weighed products holds its exponent within (`_summed`): a decayed sum's
(`SUMS_REACH`) beside a float64 product's range and the chunk's tokens."""


class Chunked[F](NamedTuple):
    """A chunk's values that read no state (`_prepared`), its decayed sums floats in the fast forms
    (`_decayed_floats`), scaled values in the accurate ones (`_decayed_sums`), each brought into its term
    once, none divided by another's factor: the system's strictly lower part `L` (`L_ts = g(s, t - 1) C_t .
    B_s`), scaled never landed (`_substituted`) where its sums are, the tokens' inputs `U`
    and corrections `C`, the entering memory's and momentum's factors a token back (`A_{t-1}`, `b_{t-1}`),
    the queries' dots with the keys and their sums `g(s, t)`, the entering memory's factors to each token
    (`A_t`), the queries and the momentum's factors to each token (`b_t`), the free readouts, the keys and
    their sums to the chunk's end by the memory (`g(s, C)`) and the momentum (`m(s, C)`), and the entering
    memory's, momentum's and momentum's own factors there (`A_C`, `b_C`, `m(0, C)`). Each decayed sum and each
    value weighed by one (`F`) a float in the fast forms, a scaled value in the accurate ones."""

    lower: F
    inputs: jax.Array
    corrections: jax.Array
    kept_before: F
    momentum_before: F
    dots: jax.Array
    sums: F
    kept_to: F
    queries: jax.Array
    momentum: F
    free: jax.Array
    keys: jax.Array
    memory_sums: F
    momentum_sums: F
    kept: F
    entering_momentum: F
    momentum_kept: F


Prepared = Chunked[scaled.Scaled] | Chunked[jax.Array]
"""A chunk's prepared values (`_prepared`): scaled in the accurate forms, floats in the fast ones."""


def _in_floats(chunk: Prepared) -> TypeIs[Chunked[jax.Array]]:
    """Whether `chunk` holds floats (the fast forms'), not scaled values."""
    return not isinstance(chunk.lower, scaled.Scaled)


Index = int | slice | tuple[types.EllipsisType | int | slice, ...]
"""An index of a chunk's sums (`_laid_out`'s `part`)."""


def _laid_out[F](sums: tuple[F, F, F], overlaps: F, b, u, c, q, r, *, back: Callable[[F, float], F],
                 part: Callable[[F, Index], F], times: Callable[[F, F], F]) -> Chunked[F]:
    """`Chunked`'s layout of a chunk's sums `(g, last, kept)` (`_decayed_sums`' or `_decayed_floats`'), its
    overlaps `C B^T` and its tokens' parts, read alike in either representation: `back` a token back, `part`
    an index, `times` a weighing."""
    g, last, kept = sums
    before = back(g, 0.0)
    ends = part(g, -1)
    return Chunked(
        lower=times(overlaps, part(before, (..., slice(1, None)))), inputs=u, corrections=c,
        kept_before=back(kept, 1.0), momentum_before=part(before, (..., 0)), dots=q @ b.T,
        sums=part(g, (..., slice(1, None))), kept_to=kept, queries=q, momentum=part(g, (..., 0)), free=r,
        keys=b, memory_sums=part(ends, slice(1, None)), momentum_sums=part(last, slice(1, None)),
        kept=part(kept, -1), entering_momentum=part(ends, 0), momentum_kept=part(last, 0))


def _prepared(first, second, lam, b, u, c, q, r, cut, *, reader_scale: float | np.floating) -> Prepared:
    """A chunk's values that read no state (`Chunked`), from its tokens' parts (`_chunk_parts`): in the fast
    forms (the default) floats, the decays the walk's own exponentials (`decays.exp`) zero where `cut`, their
    sums the float running products (`_decayed_floats`) and every overlap a matrix product, the references'
    arithmetic at their accuracy; in the accurate forms (`Numerics.accurate`) scaled values, each kept past
    float32's range. One layout, its parts read alike in either (`_laid_out`)."""
    q = reader_scale * q
    if generation.numerics().accurate:
        alpha, mu = _exponential(first, cut), _exponential(second, cut)
        # Each overlap `C_t . B_s` a key at a time in scaled arithmetic, never rounded alone beneath the least
        # normal before its weight (2^-150 over 2^100).
        overlaps = _summed(_outer, (c.T, b.T), (c.shape[0], b.shape[0]))
        return _laid_out(_decayed_sums(alpha, mu, lam), overlaps, b, u, c, q, r, back=_shifted, part=_sliced,
                         times=scaled.mul)
    alpha, mu = (jnp.where(cut, 0.0, exp(x)) for x in (first, second))
    sums = _decayed_floats(alpha, mu, lam.astype(jnp.result_type(alpha, mu, lam)))
    return _laid_out(sums, c @ b.T, b, u, c, q, r, back=shifted_back, part=operator.getitem,
                     times=operator.mul)


def _sum(first, *rest) -> scaled.Scaled:
    """The terms' sum in scaled arithmetic, each a float or a scaled value: a term past the format's range
    where the sum is not cancels before it is rounded (2^127 entering both states under decays and write
    gates of one: `b_2 M_0` is -2^128 where the memory leaving is -2^127)."""
    total = first if isinstance(first, scaled.Scaled) else scaled.scaled(first)
    for term in rest:
        total = scaled.add(total, term if isinstance(term, scaled.Scaled) else scaled.scaled(term))
    return total


def _total(value: scaled.Scaled) -> scaled.Scaled:
    """`value`'s sum over its first axis in scaled arithmetic at once: each term's significand moved to the
    largest exponent among the nonzero ones (exact, a power of two, at most its format's `shift`, as
    `scaled.add` aligns), the moved significands summed once in float and renormalized."""
    live = value.significand != 0
    top = jnp.max(jnp.where(live, value.exponent, jnp.iinfo(jnp.int32).min), axis=0)
    top = jnp.where(jnp.any(live, axis=0), top, 0)
    form = value.format
    moved = value.significand * exact_power2(jnp.clip(value.exponent - top, -form.shift, 0),
                                             value.significand.dtype)
    widened = value.reach + form.shift + form.mantissa + 3 + math.ceil(math.log2(max(value.shape[0], 2)))
    return scaled.normalized(jnp.sum(moved, axis=0), top, widened)


def _column(value: scaled.Scaled) -> scaled.Scaled:
    """A token's factor `[C]` laid over its row's values `[C, 1]`."""
    return _sliced(value, (..., None))


def _summed(factors, operands: tuple, shape: tuple[int, ...], weights: scaled.Scaled | None = None
            ) -> scaled.Scaled:
    """`sum_s weights_s x_s y_s` (the products alone where `weights` is None), `(x_s, y_s)` the
    `factors(*operands_s)` over the operands' and the weights' first axis, a term at a time in scaled
    arithmetic. A factor of None is the identity when only one operand accompanies its held weight.
    The sum keeps products past the format's range where
    the total is not kept (`g(1, 2) w_1` -2^128 where the memory leaving is -2^127),
    and a product beneath its least normal kept for the weight that raises it (`q M` 2^-129 under a weight
    of -16, -2^-125), its carry typed as its operands vary (a checked `shard_map`'s)."""
    def term(total, step):
        *each, significand, exponent = step
        x, y = factors(*each)
        weighed = scaled.scaled(y)
        if x is not None:
            weighed = scaled.mul(scaled.scaled(x), weighed)
        if weights is not None:
            weighed = scaled.mul(weighed, scaled.Scaled(significand, exponent, weights.reach))
        total = scaled.add(scaled.Scaled(total[0], total[1], LOCAL_REACH), weighed)
        return (total.significand, total.exponent), None

    count = operands[0].shape[0]
    held = ((jnp.zeros((count,), operands[0].dtype), jnp.zeros((count,), jnp.int32)) if weights is None
            else (weights.significand, weights.exponent))
    # The sum in the widest of its terms' types (a float64 weight beside float32 factors, x64's).
    wide = jnp.result_type(*operands, held[0])
    zero = tuple(varying_like(jnp.zeros(shape, kind), *operands, *held) for kind in (wide, jnp.int32))
    (significand, exponent), _ = lax.scan(term, zero, (*operands, *held))
    return scaled.Scaled(significand, exponent, LOCAL_REACH)


def _outer(left, right) -> tuple:
    """A column of `left` beside a row of `right`: their outer product's factors (`_summed`)."""
    return left[:, None], right[None, :]


def _read(vectors, state) -> scaled.Scaled:
    """Each token's vector's read of a state, `vectors @ state` `[C, V]`, a key at a time in scaled
    arithmetic (`_summed`), weighed after by a decayed sum: no read overflows before its decay where the
    token walk's of the decayed state does not, and none flushes after it where the read is normal (a query
    of 1/2 each of four keys over a memory of 2^127 under a decay of 1/2; a decay of exp(-86) over a memory
    of 2^20)."""
    return _summed(_outer, (vectors.T, state), (vectors.shape[0], state.shape[-1]))


def _substituted(lower: scaled.Scaled, sides: scaled.Scaled):
    """`W` of `(I - L) W = sides`, a token at a time in scaled arithmetic, the chunk's one solve: each row its
    side plus the earlier rows' weights by `L`, both scaled, never landed alone, summed in scaled arithmetic
    (`_total`) and landed once: a side past the format's range that the correction brings back (2^127
    entering the memory and -2^127 the momentum under decays and write gates of one: a side 2^128 where the
    input is 2^127) and a weight beneath its least normal that a large earlier row raises (`L_21 = -2^-155`
    over `w_1 = 2^100`, -2^-55) each kept."""
    def row(w, t):
        weights = scaled.Scaled(lower.significand[t][:, None], lower.exponent[t][:, None], lower.reach)
        products = scaled.mul(weights, scaled.scaled(w))
        side = scaled.Scaled(sides.significand[t], sides.exponent[t], sides.reach)
        return w.at[t].set(scaled.landed(scaled.add(side, _total(products)))), None

    start = varying_like(jnp.zeros(sides.shape, sides.significand.dtype), lower.significand,
                         sides.significand)
    w, _ = lax.scan(row, start, jnp.arange(lower.shape[0]))
    return w


def _inputs(chunk: Chunked[scaled.Scaled], pair):
    """A chunk's inputs `W` from the pair entering it: the system solved once in scaled arithmetic
    (`_substituted`) against each token's input and its correction's reads of the entering memory and
    momentum, each weighed by its factor, the sides never landed."""
    sides = _sum(chunk.inputs, scaled.mul(_read(chunk.corrections, pair[0]), _column(chunk.kept_before)),
                 scaled.mul(_read(chunk.corrections, pair[1]), _column(chunk.momentum_before)))
    return _substituted(chunk.lower, sides)


def _leaving(entering_terms: tuple, keys, w, sums: scaled.Scaled):
    """A state leaving a chunk: its entering terms (`(state, factor)` pairs) and the chunk's writes `B^T W`
    weighed by their sums to its end, the float computation's where it is its own (`_landed`), else its
    twin's in scaled arithmetic."""
    written = _summed(_outer, (keys, w), (keys.shape[-1], w.shape[-1]), sums)
    twin = _sum(*(scaled.mul(scaled.scaled(state), factor) for state, factor in entering_terms), written)
    weighed, flushed = _weighed(w, _column(sums))
    running = sum((scaled.applied(state, factor) for state, factor in entering_terms), keys.T @ weighed)
    return _landed(running, twin, _reached((keys != 0).astype(w.dtype).T @ flushed))


def _stepped(pair, chunk: Prepared):
    """The pair after a prepared chunk and the chunk's inputs it solved (`forms`' `step`, kept for
    `_mapped`): the memory the entering memory decayed, the entering momentum weighed by its factor and the
    chunk's writes weighed by theirs; the momentum the entering one decayed and the chunk's writes
    (`_leaving`; in floats where the chunk's values are, `_floats_stepped`)."""
    if _in_floats(chunk):
        return _floats_stepped(chunk, pair)
    w = _inputs(chunk, pair)
    memory = _leaving(((pair[0], chunk.kept), (pair[1], chunk.entering_momentum)), chunk.keys, w,
                      chunk.memory_sums)
    momentum = _leaving(((pair[1], chunk.momentum_kept),), chunk.keys, w, chunk.momentum_sums)
    return jnp.stack([memory, momentum]), w


def _weighted_dots(dots: scaled.Scaled, values, weights: scaled.Scaled) -> scaled.Scaled:
    transposed = scaled.Scaled(dots.significand.T[..., None], dots.exponent.T[..., None], dots.reach)
    crossed = scaled.mul(weights, transposed)
    shape = dots.significand.shape[0], values.shape[-1]
    return _summed(lambda v: (None, v[None, :]), (values,), shape, crossed)


@custom_vmap
def _scored(queries, keys, dots, values, weights):
    """Keep the scaled recovery conditional even when chunks and heads are vmapped."""
    def ordinary(q, k, local, inputs, factors):
        del k
        return _summed(_outer, (local.T, inputs), (q.shape[0], inputs.shape[-1]), factors)

    def recover(q, k, local, inputs, factors):
        # The ordinary score may overflow before its decay and corrected value bring it into range.
        made = _read(q, k.T)
        kept = scaled.where(jnp.isfinite(local), scaled.scaled(local), made)
        return _weighted_dots(kept, inputs, factors)

    for _ in range(dots.ndim - 2):
        ordinary, recover = jax.vmap(ordinary), jax.vmap(recover)
    return lax.cond(jnp.any(~jnp.isfinite(dots)), recover, ordinary, queries, keys, dots, values, weights)


_scored.def_vmap(functools.partial(scalar_case_batch, _scored))


def _floats_stepped(chunk: Chunked[jax.Array], pair) -> tuple:
    """`_stepped`'s pair and inputs in floats: the system `(I - L) W` solved once by a triangular solve
    against each token's input and its correction's reads of the entering pair weighed by their factors,
    and the pair leaving the chunk."""
    sides = (chunk.inputs + (chunk.corrections @ pair[0]) * chunk.kept_before[:, None]
             + (chunk.corrections @ pair[1]) * chunk.momentum_before[:, None])
    identity = jnp.eye(chunk.lower.shape[0], dtype=chunk.lower.dtype)
    w = jax.scipy.linalg.solve_triangular(identity - chunk.lower, sides, lower=True, unit_diagonal=True)
    memory = (pair[0] * chunk.kept + pair[1] * chunk.entering_momentum
              + chunk.keys.T @ (w * chunk.memory_sums[:, None]))
    momentum = pair[1] * chunk.momentum_kept + chunk.keys.T @ (w * chunk.momentum_sums[:, None])
    return jnp.stack([memory, momentum]), w


def _mapped(chunk: Prepared, pair, w):
    """A chunk's outputs from the pair entering it and the inputs its step solved (`forms`' `mapped`): each
    token's query's reads of the entering memory and momentum weighed by their factors, its dots with the
    chunk's keys weighed by their sums against the chunk's inputs (`_summed`) and its free readout, the float
    computation's where it is its own, else its scaled twin's (`_landed`); in floats where the chunk's values
    are."""
    if _in_floats(chunk):
        return ((chunk.queries @ pair[0]) * chunk.kept_to[:, None]
                + (chunk.queries @ pair[1]) * chunk.momentum[:, None] + (chunk.dots * chunk.sums) @ w
                + chunk.free)
    weights = scaled.Scaled(chunk.sums.significand.T[..., None], chunk.sums.exponent.T[..., None],
                            chunk.sums.reach)
    memory = scaled.mul(_read(chunk.queries, pair[0]), _column(chunk.kept_to))
    momentum = scaled.mul(_read(chunk.queries, pair[1]), _column(chunk.momentum))
    local = chunk.dots
    scored = _scored(chunk.queries, chunk.keys, local, w, weights)
    scores, flushed = _weighed(local, chunk.sums)
    running = (scaled.applied(chunk.queries @ pair[0], _column(chunk.kept_to))
               + scaled.applied(chunk.queries @ pair[1], _column(chunk.momentum)) + scores @ w + chunk.free)
    reached = _reached(flushed @ (w != 0).astype(w.dtype))
    return _landed(running, _sum(memory, momentum, scored, chunk.free), reached)


def _replayed(form: Transition, chunk: Mapping, pair, magnified, reader_scale) -> tuple:
    """`chunk` walked token by token from the pair entering it (`_chunk_parts`' parts, each decay applied
    unlanded, `_decayed`): `(outputs, pair)`, each token's output and the pair leaving the chunk, a reset
    token's entering pair selected to zero."""
    def token(carried, step):
        first_exponent, second_exponent, lam, b, u, c, q, r, cut = _chunk_parts(form, step, magnified)
        first, second = carried
        if form.reset:
            first, second = (jnp.where(step[RESET], 0.0, x) for x in (first, second))
        w = u + jnp.sum(c[:, None] * first, axis=0)
        mu, faint_second = _decayed(second, second_exponent, cut)
        alpha, faint_first = _decayed(first, first_exponent, cut)
        second = mu * second + b[:, None] * w[None, :] + faint_second
        first = alpha * first + lam * second + faint_first
        read = scaled_read(first, q, values_read=False, scale=reader_scale, row_sum=True)
        return (first, second), read + r

    # The pair carried in the type its update's parts widen it to (`recurrence_forms.carry_type`, the single
    # state's walk's): a float32 pair over float64 tokens (x64's) widens once.
    def carry_typed(step):
        # The update's parts (its readout's none): its decays as floats, weight, input and correction.
        first, second, lam, b, u, c, *_, cut = _chunk_parts(form, step, magnified)
        alpha, mu = (jnp.where(cut, 0.0, exp(x)) for x in (first, second))
        return jnp.zeros((), carry_type(pair, alpha, mu, lam, b, u, c))

    pair = pair.astype(jax.eval_shape(carry_typed, one_token(chunk)).dtype)
    (first, second), outputs = lax.scan(token, (pair[0], pair[1]), chunk)
    return outputs, jnp.stack([first, second])
