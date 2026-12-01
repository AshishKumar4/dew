"""Memories learned at test time a mini-batch at a time (docs/design/kernel-templates.md, Table 3's C class):
their chunked forms (`chunk`, a form and its operands `MiniBatch`), on the portable math, each mini-batch's
inner gradients taken at the memory entering it and its steps composed apart from that memory, as the
in-context memory's general path composes a chunk's (`dew.nn.memory`'s chunk, one associative scan), each
step taken as the token recurrence takes it so no query meets a key.

TTT-Linear (`TTT`, row 1448), as Dew's in-context memory computes it (`dew.nn.memory.InContextMemory`, a
`ResidualMemory` whose norm is slow, on the l2 objective): a memory `W` `[D, D]` and its bias `b` `[1, D]`
learned a mini-batch of `TTT.mini_batch` tokens at a time, each token stepping them by its own gradient at
its own learning rate `eta` and reading what its step leaves through the residual (`read_out`),

    W_t = W_0 - sum_{s <= t} eta_s k_s^T u_s,    b_t = b_0 - sum_{s <= t} eta_s u_s,
    o_t = q_t + (LN(q_t W_t + b_t) w + c),

`u_s` half the gradient of the LayerNorm reconstruction loss `|k + (LN(k W + b) w + c) - v|^2` at the memory
entering the mini-batch (`inner_gradient`). fla's reference (`chunk_ttt_linear_ref`, fla/ops/ttt/naive.py)
rates a token's whole prefix by the reading token's rate and reads `Z + LN(Z)` around its readout: the TTT
paper's residual is the query's (Sec 2.7), as Dew's memory's.

Titans' linear memory (`Titans`, rows 1449 and 14199; fla's `chunk_titans_linear_ref`, fla/ops/titans/
naive.py, which has no kernel): a memory `M` `[D, D]` learned by gradient descent with momentum `S`,

    S_t = mu_t S_{t-1} - c theta_t k_t^T u_t,    M_t = a_t M_{t-1} + S_t,
    o_t = q_t + (LN(q_t M_t) w + b),

its rate `theta`, momentum `mu` and kept share `a` (`1 - alpha`, Titans' forgetting) a token's, `c` the
write's coefficient (`Titans.coefficient`: 2 the squared loss's, 1 the in-context memory's half of it).
fla's reference reads `q M + LN(q M)` and writes the LayerNorm's backward `D g - sum g / (D sigma) - x sum(g
x) / (D sigma)`, its first term undivided, which no loss's gradient is; this form takes TTT's, autodiff's.

A mini-batch's gradients at once, then its steps: each rated step one exact product rounded once
(`aligned_sum`), the rate meeting its key and update before they multiply (keys of 2^70 and updates of 2^69
under a rate of 2^-20 write 2^119: train 1470's review), their composition apart from the entering state
(TTT's a prefix sum, Titans' the affine maps of `(S, M)` the general path composes, `momentum_walk`), each
carried in scaled double-float coordinates (`_Triple`) through its application to the entering state so
neither pairwise grouping nor large offsets overflow where the token recurrence stays finite (row 14200)
and steps below the entering state's last place survive (79g's review: four steps of 0.98 into a memory of
2^25 left it as it was). The inner LayerNorm's scaled quotient (`_scaled_ratio`) stays in range at every
derivative order, including cotangent products whose unscaled intermediate would overflow (row 14200).
Documents are not packed: a mini-batch is the sequence's `mini_batch` tokens, which a document starting
within one would split (fla's references take none either). A partial last mini-batch's absent tokens write
nothing and leave the state its last real token does, as the token recurrence (fla's Titans reference pads it
with the last real token's gates, decaying the state again: fla/ops/titans/naive.py:332-342 at 413ad2c)."""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn import sharding
from dew.nn.aligned import aligned_sum
from dew.nn.derivatives import Protected, contracted, declared_tangent
from dew.nn.float_bits import exact_power2, float_bits
from dew.nn.inputs import sequence_blocks
from dew.nn.kernels import generation
from dew.nn.norms import row_shift
from dew.nn.precision import at_least_fp32, compensated_add, two_product, two_sum
from dew.nn.residuals import memory_chunks


@dataclasses.dataclass(frozen=True)
class TTT:
    """TTT-Linear's form (the module docstring): `mini_batch` the tokens whose gradients are taken at one
    state, `epsilon` its LayerNorm's, taken as given as the memory's general path takes it (an epsilon of
    zero or below a layer's own). Its state the memory `[B, H, D, D]` and its bias `[B, H, 1, D]`; its
    operands no momentum or kept share."""
    mini_batch: int = 16
    epsilon: float = 1e-6

    def __post_init__(self):
        if self.mini_batch < 1:
            raise ValueError(f"a mini-batch is a token or more, not {self.mini_batch}")

    def shapes(self, width: int) -> tuple[tuple[int, int], ...]:
        """Its states' shapes past their rows and heads at the width `D`: the memory's and its bias's."""
        return (width, width), (1, width)


@dataclasses.dataclass(frozen=True)
class Titans:
    """Titans' linear memory's form (the module docstring): `mini_batch` and `epsilon` as `TTT`'s, and
    `coefficient` the write's factor before its rate, `coefficient theta k u`, one factor of the exact
    product, so no rate is halved or doubled first. Its state the memory and its momentum `[B, H, D, D]`
    each."""
    mini_batch: int = 16
    epsilon: float = 1e-6
    coefficient: float = 2.0

    def __post_init__(self):
        if self.mini_batch < 1:
            raise ValueError(f"a mini-batch is a token or more, not {self.mini_batch}")

    def shapes(self, width: int) -> tuple[tuple[int, int], ...]:
        """Its states' shapes past their rows and heads at the width `D`: the memory's and its momentum's."""
        return (width, width), (width, width)


class MiniBatch(NamedTuple):
    """A mini-batched memory's operands (`chunk`): its queries, keys and values `[B, T, H, D]`, each head's
    own and of one width (the inner loss and the output each a residual around a key or a query), the
    inner loss's LayerNorm affine `weight` and `bias` `[H, D]`, each token's learning `rate` `[B, T, H]`
    (TTT's `eta`, Titans' `theta`), Titans' `momentum` `mu` and `kept` share `a` `[B, T, H]` (none and all
    where None; TTT takes neither), the entering `state` (the form's two leaves, zeros where None), a token
    mask `valid` `[B, T]` (every token where None) and the queries' `scale` (a traced value or not, a
    differentiable operand the form reads once, as a product; none where None)."""
    query: jax.Array
    key: jax.Array
    value: jax.Array
    weight: jax.Array
    bias: jax.Array
    rate: jax.Array
    momentum: jax.Array | None = None
    kept: jax.Array | None = None
    state: tuple[jax.Array, jax.Array] | None = None
    valid: jax.Array | None = None
    scale: jax.Array | float | None = None


def checked(form: TTT | Titans, operands: MiniBatch) -> None:
    """`operands` as `form` reads them, each of its own shape (`MiniBatch`), else a ValueError: no momentum
    or kept share TTT's, the states its own (`TTT.shapes`, `Titans.shapes`)."""
    value = operands.value
    if value.ndim != 4:
        raise ValueError(f"a memory learned a mini-batch at a time reads values [B, T, H, D], not "
                         f"{value.shape}")
    if isinstance(form, TTT) and (operands.momentum is not None or operands.kept is not None):
        raise ValueError("TTT-Linear's memory takes no momentum or kept share: Titans' does (`Titans`)")
    rows, tokens, heads, width = value.shape
    gate = (rows, tokens, heads)
    wanted = {'query': value.shape, 'key': value.shape, 'weight': (heads, width), 'bias': (heads, width),
              'rate': gate, 'momentum': gate, 'kept': gate, 'valid': (rows, tokens)}
    shapes = {name: jnp.shape(x) for name, x in operands._asdict().items()
              if name in wanted and x is not None}
    if operands.state is not None:
        wanted |= {f'state {index}': (rows, heads, *shape) for index, shape in enumerate(form.shapes(width))}
        shapes |= {f'state {index}': jnp.shape(x) for index, x in enumerate(operands.state)}
    wrong = {name: shape for name, shape in shapes.items() if shape != wanted[name]}
    if wrong:
        raise ValueError(f"a memory learned a mini-batch at a time reads {wanted}: not {wrong}")


def chunk(form: TTT | Titans, operands: MiniBatch, *, dtype=None):
    """A memory learned at test time a mini-batch at a time (`form`, the module docstring) over its operands
    (`MiniBatch`, `checked`): `(output [B, T, H, D] in dtype, the operands' where None, final state)`, the
    state's two leaves in `at_least_fp32` of the operands' dtype, which every step computes in. A token
    `operands.valid` marks absent is none: its operands zero before any product, its readout and output zero,
    the state as it was (`prepared_operands`, `read_out`)."""
    checked(form, operands)
    query, key, value = operands.query, operands.key, operands.value
    dtype = jnp.result_type(query, key, value) if dtype is None else dtype
    step = _ttt if isinstance(form, TTT) else _titans

    def laid(given: MiniBatch):
        # The operands' layout into mini-batches, inside the driver's recompute region (`memory_chunks`).
        gates = (given.rate,) if isinstance(form, TTT) else tuple(
            jnp.full_like(given.rate, fill) if gate is None else gate
            for gate, fill in ((given.rate, 0), (given.momentum, 0), (given.kept, 1)))
        q, k, v, affine, gates, states = prepared_operands(
            given.query, given.key, given.value, given.weight, given.bias, gates, given.state,
            form.shapes(given.key.shape[-1]), given.scale, valid=given.valid)
        keys, *rest = mini_batches(form.mini_batch, k, q, v, *gates, valid=given.valid)
        return functools.partial(step, form, affine), states, (rest[0], keys, *rest[1:])

    final, out = memory_chunks(laid, operands)
    return assembled(out, query.shape[1], dtype), final


def _ttt(form: TTT, affine, entering, at):
    """TTT-Linear's mini-batch (`chunk`'s step): its tokens' gradients at the `entering` memory and bias, its
    steps' prefix sums apart from them, each token's output; `(the states it leaves, its outputs)`."""
    weight, bias = affine
    q, k, v, eta, real = at
    # Each real token's gradient at the memory entering the mini-batch.
    update = real_gradients(k, v, k @ entering[0] + entering[1], real, weight, bias, form.epsilon)
    # Each real token's step one exact product of its rate, key and update rounded once, the bias's its
    # rate's; an absent token steps nothing.
    live = real[..., None, None]
    rated = aligned_sum([[eta[..., None, None], k[..., :, None], update[..., None, :]]])
    steps = (jnp.where(live, -rated, 0), jnp.where(live, -(eta[..., None] * update)[..., None, :], 0))
    # Each mini-batch's steps and entering state summed in scaled double-float coordinates (`_prefix_added`):
    # keeps both cancelling steps `(2^24, 0, 1, -2^24)` and adjacent `2^127` steps finite (row 14200).
    states = tuple(_prefix_added(2, held, summed) for held, summed in zip(entering, steps, strict=True))
    readout = jnp.einsum('bhck,bhckv->bhcv', q, states[0]) + states[1][:, :, :, 0]
    return tuple(state[:, :, -1] for state in states), read_out(readout, q, weight, bias, form.epsilon, real)


def _titans(form: Titans, affine, entering, at):
    """Titans' mini-batch (`chunk`'s step): its tokens' gradients at the `entering` memory, its steps walked
    from the entering pair as the general path walks a chunk's (`momentum_walk`), each token's output; `((M,
    S) it leaves, its outputs)`."""
    weight, bias = affine
    q, k, v, theta, mu, a, real = at
    memory, momentum = entering
    gradient = real_gradients(k, v, k @ memory, real, weight, bias, form.epsilon)
    # The write `c theta k u` one exact product of the coefficient, the rate, the key and the gradient,
    # rounded once (`aligned_sum`), its transpose's alike: no partial product leaves the range its value does
    # not, in either direction (weighed onto the gradient first, one of `3 2^126` overflowed, train 1430's
    # review; doubled onto a key of 2^127 first, a zero gradient wrote NaN, train 1455's; doubled onto a
    # cotangent of 2^127 first, the transpose overflowed, a head review; the rate of 2^127 doubled first
    # overflowed, train 1461's). An absent token writes nothing.
    live = real[..., None, None]
    write = aligned_sum([[jnp.asarray(form.coefficient, theta.dtype), theta[..., None, None], k[..., :, None],
                          gradient[..., None, :]]])
    moments, memories = momentum_walk(mu, a, real, jnp.where(live, -write, 0), momentum, memory)
    reads = jnp.einsum('bhck,bhckv->bhcv', q, memories)
    return (memories[:, :, -1], moments[:, :, -1]), read_out(reads, q, weight, bias, form.epsilon, real)


class _Triple(NamedTuple):
    """A float value `(hi + lo) * 2^exp` normalized so `|hi| in [1, 2)` or zero (`hi == 0, exp == 0`), with
    non-finite values (`inf`, `NaN`) carried in `special` (zero where finite)."""

    hi: jax.Array
    lo: jax.Array
    exp: jax.Array
    special: jax.Array


def _to_triple(x: jax.Array) -> _Triple:
    """Decompose `x` into a normalized `_Triple` directly from its bits (`float_bits`)."""
    limits = jnp.finfo(x.dtype)
    signed = jnp.dtype(f"int{limits.bits}")
    sign, biased, fraction, normalized, exponent = float_bits(x)
    finite = biased != (2 * limits.maxexp - 1)
    nonzero = finite & ((biased != 0) | (fraction != 0))
    one_exp = signed.type((limits.maxexp - 1) << limits.nmant)
    unit = jax.lax.bitcast_convert_type(sign | one_exp | normalized, x.dtype)
    zeros = jnp.zeros_like(x)
    return _Triple(jnp.where(nonzero, unit, zeros), zeros,
                   jnp.where(nonzero, exponent.astype(jnp.int32), jnp.int32(0)),
                   jnp.where(finite, zeros, x))


def _renormalize(hi: jax.Array, lo: jax.Array, exp: jax.Array, special: jax.Array) -> _Triple:
    """Renormalize `(hi, lo)` so `|hi| in [1, 2)` (or zero), folding its binade shift into `exp`."""
    limits = jnp.finfo(hi.dtype)
    signed = jnp.dtype(f"int{limits.bits}")
    sign, biased, fraction, normalized, delta = float_bits(hi)
    nonzero = (biased != 0) | (fraction != 0)
    one_exp = signed.type((limits.maxexp - 1) << limits.nmant)
    unit = jax.lax.bitcast_convert_type(sign | one_exp | normalized, hi.dtype)
    shift = jnp.where(nonzero, -delta.astype(jnp.int32), jnp.int32(0))
    half = shift // 2
    scaled_lo = (lo * exact_power2(half, hi.dtype)) * exact_power2(shift - half, hi.dtype)
    zeros = jnp.zeros_like(hi)
    return _Triple(jnp.where(nonzero, unit, zeros), jnp.where(nonzero, scaled_lo, zeros),
                   jnp.where(nonzero, exp + delta.astype(jnp.int32), jnp.int32(0)), special)


def _pow2_down(shift: jax.Array, dtype) -> jax.Array:
    """Exact `2^shift` for `shift <= 0`, zero past double-float precision so no scale becomes subnormal."""
    floor = -96 if jnp.finfo(dtype).nmant < 30 else -160
    keep = shift >= floor
    return jnp.where(keep, exact_power2(jnp.where(keep, shift, jnp.int32(0)), dtype), jnp.zeros((), dtype))


def _triple_add(a: _Triple, b: _Triple) -> _Triple:
    """Sum of two `_Triple` values in scaled double-float arithmetic."""
    a_nz, b_nz = a.hi != 0, b.hi != 0
    top = jnp.where(a_nz & b_nz, jnp.maximum(a.exp, b.exp), jnp.where(a_nz, a.exp, b.exp))
    da = jnp.where(a_nz, a.exp - top, jnp.int32(0))
    db = jnp.where(b_nz, b.exp - top, jnp.int32(0))
    zero = jnp.zeros((), a.hi.dtype)
    sa = jnp.where(a_nz, _pow2_down(da, a.hi.dtype), zero)
    sb = jnp.where(b_nz, _pow2_down(db, b.hi.dtype), zero)
    hi, lo = compensated_add((a.hi * sa, a.lo * sa), (b.hi * sb, b.lo * sb))
    return _renormalize(hi, lo, top, a.special + b.special)


def _triple_add3(a: _Triple, b: _Triple, c: _Triple) -> _Triple:
    """Sum of three `_Triple` values, cancelling the two largest-exponent terms before adding the third."""
    low = jnp.iinfo(jnp.int32).min
    ea, eb, ec = (jnp.where(t.hi != 0, t.exp, low) for t in (a, b, c))
    a_small = (ea <= eb) & (ea <= ec)
    b_small = ~a_small & (eb <= ec)
    first = _Triple(*(jnp.where(a_small, lb, la) for la, lb in zip(a, b, strict=True)))
    second = _Triple(*(jnp.where(a_small | b_small, lc, lb) for lb, lc in zip(b, c, strict=True)))
    third = _Triple(*(jnp.where(a_small, la, jnp.where(b_small, lb, lc))
                      for la, lb, lc in zip(a, b, c, strict=True)))
    return _triple_add(_triple_add(first, second), third)


def _triple_mul(a: _Triple, b: _Triple) -> _Triple:
    """Product of two `_Triple` values in scaled double-float arithmetic with IEEE special handling."""
    nonzero = (a.hi != 0) & (b.hi != 0)
    p_hi, p_err = two_product(a.hi, b.hi, bit_split=True)
    p_lo = p_err + a.hi * b.lo + a.lo * b.hi
    hi, lo = two_sum(p_hi, p_lo)
    zeros = jnp.zeros_like(hi)
    exp = jnp.where(nonzero, a.exp + b.exp, jnp.int32(0))
    both_finite = jnp.isfinite(a.special) & jnp.isfinite(b.special)
    signed_a = jnp.where(jnp.isfinite(a.special), jnp.sign(a.hi), a.special)
    signed_b = jnp.where(jnp.isfinite(b.special), jnp.sign(b.hi), b.special)
    special = jnp.where(both_finite, zeros, signed_a * signed_b)
    return _renormalize(jnp.where(nonzero, hi, zeros), jnp.where(nonzero, lo, zeros), exp, special)


def _from_triple(t: _Triple) -> jax.Array:
    """Round a normalized `_Triple` once back to `t.hi.dtype`, preserving subnormals and specials."""
    limits = jnp.finfo(t.hi.dtype)
    clamped = jnp.clip(jnp.where(t.hi != 0, t.exp, jnp.int32(0)),
                       limits.minexp - limits.nmant - 2, limits.maxexp + 1)
    val = aligned_sum([[t.hi], [t.lo]], powers=[clamped, clamped], compensated=True)
    return jnp.where(jnp.isfinite(t.special), val, t.special)


def _expand_triple(t: _Triple, extra: int) -> _Triple:
    """Append `extra` trailing singleton axes to every leaf of `_Triple` `t`."""
    if extra == 0:
        return t
    suffix = (1,) * extra
    return _Triple(*(leaf.reshape(*leaf.shape, *suffix) for leaf in t))


def _zeros_as(aval, *anchors) -> jax.Array:
    """Zeros typed, placed and varying as `aval` (`sharding.placed_zeros`), holding no tracer closure."""
    zero = sharding.placed_zeros(aval.shape, aval.dtype, sharding.explicit_placement(aval), *anchors)
    varies = tuple(sorted(aval.mat.varying - sharding.varying(zero)))
    return jax.lax.pcast(zero, varies, to="varying") if varies else zero


def _matched_sum(terms, target_aval, axis=None, *, powers=None) -> jax.Array:
    """Compensated aligned sum of `terms` matched to `target_aval`'s shape, dtype, VMA and placement."""
    held = sharding.varying(terms, powers)
    wanted = target_aval.mat.varying
    pooled = tuple(sorted(held - wanted))
    varies = tuple(sorted(wanted - held))
    if len(terms) == 1 and len(terms[0]) == 1 and axis is None and not pooled and powers is None:
        summed = terms[0][0]
    else:
        summed = aligned_sum(terms, axis=axis, pooled=pooled, powers=powers, compensated=True)
    if varies:
        summed = jax.lax.pcast(summed, varies, to="varying")
    return sharding.placed_like(summed.reshape(target_aval.shape).astype(target_aval.dtype), target_aval)


def _prefix_added_value(axis: int, entering: jax.Array, steps: jax.Array) -> jax.Array:
    """`entering + cumsum(steps, axis)` in scaled double-float coordinates (`_Triple`, row 14200)."""
    e_in, s_in = sharding.varied_alike([jnp.expand_dims(entering, axis), steps])
    items = sharding.concatenated([e_in, s_in], axis=axis)
    scanned = jax.lax.associative_scan(_triple_add, _to_triple(items), axis=axis)
    sliced = _Triple(*(jax.lax.slice_in_dim(leaf, 1, leaf.shape[axis], axis=axis) for leaf in scanned))
    return _from_triple(sliced)


def _prefix_added_tangent(axis: int, primals: tuple[jax.Array, jax.Array],
                          tangents: tuple) -> tuple[jax.Array, jax.Array]:
    """Exact linear tangent and range-safe reverse-prefix transpose of `_prefix_added`."""
    from jax.custom_derivatives import SymbolicZero

    entering, steps = primals
    value = _prefix_added(axis, entering, steps)
    live = tuple(i for i, t in enumerate(tangents) if not isinstance(t, SymbolicZero))
    if not live:
        return value, jnp.zeros_like(value)
    primal_avals = (jax.typeof(entering), jax.typeof(steps))
    val_aval = jax.typeof(value)

    def applied(_, dirs):
        dm = dict(zip(live, dirs, strict=True))
        de = dm.get(0, _zeros_as(primal_avals[0], *dirs))
        ds = dm.get(1, _zeros_as(primal_avals[1], *dirs))
        return sharding.placed_like(_prefix_added(axis, de, ds), val_aval)

    def pulled(_, cotangent):
        zero_e = _zeros_as(primal_avals[0], cotangent)
        rev = jnp.flip(_prefix_added(axis, zero_e, jnp.flip(cotangent, axis)), axis)
        found = []
        for idx in live:
            part = jnp.take(rev, 0, axis=axis) if idx == 0 else rev
            found.append(_matched_sum([[part]], primal_avals[idx]))
        return found

    tangent = generation.linear_map(applied, pulled, (), [tangents[i] for i in live],
                                    out_aval=val_aval.to_tangent_aval(), traced_tangent=True)
    return value, tangent


_prefix_added = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _prefix_added_value, _prefix_added_tangent, nondiff_argnums=(0,),
                     symbolic_zeros=True))


def _compose_lower_tri(extra: int, first: tuple, second: tuple) -> tuple:
    """Compose two lower-triangular 2x2 affine steps `(m00, m10, m11, s, w)` in `_Triple` arithmetic."""
    m1_00, m1_10, m1_11, s1, w1 = first
    m2_00, m2_10, m2_11, s2, w2 = second
    m00 = _triple_mul(m2_00, m1_00)
    m10 = _triple_add(_triple_mul(m2_10, m1_00), _triple_mul(m2_11, m1_10))
    m11 = _triple_mul(m2_11, m1_11)
    s = _triple_add(_triple_mul(_expand_triple(m2_00, extra), s1), s2)
    w = _triple_add3(_triple_mul(_expand_triple(m2_10, extra), s1),
                     _triple_mul(_expand_triple(m2_11, extra), w1), w2)
    return m00, m10, m11, s, w


def _lower_tri_walk_value(m00, m10, m11, u0, u1, init0, init1) -> tuple[jax.Array, jax.Array]:
    """Lower-triangular 2-state affine walk `X_t = m00_t X_{t-1} + u0_t`,
    `Y_t = m11_t Y_{t-1} + m10_t X_{t-1} + u1_t` carried in `_Triple` through the entering pair."""
    axis = m00.ndim - 1
    extra = u0.ndim - m00.ndim
    m00, m10, m11 = sharding.placed_alike(sharding.varied_alike([m00, m10, m11]), whole=(axis,))
    u0, u1 = sharding.placed_alike(
        sharding.varied_alike([sharding.varying_like(u0, m00), sharding.varying_like(u1, m00)]),
        whole=(axis,))
    if sharding.explicit_placement(jax.typeof(m00)) is not None:
        lead_zero = jnp.zeros_like(m00).reshape(*m00.shape, *(1,) * extra)
        u0, u1 = u0 + lead_zero, u1 + lead_zero
    seed = (_to_triple(m00), _to_triple(m10), _to_triple(m11), _to_triple(u0), _to_triple(u1))
    p00, p10, p11, moved, offset = jax.lax.associative_scan(
        functools.partial(_compose_lower_tri, extra), seed, axis=axis)
    i0 = _Triple(*(jnp.expand_dims(leaf, axis) for leaf in _to_triple(init0)))
    i1 = _Triple(*(jnp.expand_dims(leaf, axis) for leaf in _to_triple(init1)))
    x_t = _triple_add(_triple_mul(_expand_triple(p00, extra), i0), moved)
    y_t = _triple_add3(_triple_mul(_expand_triple(p10, extra), i0),
                       _triple_mul(_expand_triple(p11, extra), i1), offset)
    return _from_triple(x_t), _from_triple(y_t)


def _lower_tri_walk_tangent(primals: tuple, tangents: tuple) -> tuple:
    """Exact tangent and self-dual reverse lower-triangular adjoint transpose of `_lower_tri_walk`."""
    from jax.custom_derivatives import SymbolicZero

    m00, m10, m11, u0, u1, init0, init1 = primals
    axis = m00.ndim - 1
    extra = u0.ndim - m00.ndim
    out_x, out_y = _lower_tri_walk(*primals)
    live = tuple(i for i, t in enumerate(tangents) if not isinstance(t, SymbolicZero))
    if not live:
        return (out_x, out_y), (jnp.zeros_like(out_x), jnp.zeros_like(out_y))
    length = m00.shape[axis]
    primal_avals = tuple(jax.typeof(p) for p in primals)
    out_avals = (jax.typeof(out_x), jax.typeof(out_y))
    x_prev = sharding.concatenated(
        sharding.varied_alike([jnp.expand_dims(init0, axis),
                               jax.lax.slice_in_dim(out_x, 0, length - 1, axis=axis)]), axis=axis)
    y_prev = sharding.concatenated(
        sharding.varied_alike([jnp.expand_dims(init1, axis),
                               jax.lax.slice_in_dim(out_y, 0, length - 1, axis=axis)]), axis=axis)
    residuals = (m00, m10, m11, x_prev, y_prev)

    def expand(arr):
        return arr.reshape(*arr.shape, *(1,) * extra)

    def applied(res, dirs):
        r00, r10, r11, xp, yp = res
        dm = dict(zip(live, dirs, strict=True))
        u0_terms = [*([[expand(dm[0]), xp]] if 0 in dm else []), *([[dm[3]]] if 3 in dm else [])]
        u1_terms = [*([[expand(dm[2]), yp]] if 2 in dm else []),
                    *([[expand(dm[1]), xp]] if 1 in dm else []), *([[dm[4]]] if 4 in dm else [])]
        du0 = aligned_sum(u0_terms, compensated=True) if u0_terms else _zeros_as(primal_avals[3], *res, *dirs)
        du1 = aligned_sum(u1_terms, compensated=True) if u1_terms else _zeros_as(primal_avals[4], *res, *dirs)
        di0 = dm.get(5, _zeros_as(primal_avals[5], *res, *dirs))
        di1 = dm.get(6, _zeros_as(primal_avals[6], *res, *dirs))
        dx, dy = _lower_tri_walk(r00, r10, r11, du0, du1, di0, di1)
        return sharding.placed_like(dx, out_avals[0]), sharding.placed_like(dy, out_avals[1])

    def pulled(res, cotangents):
        r00, r10, r11, xp, yp = res
        gx, gy = cotangents

        def shifted_rev(gate):
            zero = jnp.zeros_like(jax.lax.slice_in_dim(gate, 0, 1, axis=axis))
            tail = jnp.flip(jax.lax.slice_in_dim(gate, 1, length, axis=axis), axis)
            return sharding.concatenated([zero, tail], axis=axis)

        z1 = _zeros_as(primal_avals[6], *res, gy)
        z0 = _zeros_as(primal_avals[5], *res, gx)
        lam_y_rev, lam_x_rev = _lower_tri_walk(
            shifted_rev(r11), shifted_rev(r10), shifted_rev(r00),
            jnp.flip(gy, axis), jnp.flip(gx, axis), z1, z0)
        lam_x, lam_y = jnp.flip(lam_x_rev, axis), jnp.flip(lam_y_rev, axis)
        shape_axes = tuple(range(primal_avals[0].ndim, primal_avals[3].ndim)) or None
        r00_0, r10_0, r11_0 = (expand(jnp.take(g, 0, axis=axis)) for g in (r00, r10, r11))
        lx_0, ly_0 = jnp.take(lam_x, 0, axis=axis), jnp.take(lam_y, 0, axis=axis)
        terms_for = {
            0: ([[xp, lam_x]], shape_axes), 1: ([[xp, lam_y]], shape_axes), 2: ([[yp, lam_y]], shape_axes),
            3: ([[lam_x]], None), 4: ([[lam_y]], None),
            5: ([[r00_0, lx_0], [r10_0, ly_0]], None), 6: ([[r11_0, ly_0]], None),
        }
        return [_matched_sum(terms_for[idx][0], primal_avals[idx], axis=terms_for[idx][1]) for idx in live]

    out_aval = (out_avals[0].to_tangent_aval(), out_avals[1].to_tangent_aval())
    tangent = generation.linear_map(applied, pulled, residuals, [tangents[i] for i in live],
                                    out_aval=out_aval, traced_tangent=True)
    return (out_x, out_y), tangent


_lower_tri_walk = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _lower_tri_walk_value, _lower_tri_walk_tangent, symbolic_zeros=True))


def momentum_walk(mu, a, real, update, momentum, weights):
    """Each token's momentum and weights `(S, W)` of a memory stepped with momentum `mu` and kept share `a`
    a token (`[..., C]`, the tokens last), a token's affine step `S' = mu S + u`, `W' = a W + mu S + u` by its
    `update` `u` (`[..., C, *shape]`), from the entering `momentum` and `weights` (`[..., *shape]`): carried
    in scaled double-float coordinates (`_lower_tri_walk`) through its application to the entering pair so
    cancelling entering pairs stay finite (row 14200) and sub-ULP updates survive (row 14199), an absent
    token's (`real` False) step the identity. The in-context memory's general path walks a chunk by it
    (`dew.nn.memory`), as Titans' form walks a mini-batch (`_titans`): one walk, one order of arithmetic."""
    mu_eff = jnp.where(real, mu, jnp.ones((), mu.dtype))
    a_eff = jnp.where(real, a, jnp.ones((), a.dtype))
    c_eff = jnp.where(real, mu, jnp.zeros((), mu.dtype))
    real_bc = real.reshape(*real.shape, *(1,) * (update.ndim - real.ndim))
    u_eff = jnp.where(real_bc, update, jnp.zeros((), update.dtype))
    return _lower_tri_walk(mu_eff, c_eff, a_eff, u_eff, u_eff, momentum, weights)


def _scaled_ratio_value(terms: tuple[tuple[int, tuple[int, ...]], ...], axis: tuple[int, ...] | None,
                        pooled: tuple[str, ...], varies: tuple[str, ...],
                        root: jax.Array, *factors: jax.Array) -> jax.Array:
    """Sum over `terms` of `(prod factors[i]) / root^power` reduced over `axis` and `pooled`, keeping `root`'s
    exponent out of intermediate products (`aligned_sum` with `powers`, row 14200)."""
    dtype = jnp.result_type(jnp.float32, root, *factors)
    root = jnp.asarray(root, dtype)
    finite_nz = jnp.isfinite(root) & (root != 0)
    safe_root = jnp.where(finite_nz, root, jnp.ones_like(root))
    limits = jnp.finfo(dtype)
    signed = jnp.dtype(f"int{limits.bits}")
    sign, _, _, normalized, exp_r = float_bits(safe_root)
    one_exp = signed.type((limits.maxexp - 1) << limits.nmant)
    root_m = jax.lax.bitcast_convert_type(sign | one_exp | normalized, dtype)
    one = jnp.ones((), dtype)
    inv_m = jnp.where(finite_nz, one / root_m, one / root)
    exp = jnp.where(finite_nz, exp_r.astype(jnp.int32), jnp.int32(0))
    aligned_terms = [[*(factors[i] for i in idxs), *(inv_m,) * power] for power, idxs in terms]
    powers = [-power * exp for power, _ in terms]
    summed = aligned_sum(aligned_terms, axis=axis, pooled=pooled, powers=powers, compensated=True)
    return jax.lax.pcast(summed, varies, to="varying") if varies else summed


def _scaled_ratio_tangent(terms: tuple[tuple[int, tuple[int, ...]], ...], axis: tuple[int, ...] | None,
                          pooled: tuple[str, ...], varies: tuple[str, ...],
                          primals: tuple, tangents: tuple) -> tuple:
    """Exact tangent and range-safe transpose of `_scaled_ratio` at every derivative order."""
    from jax.custom_derivatives import SymbolicZero

    value = _scaled_ratio(terms, axis, pooled, varies, *primals)
    live = tuple(i for i, t in enumerate(tangents) if not isinstance(t, SymbolicZero))
    if not live:
        return value, jnp.zeros_like(value)
    val_aval = jax.typeof(value)

    def applied(res, dirs):
        r, *fs = res
        dm = dict(zip(live, dirs, strict=True))
        new_fs = list(fs)
        dir_at: dict[int, int] = {}
        for idx, direction in dm.items():
            dir_at[idx] = len(new_fs)
            new_fs.append(direction)
        neg_at: dict[int, int] = {}
        new_terms: list[tuple[int, tuple[int, ...]]] = []
        for power, idxs in terms:
            if 0 in dm:
                if power not in neg_at:
                    neg_at[power] = len(new_fs)
                    new_fs.append(jnp.asarray(-power, r.dtype))
                new_terms.append((power + 1, (neg_at[power], *idxs, dir_at[0])))
            for pos, fi in enumerate(idxs):
                if fi + 1 in dm:
                    new_terms.append((power, (*idxs[:pos], dir_at[fi + 1], *idxs[pos + 1:])))
        if not new_terms:
            return _zeros_as(val_aval, r, *dirs)
        out = _scaled_ratio(tuple(new_terms), axis, pooled, varies, r, *new_fs)
        return sharding.placed_like(out, val_aval)

    def pulled(res, cotangent):
        r, *fs = res
        work_shape = jnp.broadcast_shapes(cotangent.shape, r.shape, *(f.shape for f in fs))
        found = []
        for idx in live:
            p = res[idx]
            target = jax.typeof(p)
            p_fs = [cotangent]
            mapped: dict[int, int] = {}
            neg_at: dict[int, int] = {}
            p_terms: list[tuple[int, tuple[int, ...]]] = []

            def add_factor(fi: int) -> int:
                if fi not in mapped:
                    mapped[fi] = len(p_fs)
                    p_fs.append(fs[fi])
                return mapped[fi]

            for power, idxs in terms:
                if idx == 0:
                    if power not in neg_at:
                        neg_at[power] = len(p_fs)
                        p_fs.append(jnp.asarray(-power, r.dtype))
                    p_terms.append((power + 1, (neg_at[power], 0, *(add_factor(fi) for fi in idxs))))
                else:
                    slot = idx - 1
                    for pos, fi in enumerate(idxs):
                        if fi == slot:
                            others = (*(add_factor(j) for j in idxs[:pos]),
                                      *(add_factor(j) for j in idxs[pos + 1:]))
                            p_terms.append((power, (0, *others)))
            if not p_terms:
                found.append(_zeros_as(target, r, cotangent))
                continue
            held = sharding.varying(r, *p_fs)
            pool = tuple(sorted(held - target.mat.varying))
            vary = tuple(sorted(target.mat.varying - held))
            along = sharding.broadcast_axes(p.shape, work_shape) or None
            g = _scaled_ratio(tuple(p_terms), along, pool, vary, r, *p_fs)
            p_aligned = (1,) * (len(work_shape) - p.ndim) + p.shape
            g = jnp.broadcast_to(g, p_aligned).reshape(p.shape).astype(p.dtype)
            found.append(sharding.placed_like(g, target))
        return found

    tangent = generation.linear_map(applied, pulled, primals, [tangents[i] for i in live],
                                    out_aval=val_aval.to_tangent_aval(), traced_tangent=True)
    return value, tangent


_scaled_ratio = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _scaled_ratio_value, _scaled_ratio_tangent,
                     nondiff_argnums=(0, 1, 2, 3), symbolic_zeros=True))


def layer_normed(x, weight, bias, eps: float, live=None):
    """`x`'s LayerNorm over its last axis under the affine `weight` and `bias`, `(x - mean x) / sqrt(var +
    eps) w + b`: its rows less their shift first (`norms.row_shift`, Dew's layer norm's own, which the
    memory's general path reads: train 1484's review, `[2^24, 2^24 + 2]` normalized unshifted to `[0, 1.15]`
    where it is `[-1, 1] / 1.41` at an epsilon of one), then the scaled quotient `_scaled_ratio` over the
    centered rows, weight and root so neither the forward nor any derivative order overflows or underflows an
    intermediate product where the value stays in range (79g's review, row 14200: `g = 2^110` over centered
    `2^32` and root `2^50` reads `2^92`, `w = 2^-101` over root `2^50` reads `2^-119`, centered `2^-100`
    under `w = 2^100` reads `2^-50`). A row `live` (`[..., 1]`, where given) marks absent takes a root of
    one: its zero row's root, `sqrt(eps)`, is zero or NaN at an epsilon of zero or below (the layer's own,
    `ResidualMemory(epsilon=...)`), which its caller's masked result's zero cotangent met as NaN."""
    shifted = x - row_shift(x, -1)
    centered = shifted - jnp.mean(shifted, axis=-1, keepdims=True)
    variance = jnp.mean(centered * centered, axis=-1, keepdims=True) + eps
    root = jnp.sqrt(variance if live is None else jnp.where(live, variance, jnp.ones((), variance.dtype)))
    return _scaled_ratio(((1, (0, 1)),), None, (), (), root, centered, jnp.asarray(weight, root.dtype)) + bias


def inner_gradient(k, v, km, weight, bias, eps: float, live=None):
    """Half the inner loss's gradient at the memory's readout `km` (`k M`), `[..., D]`: the memory's output
    `k + (LN(km) w + b)` (the residual around its key, as `dew.nn.memory`'s `ResidualMemory`) against the
    value `v`, through the affine LayerNorm's pullback (autodiff's, `layer_normed`). The residual first, as
    the memory computes its output: against `v - k`, a key of 2^100 beside a value of 1 rounded the target and
    erased the error (a head review). `live` is `layer_normed`'s."""
    normed, pullback = jax.vjp(functools.partial(layer_normed, weight=weight, bias=bias, eps=eps, live=live),
                               km)
    (gradient,) = pullback((k + normed) - v)
    return gradient


def mini_batches(chunk: int, keys, *operands, valid=None):
    """`keys` and each of `operands` `[B, H, T, ...]` as `[N, B, H, chunk, ...]`, their tokens past the last
    whole chunk zero (`inputs.sequence_blocks`), and which tokens are real, `[N, B, H, chunk]`, placed and
    varying as the keys, which write the states (an Explicit mesh's rows; a checked `shard_map`'s axes: a
    mask of the queries' varied the states where only the queries did, train 1455's review), a token
    `valid` (`[B, T]`) marks absent none."""
    def batched(x):
        return jnp.moveaxis(sequence_blocks(jnp.moveaxis(x, 2, 1), chunk, leading=True), 3, 2)

    real = jnp.ones_like(keys[..., 0], dtype=bool)
    if valid is not None:
        real = real & jnp.asarray(valid, bool)[:, None]
    return (*map(batched, (keys, *operands)), batched(real))


def real_gradients(k, v, readout, real, weight, bias, eps: float):
    """Each real token's inner gradient at its `readout` (`inner_gradient`), an absent one's zero, its
    readout zero before the LayerNorm sees it (an entering bias of 2^127 overflowed its variance, NaN)."""
    live, zeros = real[..., None], jnp.zeros_like(readout)
    gradient = inner_gradient(k, v, jnp.where(live, readout, zeros), weight, bias, eps, live)
    return jnp.where(live, gradient, zeros)


def read_out(reads, queries, weight, bias, eps: float, real):
    """A mini-batch's outputs `[B, H, C, D]`: each query (as the walk read it) plus its readout's (`reads`,
    `[B, H, C, D]`) LayerNorm under the inner loss's affine, the memory's residual around its input (Dew's
    `ResidualMemory`, the TTT paper's Sec 2.7), formed in the mini-batch's own step (`memory_chunks`), so a
    run that recomputes its chunks (`CHUNK`) recomputes the norm's intermediates with them and none lives
    across the sequence (train 1495's review). The affine whole before the residual, as the memory's norm
    applies it: `q + (LN w + c)`, where `(q + LN w) + c` lost the query to an affine its bias cancels. A token
    `real` (`[B, H, C]`) marks absent outputs zero, its cotangent reaching no operand: its readout zero before
    the LayerNorm reads it (TTT's kept bias of 2^127 overflowed its variance, NaN through the absent output's
    zero cotangent), whose LayerNorm is the affine's bias, which it output and pulled its cotangent back to
    (the 2026-11-28 audit's C5)."""
    live = real[..., None]
    out = queries + layer_normed(jnp.where(live, reads, jnp.zeros((), reads.dtype)), weight, bias, eps, live)
    return jnp.where(live, out, jnp.zeros((), out.dtype))


def assembled(outputs, length: int, dtype):
    """The mini-batches' outputs `[N, B, H, C, D]` (`read_out`'s, as the walk stacks them) as the call's
    output `[B, T, H, D]` in `dtype`, the padding past its `length` tokens dropped."""
    out = jnp.moveaxis(outputs, 0, 2)
    out = out.reshape(*out.shape[:2], -1, out.shape[-1])[:, :, :length]
    return jnp.moveaxis(out, 1, 2).astype(dtype)


def placed_alike(affine, *operands):
    """`operands` `[B, H, ...]` and the inner loss's `affine` `[H, 1, D]` each placed alike where an Explicit
    axis splits one: the operands with the rows and heads of the first operand split there
    (`sharding.explicit_spec`), or the heads of the affine where it alone is split, and the affine with
    those heads, the rest whole, so the walk's products and selects meet one placement and its scans' seeds
    are placed as its steps leave them: a replicated query, or a zero seed, beside batch-split keys, values
    and rates was refused (train 1409's review and a head review), as were replicated states beside writes
    a head-split affine placed (train 1430's)."""
    placed = next(filter(None, map(sharding.explicit_spec, operands)), None)
    if placed is not None:
        mesh, rows, heads = placed.mesh, *placed.spec[:2]
    else:
        split = next(filter(None, map(sharding.explicit_spec, affine)), None)
        if split is None:
            return affine, operands
        mesh, rows, heads = split.mesh, None, split.spec[0]

    def placed_as(x, *axes):
        spec = jax.sharding.PartitionSpec(*axes, *(None,) * (x.ndim - len(axes)))
        return jax.sharding.reshard(x, jax.sharding.NamedSharding(mesh, spec))
    return tuple(placed_as(x, heads) for x in affine), tuple(placed_as(x, rows, heads) for x in operands)


def prepared_operands(query, key, value, weight, bias, gates, state, shapes, scale=None, valid=None):
    """A mini-batched memory's operands (`chunk`'s) in `at_least_fp32` of their
    dtype, heads before tokens (`[B, H, T, D]`; `gates` each `[B, H, T]`), the inner loss's affine `[H, 1, D]`
    and the entering states (zeros `[B, H, *shape]` of each of `shapes` where `state` is None), placed alike,
    the state-writing keys' rows and heads first (an Explicit mesh's; `placed_alike`), and the states typed as
    every operand writing them varies (a checked `shard_map`'s manual axes), as every step's states are, the
    queries, which read them alone, apart (a state left as it entered, replicated beside queries split, was
    typed split: train 1455's review); `(q, k, v, affine, gates, states)`, the queries times `scale` where
    given. A token `valid` (`[B, T]`) marks absent zero in every operand before any product (its scale's among
    them: an absent query of inf times its zero cotangent was NaN in the scale's gradient), and the states
    typed as the mask varies too (one device's tokens absent, the other's live). One preparation for both
    memories (train 1439's review)."""
    work = at_least_fp32(jnp.result_type(query, key, value))
    present = None if valid is None else jnp.asarray(valid, bool)

    def heads(x):
        x = jnp.asarray(x, work)
        if present is not None:
            x = jnp.where(present.reshape(*present.shape, *(1,) * (x.ndim - 2)), x, jnp.zeros((), work))
        return jnp.moveaxis(x, 2, 1)

    q, k, v = heads(query), heads(key), heads(value)
    q = q if scale is None else q * scale
    affine = tuple(jnp.asarray(x, work)[:, None] for x in (weight, bias))
    gates = tuple(heads(x) for x in gates)
    states = (tuple(jnp.zeros((*k.shape[:2], *shape), work) for shape in shapes) if state is None
              else tuple(jnp.asarray(x, work) for x in state))
    affine, (k, q, v, *rest) = placed_alike(affine, k, q, v, *gates, *states)
    gates, states = tuple(rest[:len(gates)]), tuple(rest[len(gates):])
    masks = () if present is None else (present,)
    states = tuple(sharding.varying_like(x, k, v, *gates, *affine, *states, *masks) for x in states)
    return q, k, v, affine, gates, states
