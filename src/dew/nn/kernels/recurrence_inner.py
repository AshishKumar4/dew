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
carried in common-scaled double-float coordinates through its application to the entering state so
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
from dew.nn.float_bits import float_bits, narrowed_float32, two_factor_reach, widened_exactly
from dew.nn.inputs import sequence_blocks
from dew.nn.kernels import generation
from dew.nn.norms import row_shift
from dew.nn.precision import at_least_fp32, power2, renormalized_sum, rounding_alone, uncontracted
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


def _split_scale(operand: jax.Array, dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decompose `operand` in `dtype` into `(unit_mantissa, exp, is_finite_nonzero)` from its integer bits
    (`float_bits.float_bits`), preserving stored subnormals even on flushing backends."""
    operand = jnp.asarray(operand, dtype)
    limits = jnp.finfo(dtype)
    signed = jnp.dtype(f"int{limits.bits}")
    exp_mask = (1 << limits.nexp) - 1
    bias = limits.maxexp - 1
    sign, biased, fraction, normalized, exponent = float_bits(operand)
    finite = biased != signed.type(exp_mask)
    nonzero = finite & ((biased != 0) | (fraction != 0))
    one_exp = signed.type(bias << limits.nmant)
    unit = jax.lax.bitcast_convert_type(sign | one_exp | normalized, dtype)
    return (jnp.where(nonzero, unit, operand),
            jnp.where(nonzero, exponent.astype(jnp.int32), jnp.int32(0)), nonzero)


def _band_constants(dtype) -> tuple:
    """Magnitude split, safe-recombine and power-of-two shift constants for two-band double-floats."""
    dt = jnp.dtype(dtype)
    limits = jnp.finfo(dt)
    return (dt.type(2.0 ** (limits.maxexp - 24)), dt.type(2.0 ** (limits.maxexp - 26)),
            dt.type(2.0 ** -24), dt.type(2.0 ** 24))


def _match_anchor(leaf: jax.Array, anchor: jax.Array) -> jax.Array:
    """Broadcast `leaf` to `anchor`'s shape, Explicit placement and manual VMA without arithmetic."""
    return sharding.varying_like(sharding.placed_like(jnp.broadcast_to(leaf, anchor.shape), anchor), anchor)


def _safe_renorm(left: tuple[jax.Array, jax.Array],
                 right: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Overflow-safe renormalized addition via `precision.renormalized_sum` over uncontracted `hi` words."""
    (lh, ll), (rh, rl) = left, right
    total = lh + rh
    finite = jnp.isfinite(total)
    zeros = jnp.zeros_like(total)
    lh_a, ll_a, rh_a, rl_a = (_match_anchor(leaf, zeros) for leaf in (lh, ll, rh, rl))
    with rounding_alone():
        hi, lo = renormalized_sum((jnp.where(finite, lh_a, zeros), jnp.where(finite, ll_a, zeros)),
                                  (jnp.where(finite, rh_a, zeros), jnp.where(finite, rl_a, zeros)))
    return jnp.where(finite, hi, total), jnp.where(finite & jnp.isfinite(hi), lo, zeros)


def _split_bands(x: jax.Array) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Split `x` into `(small, big * 2^-24)` double-float pairs with uncontracted high words so large terms
    neither overflow nor erase small normal values (row 14200)."""
    split_t, _, down, _ = _band_constants(x.dtype)
    zeros = jnp.zeros_like(x)
    is_big = jnp.abs(x) > split_t
    with rounding_alone():
        s_hi, b_hi = uncontracted(jnp.where(is_big, zeros, x), jnp.where(is_big, x * down, zeros))
    return (s_hi, zeros), (b_hi, zeros)


def _add_bands(first: tuple, second: tuple) -> tuple:
    """Sum two two-band double-float values component-wise."""
    return _safe_renorm(first[0], second[0]), _safe_renorm(first[1], second[1])


def _scale_bands(gate: jax.Array, bands: tuple) -> tuple:
    """Multiply two-band double-float `bands` by `gate`, choosing each term's band from the product
    exponent, uncontracting products once, and evaluating non-finite operands once on the represented
    scalar."""
    (s_hi, s_lo), (b_hi, b_lo) = bands
    split_t, recombine_t, down, up = _band_constants(s_hi.dtype)
    factor = gate.astype(s_hi.dtype)
    zeros = jnp.zeros_like(factor) + jnp.zeros_like(s_hi)
    factor = _match_anchor(factor, zeros)
    s_hi, s_lo, b_hi, b_lo = (_match_anchor(leaf, zeros) for leaf in (s_hi, s_lo, b_hi, b_lo))
    all_finite = (jnp.isfinite(factor) & jnp.isfinite(s_hi) & jnp.isfinite(s_lo)
                  & jnp.isfinite(b_hi) & jnp.isfinite(b_lo))
    g = jnp.where(all_finite, factor, zeros)
    sh, sl = jnp.where(all_finite, s_hi, zeros), jnp.where(all_finite, s_lo, zeros)
    bh, bl = jnp.where(all_finite, b_hi, zeros), jnp.where(all_finite, b_lo, zeros)
    # Route small-band product by product magnitude: normal products stay unscaled (no FTZ flush).
    prod_s = g * sh
    to_big = jnp.abs(prod_s) > split_t
    scale_g = jnp.abs(g) >= jnp.abs(sh)
    s_out_hi = jnp.where(to_big, zeros, prod_s)
    s_out_lo = jnp.where(to_big, zeros, g * sl)
    big_from_s_hi = jnp.where(to_big, jnp.where(scale_g, (g * down) * sh, g * (sh * down)), zeros)
    big_from_s_lo = jnp.where(to_big & jnp.isfinite(big_from_s_hi),
                              jnp.where(scale_g, (g * down) * sl, g * (sl * down)), zeros)
    # Drop high-band terms back to small band whenever lifting by 2^24 stays finite and product fits.
    can_lift = jnp.abs(bh) <= recombine_t
    bh_up = jnp.where(can_lift, bh, zeros) * up
    bl_up = jnp.where(can_lift, bl, zeros) * up
    prod_b_up = g * bh_up
    to_small = can_lift & (jnp.abs(prod_b_up) <= split_t)
    small_from_b_hi = jnp.where(to_small, prod_b_up, zeros)
    small_from_b_lo = jnp.where(to_small, g * bl_up, zeros)
    big_from_b_hi = jnp.where(to_small, zeros, g * bh)
    big_from_b_lo = jnp.where((~to_small) & jnp.isfinite(big_from_b_hi), g * bl, zeros)
    with rounding_alone():
        s_out_hi, small_from_b_hi, big_from_b_hi, big_from_s_hi = uncontracted(
            s_out_hi, small_from_b_hi, big_from_b_hi, big_from_s_hi)
    # At most one band receives two nonzero terms (`both_small` and `both_big` are mutually exclusive).
    both_small = (~to_big) & to_small
    both_big = to_big & (~to_small)
    merged_hi, merged_lo = _safe_renorm(
        (jnp.where(both_big, big_from_b_hi, s_out_hi), jnp.where(both_big, big_from_b_lo, s_out_lo)),
        (jnp.where(both_big, big_from_s_hi, small_from_b_hi),
         jnp.where(both_big, big_from_s_lo, small_from_b_lo)))
    small_hi = jnp.where(both_small, merged_hi, jnp.where(to_small, small_from_b_hi, s_out_hi))
    small_lo = jnp.where(both_small, merged_lo, jnp.where(to_small, small_from_b_lo, s_out_lo))
    big_hi = jnp.where(both_big, merged_hi, jnp.where(to_big, big_from_s_hi, big_from_b_hi))
    big_lo = jnp.where(both_big, merged_lo, jnp.where(to_big, big_from_s_lo, big_from_b_lo))
    represented = jnp.where(jnp.abs(b_hi) > recombine_t, (b_hi + s_hi * down) * up,
                            (s_hi + b_hi * up) + (s_lo + b_lo * up))
    special = factor * represented
    return ((jnp.where(all_finite, small_hi, special), jnp.where(all_finite, small_lo, zeros)),
            (jnp.where(all_finite, big_hi, zeros), jnp.where(all_finite, big_lo, zeros)))


def _reduce_bands(bands: tuple, axes: tuple[int, ...]) -> tuple:
    """Sum two-band double-float `bands` over trailing `axes` without premature recombination."""
    if not axes:
        return bands
    (s_hi, s_lo), (b_hi, b_lo) = bands
    return ((jnp.sum(s_hi, axis=axes), jnp.sum(s_lo, axis=axes)),
            (jnp.sum(b_hi, axis=axes), jnp.sum(b_lo, axis=axes)))


def _recombine_bands(bands: tuple) -> jax.Array:
    """Combine `(small, big * 2^-24)` double-float pairs into one float without overflow or subnormal loss."""
    (s_hi, s_lo), (b_hi, b_lo) = bands
    _, recombine_t, down, up = _band_constants(s_hi.dtype)
    use_high = jnp.abs(b_hi) > recombine_t
    with rounding_alone():
        (other_hi,) = uncontracted(jnp.where(use_high, s_hi * down, b_hi * up))
        other_lo = jnp.where(use_high, s_lo * down, b_lo * up)
        summed = _safe_renorm((jnp.where(use_high, b_hi, s_hi), jnp.where(use_high, b_lo, s_lo)),
                              (other_hi, other_lo))[0]
    return jnp.where(use_high, summed * up, summed)


def _zeros_as(aval, *anchors) -> jax.Array:
    """Zeros typed, placed and varying as `aval` (`sharding.placed_zeros`), holding no tracer closure."""
    zero = sharding.placed_zeros(aval.shape, aval.dtype, sharding.explicit_placement(aval), *anchors)
    varies = tuple(sorted(aval.mat.varying - sharding.varying(zero)))
    return jax.lax.pcast(zero, varies, to="varying") if varies else zero


def _match_like(value: jax.Array, target_aval) -> jax.Array:
    """Match `value` to `target_aval`'s shape, dtype, missing manual VMA and Explicit placement, leaving
    excess manual-axis reductions to `generation.linear_map`'s transpose and `lanes.batched_pullback`."""
    summing = jnp.promote_types(jnp.promote_types(value.dtype, target_aval.dtype), jnp.float32)
    unbroad = sharding.unbroadcast(value.astype(summing), target_aval.shape).astype(target_aval.dtype)
    missing = tuple(sorted(target_aval.mat.varying - sharding.varying(unbroad)))
    if missing:
        unbroad = jax.lax.pcast(unbroad, missing, to="varying")
    return sharding.placed_like(unbroad, target_aval)


def _prefix_added_value(axis: int, entering: jax.Array, steps: jax.Array) -> jax.Array:
    """`entering + cumsum(steps, axis)` in two-band double-float coordinates (row 14200)."""
    e_in, s_in = sharding.varied_alike([jnp.expand_dims(entering, axis), steps])
    joined = sharding.concatenated([e_in, s_in], axis=axis)
    finite = jnp.isfinite(joined)
    zeros = jnp.zeros_like(joined)
    bands = _split_bands(jnp.where(finite, joined, zeros))
    scanned = jax.lax.associative_scan(_add_bands, bands, axis=axis)
    special = jax.lax.associative_scan(jnp.add, jnp.where(finite, zeros, joined), axis=axis)
    sliced = jax.tree.map(lambda leaf: jax.lax.slice_in_dim(leaf, 1, leaf.shape[axis], axis=axis), scanned)
    sliced_sp = jax.lax.slice_in_dim(special, 1, special.shape[axis], axis=axis)
    return jnp.where(jnp.isfinite(sliced_sp), _recombine_bands(sliced), sliced_sp)


def _prefix_added_rev(axis: int, zero_aval, cotangent: jax.Array) -> jax.Array:
    """Reverse prefix sum of `cotangent` as a linear map whose lowering strips `custom_jvp`."""
    def applied(_, ct):
        zero_e = _zeros_as(zero_aval, ct)
        return jnp.flip(_prefix_added(axis, zero_e, jnp.flip(ct, axis)), axis)

    def pulled(_, direction):
        zero_e = _zeros_as(zero_aval, direction)
        return _prefix_added(axis, zero_e, direction)
    return generation.linear_map(applied, pulled, (), cotangent, traced_tangent=True)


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
        rev = _prefix_added_rev(axis, primal_avals[0], cotangent)
        return [_match_like(jnp.take(rev, 0, axis=axis) if slot == 0 else rev, primal_avals[slot])
                for slot in live]

    tangent = generation.linear_map(applied, pulled, (), [tangents[i] for i in live],
                                    out_aval=val_aval.to_tangent_aval(), traced_tangent=True)
    return value, tangent


_prefix_added = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _prefix_added_value, _prefix_added_tangent, nondiff_argnums=(0,),
                     symbolic_zeros=True))


def _compose_lower_tri(extra: int, first: tuple, second: tuple) -> tuple:
    """Compose two lower-triangular 2x2 affine steps `(m00, m10, m11, s_bands, w_bands)`."""
    m1_00, m1_10, m1_11, s1, w1 = first
    m2_00, m2_10, m2_11, s2, w2 = second
    m00 = m2_00 * m1_00
    m10 = m2_10 * m1_00 + m2_11 * m1_10
    m11 = m2_11 * m1_11
    suffix = (1,) * extra
    e00 = m2_00.reshape(*m2_00.shape, *suffix)
    e10 = m2_10.reshape(*m2_10.shape, *suffix)
    e11 = m2_11.reshape(*m2_11.shape, *suffix)
    s_out = _add_bands(_scale_bands(e00, s1), s2)
    w_out = _add_bands(_add_bands(_scale_bands(e10, s1), _scale_bands(e11, w1)), w2)
    return m00, m10, m11, s_out, w_out


def _align_bands(bands: tuple, anchor: jax.Array, axis: int, extra: int) -> tuple:
    """Place and vary every leaf of two-band double-float `bands` like `anchor` (whole along `axis`)."""
    leaves, tree = jax.tree.flatten(bands)
    aligned = sharding.placed_alike(
        sharding.varied_alike([sharding.varying_like(leaf, anchor) for leaf in leaves]), whole=(axis,))
    if sharding.explicit_placement(jax.typeof(anchor)) is not None:
        lead_zero = jnp.zeros_like(anchor).reshape(*anchor.shape, *(1,) * extra)
        aligned = [leaf + lead_zero for leaf in aligned]
    return jax.tree.unflatten(tree, aligned)


def _lower_tri_walk_bands(spec: tuple[tuple[int, bool], ...], m00, m10, m11, init0, init1,
                          *terms) -> tuple[tuple, tuple]:
    """Lower-triangular 2-state affine walk returning unrecombined two-band double-float states."""
    axis = m00.ndim - 1
    extra = init0.ndim - axis
    suffix = (1,) * extra
    m00, m10, m11 = sharding.placed_alike(sharding.varied_alike([m00, m10, m11]), whole=(axis,))
    full_shape = (*m00.shape, *init0.shape[axis:])
    zero_full = sharding.varying_like(jnp.zeros(full_shape, init0.dtype), m00, init0, init1, *terms)
    zero_bands = ((zero_full, zero_full), (zero_full, zero_full))
    drives = [zero_bands, zero_bands]
    cursor = 0
    for target, paired in spec:
        if paired:
            gate, vec = terms[cursor], terms[cursor + 1]
            cursor += 2
            part = _scale_bands(gate.reshape(*gate.shape, *suffix), _split_bands(vec))
        else:
            part = _split_bands(terms[cursor])
            cursor += 1
        drives[target] = _add_bands(drives[target], part)
    u0_b = _align_bands(drives[0], m00, axis, extra)
    u1_b = _align_bands(drives[1], m00, axis, extra)
    if generation.backend() == 'cpu':
        # A CPU walks the token axis in one compiled loop. Unrolling a tree of compensated
        # affine compositions duplicates the scale/renormalization graphs at each height.
        gates = (m00, m10, m11)
        leaves, drives_tree = jax.tree.flatten((u0_b, u1_b))
        full = sharding.placed_alike(sharding.varied_alike([*leaves, jnp.expand_dims(init0, axis),
                                                         jnp.expand_dims(init1, axis)]), whole=(axis,))
        drives = jax.tree.unflatten(drives_tree, full[:-2])
        inputs = jax.tree.map(lambda x: jnp.moveaxis(x, axis, 0), (gates, *drives))
        initial = tuple(_split_bands(jnp.squeeze(seed, axis=axis)) for seed in full[-2:])

        def step(carried, token):
            x, y = carried
            (a, b, c), dx, dy = token
            a, b, c = (gate.reshape(*gate.shape, *suffix) for gate in (a, b, c))
            next_x = _add_bands(_scale_bands(a, x), dx)
            next_y = _add_bands(_add_bands(_scale_bands(b, x), _scale_bands(c, y)), dy)
            return (next_x, next_y), (next_x, next_y)

        _, states = jax.lax.scan(step, initial, inputs)
        return jax.tree.map(lambda x: jnp.moveaxis(x, 0, axis), states)
    p00, p10, p11, moved, offset = jax.lax.associative_scan(
        functools.partial(_compose_lower_tri, extra), (m00, m10, m11, u0_b, u1_b), axis=axis)
    i0_b = _split_bands(jnp.expand_dims(init0, axis))
    i1_b = _split_bands(jnp.expand_dims(init1, axis))
    x_b = _add_bands(_scale_bands(p00.reshape(*p00.shape, *suffix), i0_b), moved)
    y_b = _add_bands(_add_bands(_scale_bands(p10.reshape(*p10.shape, *suffix), i0_b),
                                _scale_bands(p11.reshape(*p11.shape, *suffix), i1_b)), offset)
    return x_b, y_b


def _wide_walk(spec, m00, m10, m11, init0, init1, terms):
    """CPU fp32 triangular walk in the native FP64 exponent range. Keep independent high/low
    words: a tiny drive cannot disappear while waiting for a large entering memory to cancel.
    Inputs are lifted exactly, including subnormals on flushing CPUs; the caller narrows only
    after the walk (and, in reverse mode, its contractions).
    """
    axis = m00.ndim - 1
    extra = init0.ndim - axis

    def lift(x):
        return widened_exactly(x, jnp.float64)

    def add(left, right):
        total = left[0] + right[0]
        hi, lo = renormalized_sum(left, right)
        return jnp.where(jnp.isfinite(total), hi, total), jnp.where(jnp.isfinite(hi), lo, 0.)

    def times(g, term):
        hi, lo = term
        hi = g * hi
        return hi, jnp.where(jnp.isfinite(hi), g * lo, 0.)

    def expand(g):
        return g.reshape(*g.shape, *(1,) * extra)

    wide_gates = tuple(map(lift, (m00, m10, m11)))
    built = [None, None]
    cursor = iter(terms)
    for target, paired in spec:
        x = lift(next(cursor))
        drive = expand(x) * lift(next(cursor)) if paired else x
        pair = (drive, jnp.zeros_like(drive))
        built[target] = pair if built[target] is None else add(built[target], pair)
    empty = jnp.zeros((*m00.shape, *init0.shape[axis:]), jnp.float64)
    packed = tuple((empty, empty) if item is None else item for item in built)
    leaves, tree = jax.tree.flatten(packed)
    placed = sharding.placed_alike(sharding.varied_alike([*leaves, jnp.expand_dims(lift(init0), axis),
                                                        jnp.expand_dims(lift(init1), axis)]), whole=(axis,))
    operands = (wide_gates, *jax.tree.unflatten(tree, placed[:-2]))
    steps = jax.tree.map(lambda x: jnp.moveaxis(x, axis, 0), operands)

    def initial(x):
        hi = sharding.varying_like(jnp.squeeze(x, axis=axis), *jax.tree.leaves(steps))
        return hi, jnp.zeros_like(hi)

    def step(carried, token):
        x, y = carried
        (a, b, c), dx, dy = token
        next_x = add(times(expand(a), x), dx)
        next_y = add(add(times(expand(b), x), times(expand(c), y)), dy)
        return (next_x, next_y), (next_x, next_y)

    _, states = jax.lax.scan(step, tuple(map(initial, placed[-2:])), steps)
    return jax.tree.map(lambda x: jnp.moveaxis(x, 0, axis), states)


def _lower_tri_walk_value(spec: tuple[tuple[int, bool], ...], m00, m10, m11, init0, init1,
                          *terms) -> tuple[jax.Array, jax.Array]:
    """Lower-triangular 2-state affine walk `X_t = m00_t X_{t-1} + sum u0_t`,
    `Y_t = m11_t Y_{t-1} + m10_t X_{t-1} + sum u1_t` in two-band double-float coordinates (rows 14199,
    14200): `spec` pairs `(target, paired)` for each drive term in `terms` (`vec` or `(gate, vec)`)."""
    if init0.dtype == jnp.float32 and generation.backend() == 'cpu':
        with jax.enable_x64():
            x, y = _wide_walk(spec, m00, m10, m11, init0, init1, terms)
            return narrowed_float32(x[0] + x[1]), narrowed_float32(y[0] + y[1])
    x_b, y_b = _lower_tri_walk_bands(spec, m00, m10, m11, init0, init1, *terms)
    return _recombine_bands(x_b), _recombine_bands(y_b)


def _tangent_drives(spec: tuple[tuple[int, bool], ...], xp, yp, r_terms: tuple, dm: dict) -> tuple:
    """Build `(new_spec, new_terms)` for `_lower_tri_walk_tangent`'s JVP walk without premature narrowing."""
    new_spec, new_terms = [], []
    for slot, target, state_prev in ((0, 0, xp), (1, 1, xp), (2, 1, yp)):
        if slot in dm:
            new_spec.append((target, True))
            new_terms.extend((dm[slot], state_prev))
    cursor = 0
    for target, paired in spec:
        base = 5 + cursor
        if paired:
            g_val, v_val = r_terms[cursor], r_terms[cursor + 1]
            if base in dm:
                new_spec.append((target, True))
                new_terms.extend((dm[base], v_val))
            if base + 1 in dm:
                new_spec.append((target, True))
                new_terms.extend((g_val, dm[base + 1]))
            cursor += 2
        else:
            if base in dm:
                new_spec.append((target, False))
                new_terms.append(dm[base])
            cursor += 1
    return tuple(new_spec), new_terms


def _shifted_rev(gate: jax.Array, axis: int, length: int) -> jax.Array:
    """Reverse `gate[1:]` along `axis` with a leading zero for the reverse adjoint walk."""
    zero = jnp.zeros_like(jax.lax.slice_in_dim(gate, 0, 1, axis=axis))
    tail = jnp.flip(jax.lax.slice_in_dim(gate, 1, length, axis=axis), axis)
    return sharding.concatenated([zero, tail], axis=axis)


def _slot_table(spec: tuple[tuple[int, bool], ...], r_terms: tuple) -> dict[int, tuple]:
    """Map each drive slot index (>= 5) to `(kind, target, mate)` for `_lower_tri_adjoint`."""
    slot_info: dict[int, tuple] = {}
    cursor = 0
    for target, paired in spec:
        base = 5 + cursor
        if paired:
            slot_info[base] = ("gate", target, r_terms[cursor + 1])
            slot_info[base + 1] = ("vec_scaled", target, r_terms[cursor])
            cursor += 2
        else:
            slot_info[base] = ("vec", target, None)
            cursor += 1
    return slot_info


def _pullback_slots(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], r00, r10, r11, xp, yp,
                    lam_x, lam_y, r_terms: tuple, *, axis: int, extra: int, shape_axes: tuple[int, ...],
                    banded: bool) -> tuple[jax.Array, ...]:
    """Compute each live primal's per-device cotangent partial, in banded double-floats or plain floats."""
    def expand(gate):
        return gate.reshape(*gate.shape, *(1,) * extra)

    def scale(factor, target):
        return _scale_bands(factor, target) if banded else factor * target

    def finish(value):
        return _recombine_bands(value) if banded else value

    def reduce_tail(value):
        if not shape_axes:
            return finish(value)
        if banded:
            return _recombine_bands(_reduce_bands(value, shape_axes))
        return jnp.sum(value, axis=shape_axes)

    r00_0, r10_0, r11_0 = (expand(jnp.take(g, 0, axis=axis)) for g in (r00, r10, r11))
    lx_0 = jax.tree.map(lambda leaf: jnp.take(leaf, 0, axis=axis), lam_x)
    ly_0 = jax.tree.map(lambda leaf: jnp.take(leaf, 0, axis=axis), lam_y)
    slot_info = _slot_table(spec, r_terms)
    found = []
    for slot in live:
        if slot == 0:
            raw = reduce_tail(scale(xp, lam_x))
        elif slot == 1:
            raw = reduce_tail(scale(xp, lam_y))
        elif slot == 2:
            raw = reduce_tail(scale(yp, lam_y))
        elif slot == 3:
            left, right = scale(r00_0, lx_0), scale(r10_0, ly_0)
            raw = finish(_add_bands(left, right) if banded else left + right)
        elif slot == 4:
            raw = finish(scale(r11_0, ly_0))
        else:
            kind, target, mate = slot_info[slot]
            lam = lam_x if target == 0 else lam_y
            if kind == "vec":
                raw = finish(lam)
            elif kind == "gate":
                raw = reduce_tail(scale(mate, lam))
            else:
                raw = finish(scale(expand(mate), lam))
        found.append(raw)
    return tuple(found)


def _reverse_walk_states(r00, r10, r11, gx, gy, axis: int, *, banded: bool):
    """Run the reverse adjoint walk along `axis`, returning banded or recombined `(lam_x, lam_y)`."""
    length = r00.shape[axis]
    z0 = sharding.varying_like(jnp.zeros_like(jnp.take(gx, 0, axis=axis)), r00, r10, r11, gx, gy)
    z1 = sharding.varying_like(jnp.zeros_like(jnp.take(gy, 0, axis=axis)), r00, r10, r11, gx, gy)
    walk = _lower_tri_walk_bands if banded else _lower_tri_walk
    lam_y_rev, lam_x_rev = walk(
        ((0, False), (1, False)), _shifted_rev(r11, axis, length), _shifted_rev(r10, axis, length),
        _shifted_rev(r00, axis, length), z1, z0, jnp.flip(gy, axis), jnp.flip(gx, axis))
    return (jax.tree.map(lambda leaf: jnp.flip(leaf, axis), lam_x_rev),
            jax.tree.map(lambda leaf: jnp.flip(leaf, axis), lam_y_rev))


def _lower_tri_adjoint_value(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], axis: int,
                             extra: int, shape_axes: tuple[int, ...], r00, r10, r11, xp, yp, gx, gy,
                             *r_terms) -> tuple[jax.Array, ...]:
    """Reverse adjoint walk and slot contractions in unrecombined two-band double-floats (row 14200)."""
    if gx.dtype == jnp.float32 and generation.backend() == 'cpu':
        with jax.enable_x64():
            count = r00.shape[axis]
            gates = tuple(_shifted_rev(g, axis, count) for g in (r11, r10, r00))
            zeros = tuple(jnp.zeros_like(jnp.take(d, 0, axis=axis)) for d in (gy, gx))
            ly, lx = _wide_walk(((0, False), (1, False)), *gates, *zeros,
                                (jnp.flip(gy, axis), jnp.flip(gx, axis)))
            args = jax.tree.map(lambda x: widened_exactly(x, jnp.float64), (r00, r10, r11, xp, yp, *r_terms))

            def partials(i):
                return _pullback_slots(spec, live, *args[:5], jnp.flip(lx[i], axis), jnp.flip(ly[i], axis),
                                       args[5:], axis=axis, extra=extra, shape_axes=shape_axes, banded=False)
            return jax.tree.map(lambda hi, lo: narrowed_float32(hi + lo), partials(0), partials(1))
    lam_x_b, lam_y_b = _reverse_walk_states(r00, r10, r11, gx, gy, axis, banded=True)
    return _pullback_slots(spec, live, r00, r10, r11, xp, yp, lam_x_b, lam_y_b, r_terms, axis=axis,
                           extra=extra, shape_axes=shape_axes, banded=True)


def _plain_lower_tri_adjoint(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], axis: int,
                             extra: int, shape_axes: tuple[int, ...], r00, r10, r11, xp, yp, gx, gy,
                             *r_terms) -> tuple[jax.Array, ...]:
    """Differentiable mirror of `_lower_tri_adjoint_value` through `_lower_tri_walk` for higher-order AD."""
    lam_x, lam_y = _reverse_walk_states(r00, r10, r11, gx, gy, axis, banded=False)
    return _pullback_slots(spec, live, r00, r10, r11, xp, yp, lam_x, lam_y, r_terms, axis=axis,
                           extra=extra, shape_axes=shape_axes, banded=False)


def _lower_tri_adjoint_tangent(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], axis: int,
                               extra: int, shape_axes: tuple[int, ...], primals: tuple,
                               tangents: tuple) -> tuple:
    """Exact tangent of `_lower_tri_adjoint` for second-order and higher derivatives."""
    from jax.custom_derivatives import SymbolicZero

    active = tuple(i for i, tangent in enumerate(tangents) if not isinstance(tangent, SymbolicZero))
    if not active:
        out = _lower_tri_adjoint(spec, live, axis, extra, shape_axes, *primals)
        return out, tuple(jnp.zeros_like(part) for part in out)

    def active_plain(*values):
        full = list(primals)
        for index, operand in zip(active, values, strict=True):
            full[index] = operand
        return _plain_lower_tri_adjoint(spec, live, axis, extra, shape_axes, *full)

    return jax.jvp(active_plain, tuple(primals[i] for i in active), tuple(tangents[i] for i in active))


_lower_tri_adjoint = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _lower_tri_adjoint_value, _lower_tri_adjoint_tangent,
                     nondiff_argnums=(0, 1, 2, 3, 4), symbolic_zeros=True))


def _lower_tri_walk_tangent(spec: tuple[tuple[int, bool], ...], primals: tuple, tangents: tuple) -> tuple:
    """Exact tangent and self-dual reverse lower-triangular adjoint transpose of `_lower_tri_walk`."""
    from jax.custom_derivatives import SymbolicZero

    m00, m10, m11, init0, init1, *terms = primals
    axis = m00.ndim - 1
    extra = init0.ndim - axis
    out_x, out_y = _lower_tri_walk(spec, *primals)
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
    residuals = (m00, m10, m11, x_prev, y_prev, *terms)

    def applied(saved, dirs):
        r00, r10, r11, xp, yp, *r_terms = saved
        dm = dict(zip(live, dirs, strict=True))
        new_spec, new_terms = _tangent_drives(spec, xp, yp, tuple(r_terms), dm)
        di0 = dm.get(3, _zeros_as(primal_avals[3], *saved, *dirs))
        di1 = dm.get(4, _zeros_as(primal_avals[4], *saved, *dirs))
        dx, dy = _lower_tri_walk(new_spec, r00, r10, r11, di0, di1, *new_terms)
        return sharding.placed_like(dx, out_avals[0]), sharding.placed_like(dy, out_avals[1])

    def pulled(saved, cotangents):
        gx, gy = cotangents
        ct_avals = (jax.typeof(gx), jax.typeof(gy))
        shape_axes = tuple(range(primal_avals[0].ndim, out_avals[0].ndim))

        def adj_apply(saved_in, adjoint_cotangents):
            s00, s10, s11, sxp, syp, *s_terms = saved_in
            cx, cy = adjoint_cotangents
            raw = _lower_tri_adjoint(spec, live, axis, extra, shape_axes, s00, s10, s11, sxp, syp, cx, cy,
                                     *s_terms)
            return [_match_like(part, primal_avals[slot]) for part, slot in zip(raw, live, strict=True)]

        def adj_pull(saved_in, directions):
            dx, dy = applied(saved_in, directions)
            return _match_like(dx, ct_avals[0]), _match_like(dy, ct_avals[1])

        return generation.linear_map(adj_apply, adj_pull, saved, (gx, gy), traced_tangent=True)

    out_aval = (out_avals[0].to_tangent_aval(), out_avals[1].to_tangent_aval())
    tangent = generation.linear_map(applied, pulled, residuals, [tangents[i] for i in live],
                                    out_aval=out_aval, traced_tangent=True)
    return (out_x, out_y), tangent


_lower_tri_walk = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _lower_tri_walk_value, _lower_tri_walk_tangent,
                     nondiff_argnums=(0,), symbolic_zeros=True))


def momentum_walk(mu, a, real, update, momentum, weights):
    """Each token's momentum and weights `(S, W)` of a memory stepped with momentum `mu` and kept share `a`
    a token (`[..., C]`, the tokens last), a token's affine step `S' = mu S + u`, `W' = a W + mu S + u` by its
    `update` `u` (`[..., C, *shape]`), from the entering `momentum` and `weights` (`[..., *shape]`): carried
    in two-band double-float coordinates (`_lower_tri_walk`) through its application to the entering pair so
    cancelling entering pairs stay finite (row 14200), mixed-binade states stay exact, and sub-ULP updates
    survive (row 14199), an absent token's (`real` False) step the identity. The in-context memory's general
    path walks a chunk by it (`dew.nn.memory`), as Titans' form walks a mini-batch (`_titans`): one walk, one
    order of arithmetic."""
    mu_eff = jnp.where(real, mu, jnp.ones((), mu.dtype))
    a_eff = jnp.where(real, a, jnp.ones((), a.dtype))
    c_eff = jnp.where(real, mu, jnp.zeros((), mu.dtype))
    real_bc = real.reshape(*real.shape, *(1,) * (update.ndim - real.ndim))
    u_eff = jnp.where(real_bc, update, jnp.zeros((), update.dtype))
    return _lower_tri_walk(((0, False), (1, False)), mu_eff, c_eff, a_eff, momentum, weights, u_eff, u_eff)

def _scaled_ratio_value(power: int, root: jax.Array, *factors: jax.Array) -> jax.Array:
    """`(prod factors) / root^power`, keeping every operand's exponent in int32 until one final `power2` so
    no intermediate product or inverse power overflows or underflows where the result fits (row 14200)."""
    dtype = jnp.result_type(jnp.float32, root, *factors)
    denominator = jnp.asarray(root, dtype)
    root_m, root_e, root_nz = _split_scale(denominator, dtype)
    safe_root_m = jnp.where(root_nz, root_m, jnp.ones((), dtype))
    fallback_inv = jnp.ones((), dtype) / denominator
    prod_m, total_exp, _ = _split_scale(factors[0], dtype)
    for factor in factors[1:]:
        fm, fe, _ = _split_scale(factor, dtype)
        prod_m = prod_m * fm
        total_exp = total_exp + fe
    total_exp = total_exp - power * root_e
    for _ in range(power):
        prod_m = jnp.where(root_nz, prod_m / safe_root_m, prod_m * fallback_inv)
    return power2(prod_m, total_exp, reach=two_factor_reach(dtype))


def _scaled_ratio_tangent(power: int, primals: tuple, tangents: tuple) -> tuple:
    """Exact tangent and range-safe transpose of `_scaled_ratio` at every derivative order."""
    from jax.custom_derivatives import SymbolicZero

    value = _scaled_ratio(power, *primals)
    live = tuple(i for i, t in enumerate(tangents) if not isinstance(t, SymbolicZero))
    if not live:
        return value, jnp.zeros_like(value)
    primal_avals = tuple(jax.typeof(p) for p in primals)
    val_aval = jax.typeof(value)

    def applied(saved, dirs):
        r, *fs = saved
        dm = dict(zip(live, dirs, strict=True))
        terms = []
        if 0 in dm:
            terms.append(_scaled_ratio(power + 1, r, jnp.asarray(-power, r.dtype), *fs, dm[0]))
        for slot in live:
            if slot > 0:
                pos = slot - 1
                terms.append(_scaled_ratio(power, r, *fs[:pos], dm[slot], *fs[pos + 1:]))
        out = functools.reduce(jnp.add, terms)
        return sharding.placed_like(out, val_aval)

    def pulled(saved, cotangent):
        r, *fs = saved
        ct_aval = jax.typeof(cotangent)
        found = []
        for slot in live:
            negate = slot == 0
            others = tuple(fs) if negate else (*fs[:slot - 1], *fs[slot:])
            exp = power + (1 if negate else 0)

            def ratio_apply(operands, scale_ct, *, exp=exp, negate=negate):
                root_r, *rest = operands
                args = (jnp.asarray(-power, root_r.dtype), scale_ct, *rest) if negate else (scale_ct, *rest)
                return _scaled_ratio(exp, root_r, *args)

            def ratio_pull(operands, direction, *, exp=exp, negate=negate):
                root_r, *rest = operands
                args = (jnp.asarray(-power, root_r.dtype), direction, *rest) if negate else (direction, *rest)
                return _match_like(_scaled_ratio(exp, root_r, *args), ct_aval)

            raw = generation.linear_map(ratio_apply, ratio_pull, (r, *others), cotangent,
                                        traced_tangent=True)
            found.append(_match_like(raw, primal_avals[slot]))
        return found

    tangent = generation.linear_map(applied, pulled, primals, [tangents[i] for i in live],
                                    out_aval=val_aval.to_tangent_aval(), traced_tangent=True)
    return value, tangent


_scaled_ratio = contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")(
    declared_tangent(Protected(), _scaled_ratio_value, _scaled_ratio_tangent,
                     nondiff_argnums=(0,), symbolic_zeros=True))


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
    return _scaled_ratio(1, root, centered, jnp.asarray(weight, root.dtype)) + bias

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
