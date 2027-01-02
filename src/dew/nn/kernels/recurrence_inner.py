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

A mini-batch's gradients at once, then its steps: each rated step its rate, key and update's product,
their composition apart from the entering state (TTT's a prefix sum, Titans' the affine maps of `(S, M)` the
general path composes, `momentum_walk`), carried in common-scaled double-float coordinates through its
application to the entering state, so neither pairwise grouping nor large offsets overflow where the token
recurrence stays finite (row 14200) and steps below the entering state's last place survive (79g's review:
four steps of 0.98 into a memory of 2^25 left it as it was). Under the fast forms, the default, a rated
step is fp32's own product, TTT's prefix fp32's running sum and Titans' momentum walk fp32's own steps, as
the references' are; under the accurate forms (`Numerics.accurate`) the step is one exact product rounded
once (`aligned_sum`: keys of 2^70 and updates of 2^69 under a rate of 2^-20 write 2^119), the prefix
double-float's and the momentum walk two-band double-floats'. The inner LayerNorm's
scaled quotient (`_scaled_ratio`) keeps its value in range where its unscaled intermediate would overflow
(row 14200); its derivatives are the written quotient's.
Documents are not packed: a mini-batch is the sequence's `mini_batch` tokens, which a document starting
within one would split (fla's references take none either). A partial last mini-batch's absent tokens write
nothing and leave the state its last real token does, as the token recurrence (fla's Titans reference pads it
with the last real token's gates, decaying the state again: fla/ops/titans/naive.py:332-342 at 413ad2c)."""

from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn import sharding
from dew.nn.aligned import aligned_sum
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import Realization, Statement, bind, contracted
from dew.nn.float_bits import float_bits, two_factor_reach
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
    # Each real token's step its rate, key and update's product (under the accurate forms one exact product
    # rounded once, `Numerics.accurate`), the bias's its rate's; an absent token steps nothing.
    live = real[..., None, None]
    rated = _product(eta[..., None, None], k[..., :, None], update[..., None, :])
    steps = (jnp.where(live, -rated, 0), jnp.where(live, -(eta[..., None] * update)[..., None, :], 0))
    # Each mini-batch's steps and entering state summed (`_prefix_added`; under the accurate forms in scaled
    # double-float coordinates, which keep cancelling steps `(2^24, 0, 1, -2^24)` and adjacent `2^127`
    # steps finite, row 14200).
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
    # The write `c theta k u`, the coefficient's, rate's, key's and gradient's product (`_product`): under the
    # accurate forms one exact product rounded once, its transpose's alike, no partial product leaving the
    # range its value does not, in either direction (weighed onto the gradient first, one of `3 2^126`
    # overflowed; doubled onto a key of 2^127 first, a zero gradient wrote NaN; doubled onto a cotangent of
    # 2^127 first, the transpose overflowed). An absent token writes nothing.
    live = real[..., None, None]
    write = _product(jnp.asarray(form.coefficient, theta.dtype), theta[..., None, None], k[..., :, None],
                     gradient[..., None, :])
    moments, memories = momentum_walk(mu, a, real, jnp.where(live, -write, 0), momentum, memory)
    reads = jnp.einsum('bhck,bhckv->bhcv', q, memories)
    return (memories[:, :, -1], moments[:, :, -1]), read_out(reads, q, weight, bias, form.epsilon, real)


def _product(*factors) -> jax.Array:
    """`factors`' product (broadcasting): under the fast forms fp32's own, left to right; under the accurate
    forms (`Numerics.accurate`) one exact product rounded once (`aligned.aligned_sum`), no partial product
    leaving the range its value does not."""
    if generation.numerics().accurate:
        return aligned_sum([list(factors)])
    return functools.reduce(jnp.multiply, factors)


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


def _stack_alike(*values):
    """Stack independent CPU work after giving corresponding operands one placement and VMA."""
    return jnp.stack(sharding.placed_alike(sharding.varied_alike(values)))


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
        hi, lo = renormalized_sum((lh_a, ll_a), (rh_a, rl_a))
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
    # Nonfinite elements are replaced as a complete represented value below; masking their
    # intermediate operands again duplicates selects in every compiled use of the band product.
    g, sh, sl, bh, bl = factor, s_hi, s_lo, b_hi, b_lo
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


@contracted("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order")
def _prefix_added(axis: int, entering: jax.Array, steps: jax.Array) -> jax.Array:
    """`entering + cumsum(steps, axis)`: under the fast forms fp32's running sum; under the accurate forms
    (`Numerics.accurate`) in two-band double-float coordinates (`_prefix_added_value`, row 14200) as a
    linear map of both whose transpose is its adjoint, the reverse prefix in the same coordinates: each
    step's cotangent the cotangents from its own on, the entering value's all of them, so a small cotangent
    between cancelling large ones is kept, where JAX's transpose of the bands' arithmetic, or a reverse
    running sum in fp32, cancels it away. Every order of it is the map's, its transpose's the prefix's
    again."""
    if not generation.numerics().accurate:
        entered, stepped = sharding.varied_alike([jnp.expand_dims(entering, axis), steps])
        return entered + jnp.cumsum(stepped, axis=axis)
    entering_aval, steps_aval = jax.typeof(entering), jax.typeof(steps)

    def apply(_, moving):
        return _prefix_added_value(axis, *moving)

    def adjoint(_, cotangent):
        flipped = jnp.flip(cotangent, axis)
        reverse = jnp.flip(_prefix_added(axis, _zeros_as(entering_aval, flipped), flipped), axis)
        return (_match_like(jnp.take(reverse, 0, axis=axis), entering_aval), _match_like(reverse, steps_aval))

    return generation.linear_map(apply, adjoint, (), (entering, steps))


class _Numbers(NamedTuple):
    """The numbers a lower-triangular walk's states take (`_lower_tri_walk_states`): a value as the walk holds
    it (`split`), a gate's product with it (`scaled`), two of them summed (`added`), and one step's three
    edge products `(a x, b x, c y)` (`products`)."""

    split: Callable
    scaled: Callable
    added: Callable
    products: Callable


def _banded_products(a, b, c, x, y) -> tuple:
    # One compiled product body for the three edges of the lower triangular map.
    scaled = jax.lax.map(lambda operands: _scale_bands(*operands),
                         (_stack_alike(a, b, c), jax.tree.map(_stack_alike, x, x, y)))
    return tuple(jax.tree.map(lambda leaf, index=i: leaf[index], scaled) for i in range(3))


BANDED = _Numbers(_split_bands, _scale_bands, _add_bands, _banded_products)
"""The accurate forms' walk (`Numerics.accurate`): two-band double-floats (rows 14199, 14200), a sum in
range its value though its terms leave fp32's."""

PLAIN = _Numbers(lambda value: value, operator.mul, operator.add, lambda a, b, c, x, y: (a * x, b * x, c * y))
"""The fast forms' walk: fp32's own, as the in-context memories' references step their momentum."""


def _compose_lower_tri(numbers: _Numbers, extra: int, first: tuple, second: tuple) -> tuple:
    """Compose two lower-triangular 2x2 affine steps `(m00, m10, m11, s, w)`, their offsets in `numbers`."""
    m1_00, m1_10, m1_11, s1, w1 = first
    m2_00, m2_10, m2_11, s2, w2 = second
    m00 = m2_00 * m1_00
    m10 = m2_10 * m1_00 + m2_11 * m1_10
    m11 = m2_11 * m1_11
    suffix = (1,) * extra
    e00 = m2_00.reshape(*m2_00.shape, *suffix)
    e10 = m2_10.reshape(*m2_10.shape, *suffix)
    e11 = m2_11.reshape(*m2_11.shape, *suffix)
    s_out = numbers.added(numbers.scaled(e00, s1), s2)
    w_out = numbers.added(numbers.added(numbers.scaled(e10, s1), numbers.scaled(e11, w1)), w2)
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


SEQUENTIAL_WALK = 16
"""The longest walk every backend steps a token at a time (`_sequential`), one compiled step a token in a
scan, where a longer one composes its tokens' steps as an associative tree: the tree's compensated
double-float compositions at each height are a step's graph again, which XLA's fusion passes read whole, so
a walk's compile grows with its height's copies where its run gains little from the tree's depth. An
in-context memory walks each of its chunks so (`dew.nn.memory`), a few tokens to 16."""


def _sequential(length: int) -> bool:
    """Whether a walk of `length` tokens steps them in turn (`SEQUENTIAL_WALK`): every walk on a CPU, which
    runs a tree's heights as unrolled graphs, and a short one anywhere."""
    return generation.backend() == 'cpu' or length <= SEQUENTIAL_WALK


def _lower_tri_walk_states(numbers: _Numbers, spec: tuple[tuple[int, bool], ...], m00, m10, m11, init0, init1,
                           *terms) -> tuple:
    """Lower-triangular 2-state affine walk returning its states in `numbers` (`BANDED`'s unrecombined)."""
    axis = m00.ndim - 1
    extra = init0.ndim - axis
    suffix = (1,) * extra
    m00, m10, m11 = sharding.placed_alike(sharding.varied_alike([m00, m10, m11]), whole=(axis,))
    full_shape = (*m00.shape, *init0.shape[axis:])
    zero = numbers.split(sharding.varying_like(jnp.zeros(full_shape, init0.dtype), m00, init0, init1, *terms))
    drives = [zero, zero]
    cursor = 0
    for target, paired in spec:
        if paired:
            gate, vec = terms[cursor], terms[cursor + 1]
            cursor += 2
            part = numbers.scaled(gate.reshape(*gate.shape, *suffix), numbers.split(vec))
        else:
            part = numbers.split(terms[cursor])
            cursor += 1
        drives[target] = numbers.added(drives[target], part)
    u0 = _align_bands(drives[0], m00, axis, extra)
    u1 = _align_bands(drives[1], m00, axis, extra)
    if _sequential(m00.shape[axis]):
        # One compiled loop over the token axis: a tree of compensated affine compositions duplicates the
        # scale/renormalization graphs at each height.
        gates = (m00, m10, m11)
        leaves, drives_tree = jax.tree.flatten((u0, u1))
        full = sharding.placed_alike(sharding.varied_alike([*leaves, jnp.expand_dims(init0, axis),
                                                         jnp.expand_dims(init1, axis)]), whole=(axis,))
        drives = jax.tree.unflatten(drives_tree, full[:-2])
        inputs = jax.tree.map(lambda x: jnp.moveaxis(x, axis, 0), (gates, *drives))
        initial = tuple(numbers.split(jnp.squeeze(seed, axis=axis)) for seed in full[-2:])

        def step(carried, token):
            x, y = carried
            (a, b, c), dx, dy = token
            ax, bx, cy = numbers.products(*(gate.reshape(*gate.shape, *suffix) for gate in (a, b, c)), x, y)
            next_x = numbers.added(ax, dx)
            next_y = numbers.added(numbers.added(bx, cy), dy)
            return (next_x, next_y), (next_x, next_y)

        _, states = jax.lax.scan(step, initial, inputs)
        return jax.tree.map(lambda x: jnp.moveaxis(x, 0, axis), states)
    p00, p10, p11, moved, offset = jax.lax.associative_scan(
        functools.partial(_compose_lower_tri, numbers, extra), (m00, m10, m11, u0, u1), axis=axis)
    i0 = numbers.split(jnp.expand_dims(init0, axis))
    i1 = numbers.split(jnp.expand_dims(init1, axis))
    x = numbers.added(numbers.scaled(p00.reshape(*p00.shape, *suffix), i0), moved)
    y = numbers.added(numbers.added(numbers.scaled(p10.reshape(*p10.shape, *suffix), i0),
                                    numbers.scaled(p11.reshape(*p11.shape, *suffix), i1)), offset)
    return x, y


def _lower_tri_walk_value(spec: tuple[tuple[int, bool], ...], m00, m10, m11, init0, init1,
                          *terms) -> tuple[jax.Array, jax.Array]:
    """Lower-triangular 2-state affine walk `X_t = m00_t X_{t-1} + sum u0_t`,
    `Y_t = m11_t Y_{t-1} + m10_t X_{t-1} + sum u1_t`: `spec` pairs `(target, paired)` for each drive term in
    `terms` (`vec` or `(gate, vec)`). Under the run's fast forms in fp32 (`PLAIN`), as the in-context
    memories' references step it; under its accurate forms (`Numerics.accurate`) in two-band double-float
    coordinates (`BANDED`, rows 14199, 14200), recombined once."""
    if not generation.numerics().accurate:
        return _lower_tri_walk_states(PLAIN, spec, m00, m10, m11, init0, init1, *terms)
    x_b, y_b = _lower_tri_walk_states(BANDED, spec, m00, m10, m11, init0, init1, *terms)
    if _sequential(m00.shape[-1]):
        states = jax.lax.map(_recombine_bands, jax.tree.map(_stack_alike, x_b, y_b))
        return states[0], states[1]
    return _recombine_bands(x_b), _recombine_bands(y_b)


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
    gate_grad = {}
    if banded and _sequential(r00.shape[axis]):
        contracted = [(slot, xp if slot in (0, 1) else yp, lam_x if slot == 0 else lam_y)
                      for slot in live if slot < 3]
        contracted += [(slot, mate, lam_x if target == 0 else lam_y)
                       for slot, (kind, target, mate) in slot_info.items() if slot in live and kind == 'gate']
        if len(contracted) > 1:
            slots, factors, targets = zip(*contracted, strict=True)
            parts = jax.lax.map(lambda pair: reduce_tail(scale(*pair)),
                                (_stack_alike(*factors), jax.tree.map(_stack_alike, *targets)))
            gate_grad = dict(zip(slots, parts, strict=True))
    found = []
    for slot in live:
        if slot in gate_grad:
            raw = gate_grad[slot]
        elif slot == 0:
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
    walk = functools.partial(_lower_tri_walk_states, BANDED) if banded else _lower_tri_walk
    lam_y_rev, lam_x_rev = walk(
        ((0, False), (1, False)), _shifted_rev(r11, axis, length), _shifted_rev(r10, axis, length),
        _shifted_rev(r00, axis, length), z1, z0, jnp.flip(gy, axis), jnp.flip(gx, axis))
    return (jax.tree.map(lambda leaf: jnp.flip(leaf, axis), lam_x_rev),
            jax.tree.map(lambda leaf: jnp.flip(leaf, axis), lam_y_rev))


def _lower_tri_adjoint_value(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], axis: int,
                             extra: int, shape_axes: tuple[int, ...], r00, r10, r11, xp, yp, gx, gy,
                             *r_terms) -> tuple[jax.Array, ...]:
    """Reverse adjoint walk and slot contractions: in unrecombined two-band double-floats under the run's
    accurate forms (`Numerics.accurate`, row 14200), else in fp32, as its walk
    (`_lower_tri_walk_value`)."""
    banded = generation.numerics().accurate
    lam_x, lam_y = _reverse_walk_states(r00, r10, r11, gx, gy, axis, banded=banded)
    return _pullback_slots(spec, live, r00, r10, r11, xp, yp, lam_x, lam_y, r_terms, axis=axis,
                           extra=extra, shape_axes=shape_axes, banded=banded)


def _plain_lower_tri_adjoint(spec: tuple[tuple[int, bool], ...], live: tuple[int, ...], axis: int,
                             extra: int, shape_axes: tuple[int, ...], r00, r10, r11, xp, yp, gx, gy,
                             *r_terms) -> tuple[jax.Array, ...]:
    """Differentiable mirror of `_lower_tri_adjoint_value` through `_lower_tri_walk` for higher-order AD."""
    lam_x, lam_y = _reverse_walk_states(r00, r10, r11, gx, gy, axis, banded=False)
    return _pullback_slots(spec, live, r00, r10, r11, xp, yp, lam_x, lam_y, r_terms, axis=axis,
                           extra=extra, shape_axes=shape_axes, banded=False)


_lower_tri_adjoint = bind(
    Statement("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order",
              meaning=_plain_lower_tri_adjoint, nondiff_argnums=(0, 1, 2, 3, 4)),
    Realization(_lower_tri_adjoint_value, kind=Protected()))
"""The reverse adjoint walk and slot contractions (`_lower_tri_adjoint_value`, two-band double-floats under
the accurate forms), its derivatives at every order JAX's of its plain mirror (`_plain_lower_tri_adjoint`,
`derivatives.bind`): a second order's tangent, its value the walk's."""


def _lower_tri_walk(spec: tuple[tuple[int, bool], ...], m00, m10, m11, init0, init1, *terms):
    """`_lower_tri_walk_value` as a linear map of its entering states and its drives' vectors (`_walked`),
    its coefficients and its paired drives' gates the map's residuals: its tangent in them the walk again,
    driven by each coefficient's tangent times the state it multiplies and each gate's times its vector,
    every order a walk; its transpose the reverse adjoint walk (`_lower_tri_adjoint`)."""
    drives = tuple((target, paired, False) for target, paired in spec)
    held, moving = _walk_parts(drives, terms)
    return _walked(drives, (m00, m10, m11), held, (init0, init1, moving))


def _walk_parts(drives: tuple[tuple[int, bool, bool], ...], terms) -> tuple[tuple, tuple]:
    """Each drive's held part and moving part among the walk's flat `terms` (`drives` each `(target, paired,
    gate_moves)`): an unpaired drive's vector moving (none held); a paired one's gate held and vector
    moving, or, `gate_moves`, its gate moving and vector held (a coefficient's tangent driving the state
    it multiplies)."""
    held, moving, cursor = [], [], 0
    for _, paired, gate_moves in drives:
        if paired:
            gate, vec = terms[cursor], terms[cursor + 1]
            held.append(vec if gate_moves else gate)
            moving.append(gate if gate_moves else vec)
            cursor += 2
        else:
            held.append(None)
            moving.append(terms[cursor])
            cursor += 1
    return tuple(held), tuple(moving)


def _walk_terms(drives: tuple[tuple[int, bool, bool], ...], held, moving) -> list:
    """`_walk_parts`' inverse: the walk's flat terms, each paired drive's gate before its vector."""
    terms = []
    for (_, paired, gate_moves), kept, moved in zip(drives, held, moving, strict=True):
        if paired:
            terms.extend((moved, kept) if gate_moves else (kept, moved))
        else:
            terms.append(moved)
    return terms


def _walk_slot(drives: tuple[tuple[int, bool, bool], ...], index: int) -> int:
    """The adjoint's slot (`_slot_table`'s) of drive `index`'s moving part: its vector's, or its gate's."""
    base = 5 + sum(2 if paired else 1 for _, paired, _ in drives[:index])
    _, paired, gate_moves = drives[index]
    return base + 1 if paired and not gate_moves else base


def _walked(drives: tuple[tuple[int, bool, bool], ...], coefficients: tuple, held: tuple, moving: tuple):
    """The walk of `drives` as one linear map (`generation.linear_map`) of `moving` (its entering states
    and each drive's moving part), `coefficients` and the drives' `held` parts its residuals."""
    spec = tuple((target, paired) for target, paired, _ in drives)
    avals = jax.tree.map(jax.typeof, moving)

    def apply(residuals, moved):
        (m00, m10, m11), kept = residuals
        init0, init1, parts = moved
        return _lower_tri_walk_value(spec, m00, m10, m11, init0, init1, *_walk_terms(drives, kept, parts))

    def adjoint(residuals, cotangents):
        (m00, m10, m11), kept = residuals
        gx, gy = cotangents
        axis = m00.ndim - 1
        live = (3, 4, *(_walk_slot(drives, index) for index in range(len(drives))))
        # The moving parts' own values no slot of theirs reads (each reads its mate): zeros in their place,
        # and the states only the coefficients' slots read.
        placeholders = tuple(jnp.zeros((), gx.dtype) for _ in drives)
        raw = _lower_tri_adjoint(spec, live, axis, gx.ndim - m00.ndim, tuple(range(m00.ndim, gx.ndim)),
                                 m00, m10, m11, jnp.zeros_like(gx), jnp.zeros_like(gy), gx, gy,
                                 *_walk_terms(drives, kept, placeholders))
        flat = [_match_like(part, aval) for part, aval in zip(raw, jax.tree.leaves(avals), strict=True)]
        return (flat[0], flat[1], tuple(flat[2:]))

    def pullback(residuals, cotangents):
        # The adjoint walk is itself a linear map of the cotangents, whose transpose is the walk (self-dual):
        # a batched pullback reads the mesh only within it, as a shadowed vmap's lanes need
        # (`lanes.batched_pullback`), and reverse over reverse is the walk again.
        given = tuple(map(jax.typeof, cotangents))

        def walked_back(saved, directions):
            dx, dy = apply(saved, directions)
            return _match_like(dx, given[0]), _match_like(dy, given[1])

        return generation.linear_map(adjoint, walked_back, residuals, cotangents, traced_tangent=True)

    def driven(residuals, tangents, moved, output, moved_tangents):
        (m00, m10, m11), kept = residuals
        coefficient_tangents, kept_tangents = tangents
        init0, init1, parts = moved
        entering_tangents = moved_tangents[:2] if moved_tangents is not None else (None, None)
        part_tangents = moved_tangents[2] if moved_tangents is not None else (None,) * len(drives)
        axis, length = m00.ndim - 1, m00.shape[m00.ndim - 1]
        x_prev, y_prev = (sharding.concatenated(sharding.varied_alike(
            [jnp.expand_dims(seed, axis), jax.lax.slice_in_dim(state, 0, length - 1, axis=axis)]), axis=axis)
            for seed, state in ((init0, output[0]), (init1, output[1])))
        new_drives, new_held, new_moving = [], [], []
        for target, tangent, state in zip((0, 1, 1), coefficient_tangents, (x_prev, x_prev, y_prev),
                                          strict=True):
            if tangent is not None:
                new_drives.append((target, True, True))
                new_held.append(state)
                new_moving.append(tangent)
        # A held part's tangent moves, the drive's moving part held beside it (a gate's tangent times its
        # vector, a vector's times its gate); a moving part's tangent drives as the part does, its held part
        # beside it: the walk's whole tangent one walk, its transpose one adjoint walk.
        for (target, paired, gate_moves), kept_part, tangent, part, part_tangent in zip(
                drives, kept, kept_tangents, parts, part_tangents, strict=True):
            if paired and tangent is not None:
                new_drives.append((target, True, not gate_moves))
                new_held.append(part)
                new_moving.append(tangent)
            if part_tangent is not None:
                new_drives.append((target, paired, gate_moves))
                new_held.append(kept_part)
                new_moving.append(part_tangent)
        entering = tuple(_zeros_as(jax.typeof(seed), seed, m00) if tangent is None else tangent
                         for seed, tangent in zip((init0, init1), entering_tangents, strict=True))
        return _walked(tuple(new_drives), (m00, m10, m11), tuple(new_held), (*entering, tuple(new_moving)))

    return generation.linear_map(apply, pullback, (coefficients, held), moving, residual_tangent=driven)


def momentum_walk(mu, a, real, update, momentum, weights):
    """Each token's momentum and weights `(S, W)` of a memory stepped with momentum `mu` and kept share `a`
    a token (`[..., C]`, the tokens last), a token's affine step `S' = mu S + u`, `W' = a W + mu S + u` by its
    `update` `u` (`[..., C, *shape]`), from the entering `momentum` and `weights` (`[..., *shape]`): carried
    in two-band double-float coordinates (`_lower_tri_walk`) through its application to the entering pair so
    cancelling entering pairs stay finite (row 14200), mixed-binade states stay exact, and sub-ULP updates
    survive (row 14199), an absent token's (`real` False) step the identity. The in-context memory's general
    path walks a chunk by it (`dew.nn.memory`), as Titans' form walks a mini-batch (`_titans`): one walk, one
    order of arithmetic."""
    if mu is None and a is None:
        # No moving-average or forget gate: on a real token M is its update, W its prefix
        # added to W0. A padded token retains M as well as W, including before the first update.
        axis = real.ndim - 1
        shape = (*real.shape, *(1,) * (update.ndim - real.ndim))
        live = real.reshape(shape)
        steps = jnp.where(live, update, 0)
        last = jax.lax.cummax(jnp.where(real, jnp.arange(real.shape[axis]), -1), axis=axis)
        moved = jnp.take_along_axis(update, jnp.maximum(last, 0).reshape(shape), axis=axis)
        moments = jnp.where((last >= 0).reshape(shape), moved, jnp.expand_dims(momentum, axis))
        return moments, _prefix_added(axis, weights, steps)
    mu = jnp.zeros((), update.dtype) if mu is None else mu
    a = jnp.ones((), update.dtype) if a is None else a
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


def _scaled_ratio_meaning(power: int, root, *factors):
    """`(prod factors) / root^power` as written, its derivatives JAX's: the scaled quotient's meaning
    (`_scaled_ratio_value` its value, bit by bit in range)."""
    dtype = jnp.result_type(jnp.float32, root, *factors)
    product = functools.reduce(jnp.multiply, (jnp.asarray(factor, dtype) for factor in factors))
    return product / jnp.asarray(root, dtype) ** power


_scaled_ratio = bind(Statement("test_a_mini_batched_memorys_prefixes_and_norm_hold_every_order",
                               meaning=_scaled_ratio_meaning, nondiff_argnums=(0,)),
                     Realization(_scaled_ratio_value))


def layer_normed(x, weight, bias, eps: float, live=None):
    """`x`'s LayerNorm over its last axis under the affine `weight` and `bias`, `(x - mean x) / sqrt(var +
    eps) w + b`: its rows less their shift first (`norms.row_shift`, Dew's layer norm's own, which the
    memory's general path reads: `[2^24, 2^24 + 2]` normalized unshifted to `[0, 1.15]`
    where it is `[-1, 1] / 1.41` at an epsilon of one), then the centered rows under the reciprocal root and
    the weight: under the fast forms (the default) as written, at their speed; under the accurate ones
    (`Numerics.accurate`) the scaled quotient `_scaled_ratio`, so the forward overflows or underflows no
    intermediate product where the value stays in range (row 14200: `g = 2^110` over centered `2^32` and
    root `2^50` reads `2^92`, `w = 2^-101` over root `2^50` reads `2^-119`, centered `2^-100` under
    `w = 2^100` reads `2^-50`), its derivatives the written quotient's. A row `live` (`[..., 1]`, where
    given) marks absent takes a root of one: its zero row's root, `sqrt(eps)`, is zero or NaN at an epsilon
    of zero or below (the layer's own, `ResidualMemory(epsilon=...)`), which its caller's masked result's
    zero cotangent met as NaN."""
    shifted = x - row_shift(x, -1)
    centered = shifted - jnp.mean(shifted, axis=-1, keepdims=True)
    variance = jnp.mean(centered * centered, axis=-1, keepdims=True) + eps
    variance = variance if live is None else jnp.where(live, variance, jnp.ones((), variance.dtype))
    weight = jnp.asarray(weight, variance.dtype)
    if not generation.numerics().accurate:
        return centered * jax.lax.rsqrt(variance) * weight + bias
    return _scaled_ratio(1, jnp.sqrt(variance), centered, weight) + bias

def inner_gradient(k, v, km, weight, bias, eps: float, live=None):
    """Half the inner loss's gradient at the memory's readout `km` (`k M`), `[..., D]`: the memory's output
    `k + (LN(km) w + b)` (the residual around its key, as `dew.nn.memory`'s `ResidualMemory`) against the
    value `v`, through the affine LayerNorm's pullback (autodiff's, `layer_normed`). The residual first, as
    the memory computes its output: against `v - k`, a key of 2^100 beside a value of 1 rounded the target and
    erased the error. `live` is `layer_normed`'s."""
    normed, pullback = jax.vjp(functools.partial(layer_normed, weight=weight, bias=bias, eps=eps, live=live),
                               km)
    (gradient,) = pullback((k + normed) - v)
    return gradient


def mini_batches(chunk: int, keys, *operands, valid=None):
    """`keys` and each of `operands` `[B, H, T, ...]` as `[N, B, H, chunk, ...]`, their tokens past the last
    whole chunk zero (`inputs.sequence_blocks`), and which tokens are real, `[N, B, H, chunk]`, placed and
    varying as the keys, which write the states (an Explicit mesh's rows; a checked `shard_map`'s axes: a
    mask of the queries' varied the states where only the queries did), a token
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
    across the sequence. The affine whole before the residual, as the memory's norm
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
    and rates was refused, as were replicated states beside writes
    a head-split affine placed."""
    placed = next(filter(None, map(sharding.explicit_spec, operands)), None)
    if placed is not None:
        mesh = placed.mesh
        rows, heads = sharding.spec_partitions(placed.spec, 2)[:2]
    else:
        split = next(filter(None, map(sharding.explicit_spec, affine)), None)
        if split is None:
            return affine, operands
        mesh, rows, heads = split.mesh, None, sharding.spec_partitions(split.spec, 1)[0]

    def placed_as(x, *axes):
        partitions = (*axes, *(None,) * (x.ndim - len(axes)))
        own = sharding.explicit_placement(jax.typeof(x))
        spec = (jax.sharding.PartitionSpec(*partitions) if own is None
                else sharding.with_partitions(own.spec, partitions))
        return jax.sharding.reshard(x, jax.sharding.NamedSharding(mesh, spec))
    return tuple(placed_as(x, heads) for x in affine), tuple(placed_as(x, rows, heads) for x in operands)


def prepared_operands(query, key, value, weight, bias, gates, state, shapes, scale=None, valid=None):
    """A mini-batched memory's operands (`chunk`'s) in `at_least_fp32` of their
    dtype, heads before tokens (`[B, H, T, D]`; `gates` each `[B, H, T]`), the inner loss's affine `[H, 1, D]`
    and the entering states (zeros `[B, H, *shape]` of each of `shapes` where `state` is None), placed alike,
    the state-writing keys' rows and heads first (an Explicit mesh's; `placed_alike`), and the states typed as
    every operand writing them varies (a checked `shard_map`'s manual axes), as every step's states are, the
    queries, which read them alone, apart (a state left as it entered, replicated beside queries split, was
    typed split); `(q, k, v, affine, gates, states)`, the queries times `scale` where
    given. A token `valid` (`[B, T]`) marks absent zero in every operand before any product (its scale's among
    them: an absent query of inf times its zero cotangent was NaN in the scale's gradient), and the states
    typed as the mask varies too (one device's tokens absent, the other's live). One preparation for both
    memories."""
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
