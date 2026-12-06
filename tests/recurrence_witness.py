"""Check 2's native step witness for the recurrence template (row 2084, link 3): each record its launches
store between them, held inside its launch step's enclosure on the native records that step reads.

The template's launches already store a chunk's inverse less its unit diagonal `a`, its weighted keys `w` (the
solve), the memory it enters `h`, its corrected values `c` (the states), and its output `o` (the output);
`chunk_forward.kept_forward` returns them (`recorded`). For the gated delta rule with a decay a head, each
chunk and head (`chunk_step`):

1. `a` from the keys, write gates and log decays: the system `tril(beta (k k^T) exp2(g_s - g_t))`, inverted by
   doubling in its merges' staged dtype (`algebra.doubled`), stored as the call holds it;
2. `w`, and `u`'s enclosure, from the stored `a` (the operand its products stage): `x beta [exp2(g)] + a (x
   beta [exp2(g)])` (`algebra.weighted`);
3. `c` from `u`, the stored `w` and the memory entering: `u - w S` (`algebra.corrected`), the memory staged
   as `h` is stored;
4. the next chunk's `h` (the last chunk's final memory) from the carry, `c`'s fp32 values and the keys:
   `S exp2(g_last) + k^T (c exp2(g_last - g))` (`algebra.scalar_write`, `carried`);
5. `o` from the queries, keys, `h` and `c`: `scale ((q h) exp2(g) + tril(q k^T exp2(g_s - g_t)) c)`
   (`algebra.chunk_scores`, `chunk_output`).

Under a decay a key dimension (Kimi delta attention's, `key_enclosures`) the pairs are the intra launch's,
each pair of sub-chunks' decay factored (`key_pairs`) and each sub-chunk's own pairs each their own decay
(`key_diagonal`), the weights gated by each key's own decay, the keys gated to the chunk's end, and each key
row of the memory decayed by its own.

Each enclosure is `interval_certificates`' outward interval arithmetic under the native contracts; this
module adds each log decay's base-2 prefix within `EXPONENT_BOUND` of its exact value (XLA's compensated
scan, `recurrence_algebra.prefix`; under a decay a key dimension the template's scan's high half alone, half
an fp32 unit further, `Exponents.of`), then the kernel's own roundings of its differences."""

import dataclasses
import functools
import hashlib
import math
from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from certified import allowance
from interval_certificates import (
    PART_BOUNDS,
    Iv,
    Lane,
    add,
    aligned,
    blocked,
    cast,
    dot,
    exp2,
    exp2_reach,
    fp32,
    fused,
    held_cell,
    held_iv,
    hull,
    meet,
    mul,
    neg,
    onto,
    operand,
    out,
    outward,
    point,
    row_dot,
    saturated,
    staged,
    two_parts_reach,
    where,
    within,
)
from native_certificates import TRUNCATING, separated, truncating_underflow
from op_certificates import BFLOAT16, FLOAT16, FLOAT32

from dew._hashing import array_fingerprint
from dew.nn.kernels import recurrence_algebra, tables
from dew.nn.kernels.templates import product
from dew.nn.kernels.templates.recurrence import (
    anchored as anchored_pairs,
    chunk_forward,
    intra,
    mainloop,
    template,
)

LOG2E = recurrence_algebra.LOG2_E
EXPONENT_BOUND = 2.0 ** -38
"""How far a position's prefix `hi + lo` (`recurrence_algebra.prefix`) lies from its exact `log2(e)
cumsum(g)`, as a share of `log2(e) sum |g|` over the positions it spans: each compensated add rounds two adds
of its remainders, each within 2^-23 of their sum, at most 2^-24 of the running value each, 2^-47; a
position of a 64-long chunk takes at most 63 such adds (the prefix launch's running sum down a column,
`intra._running_prefix`; a doubling scan's 12), under 2^-41 in all, and each token's exponent `g log2(e)` is
a Dekker product and its rounded remainder, within 2^-46 of it. Twice their sum, and more."""
FRACTION = 2.0 ** -22
"""What `algebra.raised` rounds off its exponent: the fraction `(whole - floor(whole)) + part`, under 2,
rounded twice to nearest."""
PAIR_FRACTION = 2.0 ** -21
"""What `algebra.decayed` rounds off a pair's exponent: each side's fraction (where the side is under one, its
distance from its floor rounds), their difference and its sum with the low halves', each under 2."""
ZERO_WHOLE = -127
"""A pair whose integers differ by this or less weighs zero (`algebra.between`'s exact power of two at its
zero exponent bits, `float_bits.exact_power2`)."""


@dataclasses.dataclass(frozen=True)
class Exponents:
    """A chunk's positions' base-2 log decays from its start, `log2(e) cumsum(g)` (`exact`, float64 within
    2^-50 of it), and how far the kernel's prefix may lie from each (`bound`: `EXPONENT_BOUND`, and a key
    dimension's rounding)."""
    exact: np.ndarray
    bound: np.ndarray

    @classmethod
    def of(cls, g, *, rounded: bool = False, clamped: bool = False) -> "Exponents":
        """A chunk's exponents of its log decays `g` `[C]` (a head's) or `[C, Dk]` (a key dimension's, each
        column its own prefix: the prefix launch's scan of the same exact terms, `intra._prefix`, a running
        compensated sum or a doubling, its adds within the associative scan's bound). A `rounded` prefix
        (`Lane.rounded_prefix`, `mainloop.prefix_limbs`) is the scan's sum rounded to one fp32, its
        high half alone: half an fp32 unit of the sum further, a subnormal one's at least. A `clamped`
        call's decays are first held at its floor (`Lane.clamped`, `mainloop.clamped`, in fp32 as the call
        clamps them)."""
        g = np.asarray(g, np.float64)
        if clamped:
            g = np.maximum(g, float(np.float32(mainloop.DECAY_FLOOR)))
        columns = g.reshape(len(g), -1)
        exact = np.array([[math.fsum(columns[:s + 1, j]) for j in range(columns.shape[1])]
                          for s in range(len(g))]).reshape(g.shape) * LOG2E
        spanned = np.cumsum(np.abs(g), axis=0) * LOG2E * (1 + 2.0 ** -40)
        bound = EXPONENT_BOUND * spanned + 2.0 ** -50 * np.abs(exact)
        if rounded:
            bound = bound + 2.0 ** -24 * (np.abs(exact) + bound) + 2.0 ** -150
        return cls(exact, bound)

    def raised(self, lane: Lane) -> Iv:
        """`algebra.raised(hi, lo)` at each position: the decay from the chunk's start."""
        spread = self.bound + FRACTION
        return raised_exponent(outward(self.exact - spread, self.exact + spread), lane)

    def gated(self, lane: Lane) -> Iv:
        """`algebra.scalar_write`'s gate at each position, `raised(last - hi, last_lo - lo)`: the
        difference of the his rounded to nearest (half an fp32 unit of it) and of the los."""
        difference = self.exact[-1] - self.exact
        spread = (self.bound[-1] + self.bound + 2.0 ** -24 * np.abs(difference) * (1 + 2.0 ** -20)
                  + 2.0 ** -46 * (np.abs(self.exact[-1]) + np.abs(self.exact)) + FRACTION)
        return raised_exponent(outward(difference - spread, difference + spread), lane)

    def pairs(self, lane: Lane) -> Iv:
        """`algebra.decayed(hi, lo, hi, lo)` `[C, C]`: each pair's decay `exp2(E_s - E_t)` (`between`), the
        upper triangle's left to the caller's mask."""
        return between(self.exact[:, None], self.bound[:, None], self.exact[None, :], self.bound[None, :],
                       lane)


def raised_exponent(exponents: Iv, lane: Lane) -> Iv:
    """`exp2` of a base-2 exponent within `exponents` as `algebra.raised` forms it: its fraction's exp2 at the
    lane's reach (`exp2`, the fraction an fp32 under 2) scaled by its integer part's power of two
    (`precision.power2`), whose last product rounds once to nearest on fp32's grid, below its normal
    range among its subnormals unless the lane flushes them (`fp32`); each end at its own floor (`exp2(x)` is
    monotone in `x`). Taken as one fp32 operand of exp2, an exponent near -40 sat on a grid 2^-18 apart, past
    the fraction's own: legal decays the algebra forms between its points lay outside (778 of 1024 at decays
    down to -3 a token, row 5412's witness). Scaled exactly, a decay past -149 left its subnormal rounding
    out: a query's memory gradient at a subnormal decay lay one subnormal step past it (M-MC-7)."""
    def scaled(at, side):
        whole = np.floor(at)
        fraction = exp2(Iv(at - whole, at - whole), lane)
        return np.ldexp(getattr(fraction, side), whole.astype(np.int32))

    return fp32(Iv(scaled(exponents.lo, "lo"), scaled(exponents.hi, "hi")), lane)


def between(later, later_bound, earlier, earlier_bound, lane: Lane) -> Iv:
    """`algebra.between` of two separated prefixes, `exp2(later - earlier)` (broadcasting): each side's
    exponent within its bound of exact, their fractions' difference rounded (`PAIR_FRACTION`), exp2 at the
    lane's reach and scaled by the wholes' difference exactly (a product below fp32's normal range among its
    subnormals unless the lane flushes them), zero where the integers' difference may reach `ZERO_WHOLE`."""
    difference = later - earlier
    spread = later_bound + earlier_bound + 2.0 ** -46 * (np.abs(later) + np.abs(earlier)) + PAIR_FRACTION
    found = raised_exponent(outward(difference - spread, np.minimum(difference + spread, 126.0)), lane)
    # The integers' difference lies within two of the exponent's.
    lo = np.where(difference - spread < ZERO_WHOLE + 2, 0.0, found.lo)
    return Iv(lo, np.where(difference + spread < ZERO_WHOLE - 2, 0.0, found.hi))


def _lags(size: int) -> np.ndarray:
    index = np.arange(size)
    return index[:, None] - index[None, :]


def inverse(k, beta, exponents: Exponents, lane: Lane) -> Iv:
    """The solve's stored inverse less its unit diagonal, `[C, C]` (`mainloop._solved`): the system
    `algebra.keyed` (`k k^T` over the key blocks, times the pairs' decays, times the row's write gate), then
    `algebra.doubled` on `-system`, each level's two merges staged in fp16 (a 16-bit call) or as parts."""
    product = blocked(point(k), point(np.asarray(k).T), lane, parts=(lane.given, lane.given))
    decayed = fp32(mul(product, exponents.pairs(lane)), lane)
    system = fp32(mul(decayed, point(np.asarray(beta)[:, None])), lane)
    size = np.shape(k)[0]
    return solved(where(_lags(size) > 0, system, point(np.zeros((size, size)))), lane)


def _merges(lane: Lane) -> tuple:
    """`(merge, merged)`: a value staged in the form the doubling's merges take (`mainloop._merged`: fp16
    where `lane.merged` is zero, else fp32 parts), and a product of two so staged, as the tensor cores sum it
    (`dot`)."""
    merge_lane = dataclasses.replace(lane, held=lane.merged, wide=True) if lane.merged else None

    def merge(x: Iv) -> Iv:
        return staged(x, merge_lane) if merge_lane is not None else cast(x, FLOAT16)

    def merged(x: Iv, y: Iv) -> Iv:
        if merge_lane is not None:
            return dot(x, y, merge_lane, parts=(lane.merged, lane.merged))
        return dot(x, y, lane, FLOAT16)

    return merge, merged


def solved(system: Iv, lane: Lane) -> Iv:
    """`algebra.solved` of a chunk's strictly lower system `[C, C]`: `algebra.doubled` on `-system`, each
    level's two merges staged in fp16 (a 16-bit call's), less the unit diagonal."""
    lower_a = neg(system)
    size = system.lo.shape[0]
    rows, cols = np.indices((size, size))
    identity = (rows == cols).astype(np.float64)
    first = (rows % 2 == 1) & (cols == rows - 1)
    current = Iv(identity + np.where(first, lower_a.lo, 0.0), identity + np.where(first, lower_a.hi, 0.0))
    merge, merged = _merges(lane)
    width = 2
    while width < size:
        lower = ((rows // width) % 2 == 1) & (cols // width == rows // width - 1)
        power = merged(merge(current), merge(lower_a))
        masked = where(lower, power, point(np.zeros((size, size))))
        joined = merged(merge(masked), merge(current))
        current = fp32(add(current, joined), lane)
        width *= 2
    return Iv(current.lo - identity, current.hi - identity)


def own_inverses(system: Iv, lane: Lane, sub: int) -> list[Iv]:
    """Each sub-chunk's own block of a chunk's strictly lower system inverted, `(I + D)^-1`, as
    `own_pairs._inverted` forms it: a column at a time, `x_i = -sum_{m < i} D_im x_m` past its unit entry,
    an fp32 sum in order of `m` whose each product an add may contract (`fused`), zero above the unit;
    staged in the merges' form (`_merges`)."""
    merge, _ = _merges(lane)
    columns = np.arange(sub)
    inverses = []
    for start in range(0, system.lo.shape[0], sub):
        block = slice(start, start + sub)
        lo, hi = system.lo[block, block], system.hi[block, block]
        found: list[Iv] = []
        for i in range(sub):
            total = point(np.zeros(sub))
            for m in range(i):
                entry = Iv(np.full(sub, lo[i, m]), np.full(sub, hi[i, m]))
                total = fp32(add(total, fused(mul(entry, found[m]), lane)), lane)
            found.append(Iv(np.where(columns > i, 0.0, np.where(columns == i, 1.0, -total.hi)),
                            np.where(columns > i, 0.0, np.where(columns == i, 1.0, -total.lo))))
        inverses.append(merge(Iv(np.stack([row.lo for row in found]), np.stack([row.hi for row in found]))))
    return inverses


def solved_blocks(system: Iv, lane: Lane) -> Iv:
    """The intra walk's inverse of a chunk's strictly lower system `[C, C]` under a decay a key dimension
    (`intra._solved`, since the solve joined the walk): each sub-chunk's own block inverted (`own_inverses`),
    then a row block of blocks at a time `X_b = X_bb (E_b - L_b X)`, `L_b` the pairs before its sub-chunk
    (`algebra.columns_before`) and `X` the row blocks solved before it, each staged in the merges' form
    (`_merges`, zero past them), `E_b - L_b X` fp32 and staged, each product summed as the tensor cores sum
    it; each row block stored less its unit diagonal, fp32. The doubling (`solved`) puts its roundings
    elsewhere: Kimi delta attention's native inverse lay outside its enclosure at 0.1% of its entries on an
    H100 (row 12981)."""
    merge, merged = _merges(lane)
    size, sub = system.lo.shape[0], SUB
    identity = np.eye(size)
    # The row blocks solved so far as staged, zero past them; and the inverse as stored, a row block each.
    stacked, solved_rows = (Iv(np.zeros((size, size)), np.zeros((size, size))) for _ in range(2))
    for b, inverse in enumerate(own_inverses(system, lane, sub)):
        rows = slice(b * sub, (b + 1) * sub)
        unit = point(identity[rows])
        right = unit
        if b:
            before = np.arange(size) < b * sub
            pairs = Iv(np.where(before, system.lo[rows], 0.0), np.where(before, system.hi[rows], 0.0))
            right = fp32(add(unit, neg(merged(merge(pairs), stacked))), lane)
        found = merged(inverse, merge(right))
        stored, kept = fp32(add(found, neg(unit)), lane), merge(found)
        for whole, part in ((solved_rows, stored), (stacked, kept)):
            whole.lo[rows], whole.hi[rows] = part.lo, part.hi
    return solved_rows


def weighted(lower, tile, beta, decay: Iv | None, lane: Lane) -> tuple[Iv, Iv]:
    """`algebra.weighted` from the stored inverse `lower` (the operand its product stages): `(fp32 value,
    stored)`, the scaled tile `tile beta [decay]` rounded for the product; its diagonal's last multiply
    may contract into the final add."""
    diagonal = mul(point(tile), point(np.asarray(beta)[:, None]))
    scaled = fp32(diagonal, lane)
    if decay is not None:
        # A head's decay a row's, `[C]`; a key dimension's its own entry's, `[C, Dk]`.
        diagonal = mul(scaled, decay if decay.lo.ndim == 2 else Iv(decay.lo[:, None], decay.hi[:, None]))
        scaled = fp32(diagonal, lane)
    held = (lane.held, lane.held)
    value = fp32(add(fused(diagonal, lane), dot(point(lower), staged(scaled, lane), lane, parts=held)), lane)
    return value, staged(value, lane)


def corrected(values: Iv, weights, entering, lane: Lane) -> Iv:
    """`algebra.corrected`'s fp32 value, `u - w S`: the stored weighted values `values`, the stored weighted
    keys, and the memory entering staged as the states launch stores it (`entering`, its key slices each a
    fresh product summed from zero)."""
    product = blocked(point(weights), point(entering), lane, parts=(lane.held, lane.held))
    return fp32(add(values, neg(product)), lane)


def carried(carry: Iv, values: Iv, k, exponents: Exponents, lane: Lane) -> Iv:
    """The memory leaving the chunk, fp32 (`algebra.scalar_write`, `carried`): the carry decayed to the
    chunk's end plus the keys against the corrected values gated to it, each staged as the call holds it."""
    gate = exponents.gated(lane)
    gated = fp32(mul(values, Iv(gate.lo[:, None], gate.hi[:, None])), lane)
    keys = point(np.asarray(k).T)
    write = dot(keys, staged(gated, lane), lane, parts=(lane.given, lane.held))
    decay = exponents.raised(lane)
    held = Iv(np.full(carry.lo.shape, decay.lo[-1]), np.full(carry.lo.shape, decay.hi[-1]))
    return fp32(add(fused(mul(carry, held), lane), write), lane)


def output(q, k, entering, values, exponents: Exponents, scale: float, lane: Lane) -> Iv:
    """The chunk's fp32 output before its store (`algebra.chunk_scores`, `chunk_output`): its own pairs'
    scores staged as the call holds them, the memory it entered read through the decayed queries, each term
    scaled by fp32's `scale` and their sum rounded once, either product before it maybe contracted."""
    given, held = lane.given, lane.held
    products = blocked(point(q), point(np.asarray(k).T), lane, parts=(given, given))
    scores = fp32(mul(products, exponents.pairs(lane)), lane)
    size = np.shape(q)[0]
    scores = staged(where(_lags(size) >= 0, scores, point(np.zeros((size, size)))), lane)
    memory = blocked(point(q), held_iv(entering), lane, parts=(given, held))
    decay = exponents.raised(lane)
    memory = fp32(mul(memory, Iv(decay.lo[:, None], decay.hi[:, None])), lane)
    factor = point(np.float32(scale))
    local = dot(scores, held_iv(values), lane, parts=(held, held))
    return fp32(add(fused(mul(memory, factor), lane), fused(mul(local, factor), lane)), lane)


def keys_gated_enclosures(step: "Step", scale: float, lane: Lane) -> dict[str, Iv]:
    """`enclosures` of a chunk whose write gate takes the keys' side (`mainloop.Call.gated_keys`, Mamba2's SSD
    under the fast forms): the memory it leaves, fp32 (`algebra.keys_gated_carried`: the carry decayed to the
    chunk's end, plus each key row gated in fp32 by its write gate times its decay to the end and staged as
    the call's boundaries pass, `Step.limbs`, against the values as given), and its output before its store
    (`chunk_scores` with each key column scaled by its write gate before the scores round, `chunk_output`).
    The scores' tile is a derived form (`algebra.derived_tile`), its products, decays and gates multiplied in
    either association: their enclosure is both's hull. Its output reads the memory the chunk enters as the
    output launch reads it (`Step.read`)."""
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    entering = point(step.read)
    gate = fp32(mul(exponents.gated(lane), point(step.beta)), lane)
    limbed = dataclasses.replace(lane, held=step.limbs)
    keys = staged(fp32(mul(point(step.k), Iv(gate.lo[:, None], gate.hi[:, None])), lane), limbed)
    write = dot(Iv(keys.lo.T, keys.hi.T), point(step.v), lane, parts=(step.limbs, lane.given))
    decay = exponents.raised(lane)
    held = Iv(np.full(step.carry.lo.shape, decay.lo[-1]), np.full(step.carry.lo.shape, decay.hi[-1]))
    leaving = fp32(add(fused(mul(step.carry, held), lane), write), lane)
    products = blocked(point(step.q), point(np.asarray(step.k).T), lane, parts=(lane.given, lane.given))
    pairs = exponents.pairs(lane)
    columns = point(np.asarray(step.beta)[None, :])
    scores = hull(fp32(mul(fp32(mul(products, pairs), lane), columns), lane),
                  fp32(mul(products, fp32(mul(pairs, columns), lane)), lane))
    size = np.shape(step.q)[0]
    scores = staged(where(_lags(size) >= 0, scores, point(np.zeros((size, size)))), lane)
    memory = fp32(mul(blocked(point(step.q), entering, lane, parts=(lane.given, lane.held)),
                      Iv(decay.lo[:, None], decay.hi[:, None])), lane)
    factor = point(np.float32(scale))
    local = dot(scores, point(step.v), lane, parts=(lane.held, lane.given))
    output = fp32(add(fused(mul(memory, factor), lane), fused(mul(local, factor), lane)), lane)
    return {"h": leaving, "o": out(output, lane)}


def values_gated_enclosures(step: "Step", scale: float, lane: Lane) -> dict[str, Iv]:
    """`enclosures` of a chunk without the delta rule whose write gate takes the values' side (its values held
    in parts, `Lane.held`: an fp32 call's, or a 16-bit one's under the accurate forms, Lightning's or the
    SSD's): its corrected values, the values times their write gate as stored (`algebra.weighted`'s
    identity inverse, `corrected` with no weighted keys), the memory it leaves (`carried`), and its output."""
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    written = fp32(mul(point(step.v), point(np.asarray(step.beta)[:, None])), lane)
    values = meet(written, held_cell(step.c, lane))
    return {"c": staged(written, lane), "h": carried(step.carry, values, step.k, exponents, lane),
            "o": out(output(step.q, step.k, step.h, step.c, exponents, scale, lane), lane)}


class Step(NamedTuple):
    """One chunk and head's operands as its launches read them (float64), its records' stored values, and the
    carry entering it (the fp32 values the states launch holds)."""
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    a: np.ndarray
    w: np.ndarray
    h: np.ndarray
    read: np.ndarray
    """The memory it enters as the output launch reads it (`Run.read`)."""
    c: np.ndarray
    carry: Iv
    limbs: int
    """The parts its boundaries pass in (`Run.limbs`)."""


def solved_step(step: Step, decay: Iv, lane: Lane) -> tuple[Iv, Iv, Iv]:
    """A step's records past its solve, from its stored inverse: the weighted keys under `decay` (a head's
    `[C]` or a key dimension's `[C, Dk]`) as stored, the corrected values as stored, and their fp32 values
    the write takes (within their enclosure and rounding to the stored `c`)."""
    _, w = weighted(step.a, step.k, step.beta, decay, lane)
    _, u = weighted(step.a, step.v, step.beta, None, lane)
    c = corrected(u, step.w, step.h, lane)
    return w, staged(c, lane), meet(c, held_cell(step.c, lane))


def enclosures(step: Step, scale: float, lane: Lane) -> dict[str, Iv]:
    """Each record's enclosure in its stored values (`a`, `w`, `c`, `o`) and the memory leaving the chunk,
    fp32 (`h`, the next chunk's entering memory before its store's rounding), each from the native records
    its launch reads (the module's docstring)."""
    if np.ndim(step.g) == 2:
        return key_enclosures(step, scale, lane)
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    w, c, values = solved_step(step, exponents.raised(lane), lane)
    stored = staged(inverse(step.k, step.beta, exponents, lane), lane)
    return {"a": stored, "w": w, "c": c,
            "h": carried(step.carry, values, step.k, exponents, lane),
            "o": out(output(step.q, step.k, step.h, step.c, exponents, scale, lane), lane)}


SUB = recurrence_algebra.SUB
"""The sub-chunk a decay a key dimension's pairs factor over (`algebra.key_block_pairs`)."""


def key_pairs(rows: Iv, k, exponents: Exponents, lane: Lane, scale: float = 1.0) -> Iv:
    """`algebra.key_block_pairs` `[C, C]` under a decay a key dimension, the pairs of sub-chunks before each
    row's (zero within it, `key_diagonal`'s): `sum_k r_ik k_jk exp2(E_ik - E_jk)` factored at row `i`'s
    sub-chunk's first token `G_s`, the rows gated down (`exp2(E_i - G_s)`) and every earlier key up
    (`exp2(G_s - E_j)`, `algebra.gated_up`), the gated rows then `scale`d, each an fp32 product taken as its
    operand form (`operand`), a
    sub-chunk's rows against the keys before it one product over every key block, summed in one native
    sum's bound of its terms (each pair one sub-chunk's product's; the others add its exact zeros)."""
    exact, bound = exponents.exact, exponents.bound
    size = np.shape(k)[0]
    firsts = np.arange(size) // SUB * SUB
    down = between(exact, bound, exact[firsts], bound[firsts], lane)
    gated = fp32(mul(fp32(mul(rows, down), lane), point(np.float32(scale))), lane)
    gated = operand(gated, lane, lane.pairing)
    lo, hi = np.zeros((size, size)), np.zeros((size, size))
    for place in range(SUB, size, SUB):
        up = between(exact[place][None, :], bound[place][None, :], exact[:place], bound[:place], lane)
        keyed = operand(fp32(mul(point(np.asarray(k)[:place]), up), lane), lane, lane.pairing)
        mine = slice(place, place + SUB)
        product = dot(Iv(gated.lo[mine], gated.hi[mine]), Iv(keyed.lo.T, keyed.hi.T), lane, FLOAT32,
                      parts=(lane.pairing, lane.pairing))
        lo[mine, :place], hi[mine, :place] = product.lo, product.hi
    return Iv(lo, hi)


def key_diagonal(rows: Iv, k, exponents: Exponents, lane: Lane) -> Iv:
    """`algebra.key_diagonal_bands` `[C, C]` under a decay a key dimension, the pairs within each row's
    sub-chunk at or before it (zero elsewhere; a strict system's diagonal the caller masks): `sum_k r_ik
    k_jk exp2(E_ik - E_jk)` (`_diagonal_terms`), the terms' sum over every key block within one sum's bound
    of them (a key block's sum and its adds into the total, at most as many roundings as the width's
    terms)."""
    return _terms_summed(_diagonal_terms(rows, k, exponents, lane), lane)


def _diagonal_terms(rows: Iv, k, exponents: Exponents, lane: Lane) -> Iv:
    """`key_diagonal`'s terms `[C, C, K]`, a key column each: each pair's decay the product of its tokens'
    own (`algebra.token_decays`, `between` of each token against the one before), rounded a factor at a time
    from the row's own token back (`pair_e = pair_(e - 1) a_(i - e + 1)`), each term the row times the key
    rounded, then times its decay; under `Lane.unit_pairs` the key times its pair's decay rounded, then the
    row times it (`algebra.decayed_key`, the native loop's fold, `own_pairs._own_span`); the last multiply an
    add may fuse; zero off its sub-chunk's pairs at or before a row."""
    exact, bound = exponents.exact, exponents.bound
    size = np.shape(k)[0]
    tokens = np.arange(size)
    placed = ((tokens[:, None] // SUB) == (tokens[None, :] // SUB)) & (tokens[:, None] >= tokens[None, :])
    # Each token's own decay against the one before, `own[t - 1]` token `t`'s.
    own = between(exact[1:], bound[1:], exact[:-1], bound[:-1], lane)
    # Each row's chain so far, from its own token back: its pair's decay, each factor rounded in turn.
    start = point(np.ones(exact.shape))
    lo, hi = np.zeros((size, size, *exact.shape[1:])), np.zeros((size, size, *exact.shape[1:]))
    lo[tokens, tokens], hi[tokens, tokens] = start.lo, start.hi
    chain_lo, chain_hi = start.lo.copy(), start.hi.copy()
    for e in range(1, SUB):
        rows_e = tokens[tokens % SUB >= e]
        found = fp32(mul(Iv(chain_lo[rows_e], chain_hi[rows_e]), Iv(own.lo[rows_e - e], own.hi[rows_e - e])),
                     lane)
        chain_lo[rows_e], chain_hi[rows_e] = found.lo, found.hi
        lo[rows_e, rows_e - e], hi[rows_e, rows_e - e] = found.lo, found.hi
    chain, key = Iv(lo, hi), point(np.asarray(k)[None, :, :])
    if lane.unit_pairs:
        terms = fused(mul(Iv(rows.lo[:, None, :], rows.hi[:, None, :]), fp32(mul(chain, key), lane)), lane)
    else:
        keyed = fp32(mul(Iv(rows.lo[:, None, :], rows.hi[:, None, :]), key), lane)
        terms = fused(mul(keyed, chain), lane)
    return where(placed[:, :, None], terms, point(np.zeros(terms.lo.shape)))


def _terms_summed(terms: Iv, lane: Lane, *, products: int = 1, aligned_terms=None) -> Iv:
    """Terms `[C, C, K]` summed over their last axis within one native sum's bound of them, each term
    `products` products the sum takes (an anchored term's issued pairs of parts, `product.terms`), its
    magnitude at least `aligned_terms`' where given (a tensor core's alignment of its parts, `dot`'s)."""
    live = ((terms.lo != 0) | (terms.hi != 0)).sum(-1) * products
    each = np.maximum(np.abs(terms.lo), np.abs(terms.hi))
    if aligned_terms is not None:
        each = np.maximum(each, aligned_terms)
    magnitude = each.sum(-1) * (1 + 2.0 ** -50)
    slack = (allowance(magnitude, live, TRUNCATING["float32"], truncating_underflow(lane.flushes))
             + (live + 1) * 2.0 ** -52 * magnitude)
    return onto(outward(terms.lo.sum(-1) - slack, terms.hi.sum(-1) + slack), FLOAT32)


def key_anchored(rows: Iv, k, exponents: Exponents, lane: Lane, *, undecided: bool = False) -> Iv:
    """`anchored.step`'s own pairs `[C, C]` under a decay a key dimension whose layer bounds it
    (`Lane.anchored`), each sub-chunk's pairs at or before a row one product: `sum_k r_ik k_jk exp2(E_ik -
    E_jk)` with both factors taken at the sub-chunk's middle token `A` (`algebra.own_anchors`), the rows gated
    by `exp2(E_i - A)` and the keys by `exp2(A - E_j)` (`between`, either sign), each an fp32 product taken
    as its operand form (`operand`, `Lane.pairing`), the products over the key blocks summed in one native
    sum's bound of their terms (`key_pairs`' own); zero elsewhere. Where its guard may fail on a key block
    (`undecided`, `_undecided`), each term either arithmetic's (`_diagonal_terms`'), enclosed a term at a time
    before their sum: a key block takes either, so any mixture of them is enclosed."""
    size = np.shape(k)[0]
    tokens = np.arange(size)
    gated, keyed = (operand(found, lane, lane.pairing)
                    for found in _anchored_operands(rows, k, exponents, lane))
    placed = ((tokens[:, None] // SUB) == (tokens[None, :] // SUB)) & (tokens[:, None] >= tokens[None, :])
    zeros = point(np.zeros((size, size)))
    if not undecided:
        product = dot(gated, Iv(keyed.lo.T, keyed.hi.T), lane, FLOAT32, parts=(lane.pairing, lane.pairing))
        return where(placed, product, zeros)
    count, share, lost = product_terms(lane.pairing)
    terms = mul(Iv(gated.lo[:, None, :], gated.hi[:, None, :]),
                Iv(keyed.lo[None, :, :], keyed.hi[None, :, :]))
    # Each term's parts as the tensor cores align them (`dot`'s `pairs`), its dropped pairs' share of them
    # (`dot`'s `lost`) widening it.
    pairs = aligned(gated, BFLOAT16)[:, None, :] * aligned(keyed, BFLOAT16)[None, :, :]
    widen = lost * pairs * (1 + 2.0 ** -50)
    terms = where(placed[:, :, None], outward(terms.lo - widen, terms.hi + widen),
                  point(np.zeros(terms.lo.shape)))
    either = hull(terms, _diagonal_terms(rows, k, exponents, lane))
    return where(placed, _terms_summed(either, lane, products=count, aligned_terms=pairs * share), zeros)


def product_terms(parts: int) -> tuple[int, float, float]:
    """Two operands' products in `parts` parts each as `dot` issues them (`product.terms`): their count, the
    share of a term the pairs issued may hold and the share the pairs dropped may (`PART_BOUNDS`)."""
    issued = product.terms(parts, parts)
    dropped = [(i, j) for i in range(parts) for j in range(parts) if (i, j) not in issued]
    return (len(issued), sum(PART_BOUNDS[i] * PART_BOUNDS[j] for i, j in issued),
            sum(PART_BOUNDS[i] * PART_BOUNDS[j] for i, j in dropped))


def _anchored_operands(rows: Iv, k, exponents: Exponents, lane: Lane) -> tuple[Iv, Iv]:
    """`anchored.step`'s scaled rows and keys `[C, K]` before their parts: each times its anchored factor
    (`algebra.own_anchored`, `between` of its prefix and its sub-chunk's middle token's, either sign), one
    fp32 product."""
    exact, bound = exponents.exact, exponents.bound
    tokens = np.arange(np.shape(k)[0])
    anchors = tokens // SUB * SUB + SUB // 2
    down = between(exact, bound, exact[anchors], bound[anchors], lane)
    up = between(exact[anchors], bound[anchors], exact, bound, lane)
    return fp32(mul(rows, down), lane), fp32(mul(point(np.asarray(k)), up), lane)


def _undecided(outputs: Sequence[Iv], k, exponents: Exponents, lane: Lane) -> bool:
    """Whether `anchored.step`'s guard may fail on any of a chunk's key blocks, which it decides jointly
    over every output's rows and the keys (`recurrence_algebra`'s `own_reach_exceeded` and `own_out_of_band`):
    a token's whole exponent within its prefix's bound possibly past `OWN_REACH` from its anchor's, or an
    element of the rows or keys as `key_anchored` scales them (`_anchored_operands`, the same intervals)
    past the band at either end, reaching below it (a nonzero value in it may: an interval meeting zero but
    not zero alone), or not finite. Where it may, the kernel takes either arithmetic a block, so
    `key_anchored` encloses both."""
    exact, bound = exponents.exact, exponents.bound
    tokens = np.arange(np.shape(k)[0])
    anchors = tokens // SUB * SUB + SUB // 2
    if not np.all(np.isfinite(exact + bound)):
        return True
    # The kernel's own reach test (`own_reach_exceeded`) of the prefix's whole powers of two at either end
    # of its bound against its anchor's at the other.
    low, high = (np.floor(end).astype(np.float32) for end in (exact - bound, exact + bound))
    whole = np.zeros(low.shape, np.float32)
    for near, far in ((low, high), (high, low)):
        if np.any(recurrence_algebra.own_reach_exceeded((near, whole), (far[anchors], whole))):
            return True
    band = 2.0 ** recurrence_algebra.OWN_BAND
    # Each scaled operand beside its given one: the kernel's band test reads whether the given element is
    # nonzero (`own_out_of_band`), so a nonzero one its scaling rounds to zero still leaves the band (a review
    # of 9aec30a9f: a bf16 query of 2^-110 fifty powers below its anchor scales to 2^-160, zero in fp32).
    pairs = [(rows, _anchored_operands(rows, k, exponents, lane)[0]) for rows in outputs]
    pairs.append((point(np.asarray(k)), _anchored_operands(outputs[0], k, exponents, lane)[1]))
    for given, found in pairs:
        largest = np.maximum(np.abs(found.lo), np.abs(found.hi))
        least = np.where((found.lo <= 0) & (found.hi >= 0), 0.0,
                         np.minimum(np.abs(found.lo), np.abs(found.hi)))
        nonzero = (given.lo != 0) | (given.hi != 0)
        if (np.any(~np.isfinite(largest)) or np.any(largest > band)
                or np.any(nonzero & (least < 1 / band))):
            return True
    return False


def key_enclosures(step: Step, scale: float, lane: Lane) -> dict[str, Iv]:
    """`enclosures` under a decay a key dimension (`g` `[C, Dk]`, Kimi delta attention's, its pairs of
    sub-chunks factored and each sub-chunk's own each their own decay): the intra launch's system (the
    write-gated keys' pairs, strict, fp32) and scores (the
    queries' pairs, scaled, stored as held), the solve, the weights under each key's decay, the keys gated
    to the chunk's end (`algebra.key_decayed_write`, stored), the memory each key row decays by its own,
    and the output's one sum of the gated queries against the memory and the scores against the values
    (`algebra.key_gated`, `key_decayed_output`)."""
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    raised = exponents.raised(lane)
    size = np.shape(step.k)[0]
    zeros = point(np.zeros((size, size)))
    tokens = np.arange(size)
    own = (tokens[:, None] // SUB) == (tokens[None, :] // SUB)

    writes = fp32(mul(point(step.k), point(np.asarray(step.beta)[:, None])), lane)
    undecided = lane.anchored and _undecided((writes, point(step.q)), step.k, exponents, lane)

    def diagonal(rows: Iv, k, exponents: Exponents, lane: Lane) -> Iv:
        """A sub-chunk's own pairs as the kernel forms them: each its own decay (`key_diagonal`); anchored
        (`key_anchored`) where its layer bounds its decays, either a term where its guard is `undecided`."""
        if not lane.anchored:
            return key_diagonal(rows, k, exponents, lane)
        return key_anchored(rows, k, exponents, lane, undecided=undecided)

    def pairs(rows: Iv) -> Iv:
        """Each sub-chunk's own pairs (`diagonal`) and the pairs of sub-chunks (`key_pairs`), each zero where
        the other is taken, so their sum exact."""
        within = diagonal(rows, step.k, exponents, lane)
        return where(own, within, key_pairs(rows, step.k, exponents, lane))

    system = where(_lags(size) > 0, pairs(writes), zeros)
    w, c, values = solved_step(step, raised, lane)
    exact, bound = exponents.exact, exponents.bound
    # `range_decay`: the prefixes' difference, compensated, then `raised`'s fraction.
    spread = bound[-1][None, :] + bound + 2.0 ** -46 * (np.abs(exact[-1])[None, :] + np.abs(exact)) + FRACTION
    reach = exp2(outward(exact[-1][None, :] - exact - spread, exact[-1][None, :] - exact + spread), lane)
    written = staged(fp32(mul(point(step.k), reach), lane), lane)
    write = dot(Iv(written.lo.T, written.hi.T), staged(values, lane), lane)
    held = Iv(np.broadcast_to(raised.lo[-1][:, None], step.carry.lo.shape),
              np.broadcast_to(raised.hi[-1][:, None], step.carry.lo.shape))
    leaving = fp32(add(fused(mul(step.carry, held), lane), write), lane)
    factor = point(np.float32(scale))
    # The pairs of sub-chunks the gated queries scaled by the scale's magnitude up to one (their sum held
    # across the key blocks), the rest and its sign the read sums'; each sub-chunk's own scaled once summed
    # (`algebra.block_masked`).
    shrinking, growing = min(abs(scale), 1.0), math.copysign(max(abs(scale), 1.0), scale)
    crossed = fp32(mul(key_pairs(point(step.q), step.k, exponents, lane, shrinking),
                       point(np.float32(growing))), lane)
    within = fp32(mul(diagonal(point(step.q), step.k, exponents, lane), factor), lane)
    scores = staged(where(_lags(size) >= 0, where(own, within, crossed), zeros), lane)
    queries = staged(fp32(mul(fp32(mul(point(step.q), raised), lane), factor), lane), lane)
    left = Iv(np.concatenate([queries.lo, scores.lo], 1), np.concatenate([queries.hi, scores.hi], 1))
    right = point(np.concatenate([step.h, step.c], 0))
    return {"a": staged(solved_blocks(system, lane.solving()), lane), "w": w, "c": c, "h": leaving,
            "o": out(dot(left, right, lane), lane)}


def stored_memory(iv: Iv, lane: Lane, limbs: int) -> Iv:
    """The memory as the states launch stores it in its `limbs` parts (`Run.limbs`): bf16, two bf16 limbs, or
    fp32 exactly."""
    return staged(iv, dataclasses.replace(lane, held=limbs))


RECORDS = ("a", "w", "c", "o", "h", "leaving")
KEYS_GATED_RECORDS = ("o", "h", "leaving")
"""The records a call whose write gate takes the keys' side keeps (`keys_gated_enclosures`): its values are
its corrected values, held as given."""
VALUES_GATED_RECORDS = ("c", "o", "h", "leaving")
"""The records a call without the delta rule whose write gate takes the values' side keeps
(`values_gated_enclosures`)."""
WRITES = {"delta": RECORDS, "keys": KEYS_GATED_RECORDS, "values": VALUES_GATED_RECORDS}
"""Each write's records (`Run.write`)."""
"""The records the witness holds (`enclosed`)."""


@functools.cache
def interpreted_lane() -> Lane:
    """The arithmetic Mosaic GPU's interpreter runs a launch in, a CPU process's XLA, measured once: its
    `exp2`'s reach over the witness's own operands (`exp2_reach`: XLA's CPU exp2, computed as exp(x ln 2), is
    a step off some powers of two, 2^71 among them, which check 2's exact cases admit no lane breaking, so
    its reach is the witness's own measure, not `certified.lane`'s) and whether it flushes (`certified.lane`),
    a 16-bit call."""
    import jax
    import jax.numpy as jnp
    from certified import lane

    exp2 = jax.jit(jnp.exp2)
    reached = exp2_reach(lambda x: launched(exp2, (np.asarray(x, np.float32),), "XLA's exp2", records=False))
    return Lane(reached, lane().flushes, mainloop.block_of(mainloop.issued()[0]))


@dataclasses.dataclass(frozen=True)
class Run:
    """A call's operands as its launches read them and its records, one row: `q`, `k` `[N C, Hk, Dk]`, `v`
    `[N C, H, Dv]`, `g`, `beta` `[N C, H]` (float64 of their dtypes' values), laid a chunk at a time as the
    launches lay them (`laid_chunks`: a document's chunks its own, a chunk's rows past its tokens zero); each
    chunk and head's stored inverse less
    its diagonal `a` `[N, H, C, C]`, weighted keys `w` `[N, H, C, Dk]`, entering memory `h` `[N, H, Dk, Dv]`,
    corrected values `c` and output `o` `[N, H, C, Dv]`, an fp32 call's three parts summed; and the fp32
    memory each chunk leaves, `carries` `[N + 1, H, Dk, Dv]` from the initial memory: the final memory of the
    call over the tokens up to the chunk's last, at the same tiles (`recorded`), the state the states launch
    carries in fp32 and stores rounded as `h`, which `h`'s enclosure holds bit for bit (`enclosed`); and
    `begins` `[N]`, the chunks a packed call's documents past the row's first begin, which enter the zero
    memory such a document starts from in place of the one the chunk before leaves."""
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    a: np.ndarray
    w: np.ndarray
    h: np.ndarray
    read: np.ndarray
    """`h` as the output launch reads it (`mainloop.Call.entered`): its leading limb where it passes in
    limbs (`limbs`), else itself."""
    c: np.ndarray
    o: np.ndarray
    carries: np.ndarray
    begins: np.ndarray
    scale: float
    """The output's scale (the keys' width's inverse root, a delta rule's; 1, the SSD's)."""
    write: str
    """Its write (`WRITES`): the delta rule's; the write gate on the keys' side (`mainloop.Call.gated_keys`,
    the SSD's under the fast forms), no inverse, weighted keys or corrected values of its own (`a`, `w`, `c`
    zero); or on the values' side without the delta rule, its corrected values the gated values (`a`, `w`
    zero)."""
    held: int
    """The parts its launches hold the values they pass in (`Lane.held`)."""
    limbs: int
    """The parts its chunk boundaries pass in, the memories it enters, their gradients and a keys-gated
    write's gated keys (`mainloop.Call.memories`): `held`'s, or a training call's bf16 limbs
    (`mainloop.limbed`)."""
    rounded: bool
    """Whether its route's fast forms round it (`route_rounding`'s, or the call's own where given), as its
    backward takes it again (`_captured_backward`)."""
    given: int
    """The parts its operands are given in (`Lane.given`)."""
    wide: bool
    """Whether it is an fp32 call (`Lane.wide`)."""
    pairing: int
    """The parts a factored pair's fp32 operand takes (`Lane.pairing`, `intra.pairing_parts`)."""
    merged: int
    """The parts the doubling's merges take in fp32 (`Lane.merged`, `mainloop._merged`): zero for fp16."""
    tf32: Literal["plain", "rna", "read"]
    """How a one-part fp32 operand reaches its product (`Lane.tf32`): its family's issuer's, or plain where
    the launches were interpreted."""
    solve: tuple[int, Literal["plain", "rna", "read"]]
    """`merged` and `tf32` as a decay a key dimension's solve takes them (`Lane.solve`, `solve_family`)."""
    trained: bool
    """Whether the template trains the call (`Mosaic.trains`): its records the training forward's, the primal
    of the route's VJP, and its fast backward the template's; else the inference forward's."""
    unit_pairs: bool
    """Whether its own pairs fold each decay into the key before the row (`Lane.unit_pairs`): a delta rule's
    unit keys, as the draws' layers declare them."""
    anchored: bool
    """Whether its own pairs are anchored products (`Lane.anchored`: the layer declares its decay bound and
    its family's products read shared memory, `anchored.anchoring`)."""
    rounded_prefix: bool
    """Whether its decay a key dimension's prefix is its rounded sum alone (`Lane.rounded_prefix`,
    `mainloop.prefix_limbs`)."""
    clamped: bool
    """Whether its log decays are clamped before their prefix is summed (`Lane.clamped`,
    `mainloop.clamps`)."""
    kept: tuple = ()
    """What its forward kept for the fast backward, as its program returned it (`chunk_forward.kept_forward`'s
    `(inverse, kept)`), which the backward's witness takes (`_captured_backward`)."""

    @property
    def chunks(self) -> int:
        return self.a.shape[0]

    @property
    def chunk(self) -> int:
        """The tokens a chunk its launches took (`mainloop.Tiles.chunk`)."""
        return self.a.shape[-1]

    @property
    def heads(self) -> int:
        return self.a.shape[1]

    @property
    def limbed(self) -> bool:
        """Whether its chunk boundaries pass in limbs its values are not held in (`mainloop.Call.limbed`),
        its launches reading the memories once in their leading limb (`read`)."""
        return self.limbs != self.held

    def entered(self, n: int, head: int) -> np.ndarray:
        """The fp32 memory chunk `n` and value head `head` enter: zero where a document begins it (`begins`),
        else the one the chunk before leaves (`carries`)."""
        return np.zeros_like(self.carries[n, head]) if self.begins[n] else self.carries[n, head]

    def step(self, n: int, head: int, *, carry: Iv | None = None) -> Step:
        """Chunk `n` and value head `head`'s step: its operands, its records and the fp32 memory it enters
        (`entered`), unless given."""
        rows, key = slice(n * self.chunk, (n + 1) * self.chunk), head // (self.heads // self.k.shape[1])
        return Step(self.q[rows, key], self.k[rows, key], self.v[rows, head], self.g[rows, head],
                    self.beta[rows, head], self.a[n, head], self.w[n, head], self.h[n, head],
                    self.read[n, head], self.c[n, head],
                    point(self.entered(n, head)) if carry is None else carry, self.limbs)


def launched(program, operands: tuple, role: str, *, records: bool = True):
    """`program` (a jitted function) over `operands` as a GPU tier runs it, compiled in its prepare and
    executed in its run, where `records` with the launches the program it ran took (`reference_error.
    ahead_arm`'s `launched`: its prepare's trace's, its run's record's, outside a part its one lowering's,
    which lowers and compiles it afresh at each call there: a call that reads none asks none), a label a
    program: the role, which names every option the program closes over, the device assumed and the
    operands' shapes and dtypes, never their values, which a prepare's placeholders change (rows 8497,
    9550): a second call at one program in a prepare reuses its first (`ahead_arm`'s), a call's options
    left out of its label a program of its own, refused."""
    import jax
    from reference_error import ahead_arm

    from dew.nn.kernels import generation

    shapes = ", ".join(f"{np.dtype(x.dtype).name}{list(np.shape(x))}" for x in jax.tree.leaves(operands))
    label = f"recurrence witness, {role}, {generation.assumption()}, {shapes}"
    return ahead_arm(program, label, launched=records)(*operands)


def _through(operands: tuple, starts, last: int) -> tuple:
    """A call's operands and documents (`recorded`'s) with every token past `last` the identity (no decay,
    key, value or write, no document begun), at the call's own shape, in NumPy: its walk past `last` leaves
    the memory as it was, bit for bit (`S 1 + 0`), so its final memory is the one leaving token `last`."""
    past = np.arange(np.shape(operands[0])[1]) > last
    held = [np.where(past.reshape(1, -1, *([1] * (np.ndim(x) - 2))), np.zeros_like(x), x)
            for x in operands[:5]]
    return (*held, operands[5]), None if starts is None else starts & ~past[None]


def _route_forward(route, operands: tuple, form: str, *, inference: bool = False) -> tuple:
    """The forward of `route` over `operands` as a training step runs it, the template's (`chosen`):
    `(output, final memory, tiles, trained, bound)`, `bound` the template op's bound arguments, the options
    it took (`unit_pairs`, ...). The training forward, the primal of the route's VJP, where the template
    trains the call (`Mosaic.trains`, `trained`) and the `inference` forward is not asked; else the inference
    forward: a training step takes another kernel for a call the template does not train (an fp32 call's
    backward on an A100's registers, 264 to 328 a thread). `form` names the options `route` closes over,
    which its launches' labels carry. Whether the template trains the call is read from the inference
    forward's launch as traced (`_traced_launches`), its program compiled and run only where its outputs are
    the ones returned: compiled for every form, the witness's GPU tier prepares spent 2 to 9 s a form on a
    program a trained call never ran (77 s of an sm90 prepare of its three flows)."""
    import jax

    def template_launch(launches):
        [(bound, tiles)] = [(observed.keyed, observed.config) for observed in launches
                            if isinstance(observed.op, template.Mosaic)]
        return bound, tiles

    bound, tiles = template_launch(_traced_launches(route, operands))
    trained = template.MOSAIC.trains(bound, template.Mosaic.launched())
    if trained and not inference:
        trained_forward = jax.jit(lambda *x: jax.vjp(route, *x)[0])
        (o, final), launches = launched(trained_forward, operands, f"training forward, {form}")
    else:
        (o, final), launches = launched(jax.jit(route), operands, f"inference forward, {form}")
    bound, tiles = template_launch(launches)
    return o, final, tiles, trained, bound


def _traced_launches(route, operands: tuple):
    """The kernel launches `route` takes over `operands` (`tuning.seen`'s, held), traced at their shapes as a
    GPU tier's store traces its programs (`CompiledTruths.tracing`, where a part's store is open), compiling
    and running nothing."""
    import contextlib

    import jax
    from store_wire import COMPILED

    from dew.nn.kernels import tuning

    store = COMPILED.get()
    with tuning.seen() as found, contextlib.nullcontext() if store is None else store.tracing():
        jax.eval_shape(route, *operands)
    return found.held()


def declared_bound(g) -> float | None:
    """The decay bound a witnessed call's layer declares (`recurrence.Hooks.decay_bound`): `FLOOR` where its
    log decays are a key dimension's and every one lies above it (Kimi delta attention's bounded gate), else
    none (an unbounded layer's, Kimi Linear's)."""
    g = np.asarray(g)
    return FLOOR if g.ndim == 4 and float(np.min(g)) > FLOOR else None


def witnessed_route(delta: bool, *, scale: float, rounded: bool, starts=None,
                    max_segments: int | None = None, decay_bound: float | None = None):
    """The route a witnessed call runs: under the `delta` rule the chunked op over the draws' unit queries
    and keys, their sigmoid write gates bounded by 1 (`recurrence.Hooks.write_bound`, `unit_queries`) and
    their decays by `decay_bound` (`declared_bound`) as layers declare; without it the template's op as the
    SSD's route calls it (`recurrence_chunk.template_rule`, its output in the operands' dtype)."""
    from dew.nn.kernels import recurrence_chunk

    def route(*x):
        if not delta:
            return recurrence_chunk.template_rule(*x, starts, max_segments=max_segments, scale=scale,
                                                  delta=False, wide=False, rounded=rounded)
        return recurrence_chunk.chunk_gated_delta_rule(*x, starts=starts, max_segments=max_segments,
                                                       write_bound=1.0, decay_bound=decay_bound,
                                                       unit_queries=True)

    return route


def route_rounding(delta: bool, dtype) -> bool:
    """The rounding a witnessed call's route resolves at JAX's own default precision, as a model trains and
    the witnessed routes run (an fp32 call's rounds by the precision, `recurrence_chunk.fast_rounding`): the
    delta rule's route's (`chunk_rounding`), else the template called directly at the rated scan's
    (`fast_rounding`). Resolved at the suite's configured precision instead, an fp32 call's witness took
    three parts where its route took two ('the certify build is the production program')."""
    import jax

    from dew.nn.kernels import recurrence_chunk

    with jax.default_matmul_precision(None):
        return (recurrence_chunk.chunk_rounding(delta, dtype) if delta
                else recurrence_chunk.fast_rounding(dtype))


def laid_chunks(length: int, starts, max_segments: int | None, chunk: int) -> np.ndarray:
    """The chunks of `chunk` tokens a call of one row of `length` tokens lays its tokens in, `[N, 2]`: each
    chunk's first token and its count, in the launches' order (`chunked_launch.sequences`, the mainloop's
    layout): a row's own chunks, or each document's (its first token marked in `starts` `[1, T]`, up to
    `max_segments` a row) its own, so a document beginning inside a chunk starts a chunk of its own. Laid on
    the host's CPU: a GPU tier's prepare's device computes nothing (row 8497)."""
    import jax

    from dew.nn.inputs import cu_seqlens
    from dew.nn.kernels import chunked_launch

    with jax.default_device(jax.devices("cpu")[0]):
        if starts is None:
            table = chunked_launch.sequences(1, length, chunk=chunk).chunks
        else:
            documents = length if max_segments is None else max_segments
            table = chunked_launch.sequences(1, length, np.asarray(cu_seqlens(starts, documents + 1)),
                                             chunk=chunk).chunks
        table = np.asarray(table)
    chunks = tables.unpacked(chunked_launch.ChunkSpan, lambda i: table[:, i])
    kept = chunks.taken > 0
    return np.stack([chunks.start[kept], chunks.taken[kept]], axis=1)


def call_form(family, *, wide: bool, delta: bool, rounded: bool) -> tuple[int, int, str]:
    """The parts a call's operands and passed values take (`chunk_forward.prepared`'s `given` and `held`):
    one of a 16-bit value; an fp32 one's three, or under the fast forms its `family`'s
    (`mainloop._fast_parts`); and what its walk writes (`Run.write`)."""
    fast = 1 if family.takes_tf32 and family.transposes_tf32 else mainloop.FAST_PARTS
    exact_parts = product.bf16_part_count(accurate=True)
    given = (fast if rounded else exact_parts) if wide else 1
    held = given if delta or rounded else exact_parts
    return given, held, "delta" if delta else ("keys" if held == 1 else "values")


def solve_family(dtype):
    """The bundle a call of `dtype`'s decay a key dimension's solve issues by: the intra walk's
    (`intra.sub_chunked`, `pairs_family` on the target its launches plan for), else the call's
    (`mainloop.issued`)."""
    from dew.nn.kernels import generation

    family, interpreted = mainloop.issued(dtype)
    target = generation.interpreted_target() if interpreted else generation.gpu_target()
    return intra.pairs_family(target.generation, dtype) or family


def tf32_conversion(family) -> Literal["plain", "rna", "read"]:
    """How `family`'s products take a one-part fp32 operand (`Lane.tf32`): as itself where the launches
    are interpreted, else rounded first where the family rounds (`Family.rounds_tf32`), else read."""
    from dew.nn.kernels import generation

    if generation.backend() != "gpu":
        return "plain"
    return "rna" if family.rounds_tf32 else "read"


def recorded(q, k, v, g, beta, h0, *, starts=None, max_segments: int | None = None, carried: bool = True,
             delta: bool = True, rounded: bool | None = None, inference: bool = False) -> Run:
    """The records of the gated delta rule's training call on the template, forced (`generation.chosen`) at
    JAX's own default precision as a model trains it: `chunk_forward.kept_forward` at the tiles the route
    takes (`tuning.seen`), its output and final memory bit for bit the route's training forward's (the certify
    build is production's), on the device's bundle, interpreted off a GPU; where `inference`, the forward a
    call no gradient follows runs (`chunk_forward.forward`, the same launches keeping nothing, at its own
    tiles, `Tiles.forward`). Operands `[1, T, ...]`. With `carried`,
    each chunk's fp32 memory leaving it: the same launches at the same tiles over the chunks up to it, whose
    final memory, rounded as the launch stores `h`, is the next chunk's `h` bit for bit (`seams`, each
    chunk's: end_j == start_{j+1}); without, the initial and the final memories alone. A packed call's
    documents (`starts` `[1, T]`) lay their own chunks (`laid_chunks`), a document beginning inside a chunk
    included, its first chunk entering the zero memory. Without the `delta` rule, the template's op as the
    SSD's route calls it (`recurrence_chunk.template_rule`, scale 1, its output in the operands' dtype),
    `rounded` as the route's fast forms round it unless given (a 16-bit call's keys then take the write gate,
    `mainloop.Call.gated_keys`; unrounded, Lightning's, its values held in parts). An fp32 call's operands and
    passed values are held in parts as the mainloop holds them (`Lane.held`, `Lane.given`), each record their
    sum; a training call's chunk boundaries in limbs where its keys take the gate (`Run.limbs`,
    `Run.read`)."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import generation

    operands = (q, k, v, g, beta, h0)
    dtype = jnp.result_type(q, k, v)
    scale = k.shape[-1] ** -0.5 if delta else 1.0
    if rounded is None:
        rounded = route_rounding(delta, dtype)
    family = mainloop.issued(dtype)[0]
    solving = solve_family(dtype)
    wide = jnp.dtype(dtype) == jnp.float32
    given, held, write = call_form(family, wide=wide, delta=delta, rounded=rounded)
    route = witnessed_route(delta, scale=scale, rounded=rounded, starts=starts, max_segments=max_segments,
                            decay_bound=declared_bound(g))

    with jax.default_matmul_precision(None), generation.chosen(gated_delta_rule="mosaic_gpu"):
        # The options the call's programs close over name their launches (`launched`), the starts' by digest.
        hasher = hashlib.sha1()
        if starts is not None:
            array_fingerprint(hasher, np.asarray(starts))
        form = (f"delta {delta}, rounded {rounded}, inference {inference}, segments {max_segments}, starts "
                f"{None if starts is None else hasher.hexdigest()[:16]}")
        o, final, tiles, trained, bound = _route_forward(route, operands, form, inference=inference)
        # Whether the call's own pairs fold each decay into the key first, as the op took it.
        unit_pairs = bound.arguments.get("unit_pairs", False)
        decay_bound = bound.arguments.get("decay_bound")
        # The tiles the route's forward ran at: a training forward's own, or an inference forward's
        # (`Tiles.forward`, the template's primal), which a call its fast backward takes narrows apart.
        tiles = tiles if trained and not inference else tiles.forward or tiles
        chunk = tiles.chunk
        # It keeps what a backward reads where the route's training forward ran, as that forward did (a 16-bit
        # keys-gated call's boundaries then in limbs, `mainloop.limbed`), else as a forward alone; the delta
        # rule's whatever ran, its inverse the witness's to read, its numbers the same either way.
        keeps = delta or (trained and not inference)
        limbs = mainloop.LIMBS if mainloop.limbed(write == "keys", dtype, alone=not keeps) else held

        # One program for the call and each of its chunks' leaving memories (`through`), traced once, run as a
        # GPU tier runs it (`launched`); its family read in it from its operands, a family no identity states.
        program = jax.jit(lambda *x: chunk_forward.kept_forward(
            *x[:6], tiles=tiles, starts=x[6], max_segments=max_segments, scale=scale, delta=delta,
            rounded=rounded, family=mainloop.issued(jnp.result_type(*x[:3]))[0],
            interpret=generation.backend() != "gpu", unit_pairs=unit_pairs, decay_bound=decay_bound,
            keeps=keeps))

        def kept(*x, starts):
            return launched(program, (*x, starts), f"kept forward of {x[0].shape[1]} tokens, {form}",
                            records=False)

        kept_o, kept_final, forward_kept = kept(*operands, starts=starts)
        a, (w, h, c, _, _) = forward_kept
        for native, own in ((o, kept_o), (final, kept_final)):
            assert np.array_equal(np.asarray(native).view(np.uint8), np.asarray(own).view(np.uint8)), \
                "the certify build is the production program"
        (_, length, heads, value_width), key_width = v.shape, k.shape[-1]
        # A packed row its own chunks where its starts are its decay's resets (`chunk_forward.resets`).
        aligned = chunk_forward.resets(starts, length, chunk, decays=np.ndim(g) == 3, forked=False)
        table = laid_chunks(length, None if aligned else starts, max_segments, chunk)
        chunks = len(table)
        # Each chunk's leaving memory: the final memory of the call through its last token (`through`), the
        # document it ends then the row's last; over the tokens up to it alone, a prefix a chunk, each was
        # a shape of its own, a compile of the whole template each (67 of a GPU tier's 762 traces).
        ends = [kept(*prefixed, starts=documents)[1]
                for prefixed, documents in (_through(operands, starts, first + count - 1)
                                            for first, count in table[:-1])] if carried else []
    # The chunks the launches lay out (a packed call's every sequence's, its worst case's), of which the
    # call's come first.
    laid = np.shape(h)[0] // (limbs * heads * key_width)
    if not delta:
        # No inverse or weighted keys of its own, nor corrected values where its keys take the gate.
        a, w = (np.zeros((held * laid * chunk, heads * width)) for width in (chunk, key_width))
        if write == "keys":
            c = np.zeros((held * laid * chunk, heads * value_width))

    def chunked(x, width):
        return _summed_parts(x, held, laid * chunk).reshape(laid, chunk, heads, width).transpose(
            0, 2, 1, 3)[:chunks]

    memories, read = (x[:chunks] for x in _memories(h, limbs, held, (laid, heads, key_width, value_width)))
    carries = [np.asarray(h0, np.float64)[0], *(np.asarray(end, np.float64)[0] for end in ends)]
    unknown = np.full(carries[0].shape, np.nan)
    carries += [unknown] * (chunks - len(carries)) + [np.asarray(kept_final, np.float64)[0]]
    hosted_operands = _hosted_laid(operands, starts, table, chunk, given=given, delta=delta, aligned=aligned)
    output = _laid(np.asarray(kept_o, np.float64)[0], table, chunk).reshape(chunks, chunk, heads, value_width)
    begins = _begins(table, starts)
    return Run(**hosted_operands, a=chunked(a, chunk), w=chunked(w, key_width), h=memories, read=read,
               scale=scale, write=write, held=held, limbs=limbs, rounded=bool(rounded), given=given,
               wide=bool(wide),
               pairing=intra.pairing_parts(held),
               merged=mainloop.merge_parts(family, jnp.float32 if wide else dtype, held=held, ranged=False),
               tf32=tf32_conversion(family), trained=bool(trained), unit_pairs=unit_pairs,
               anchored=(np.ndim(g) == 4 and decay_bound is not None and jnp.dtype(dtype).itemsize == 2
                         and anchored_pairs.anchors_on(family)),
               solve=(mainloop.merge_parts(solving, jnp.float32 if wide else dtype, held=held, ranged=False),
                      tf32_conversion(solving)),
               rounded_prefix=mainloop.prefix_limbs(np.ndim(g) == 4, decay_bound, chunk, dtype) == 1,
               clamped=mainloop.clamps(np.ndim(g) == 4, decay_bound, chunk, dtype),
               c=chunked(c, value_width), o=output.transpose(0, 2, 1, 3), carries=np.stack(carries),
               begins=begins, kept=forward_kept)


def _hosted_laid(operands: tuple, starts, table, chunk: int, *, given, delta: bool, aligned: bool) -> dict:
    """A call's operands hosted as its launches take them (`hosted`) and laid as they lay them (`_laid`):
    where its rows are their own chunks (`aligned`, `chunk_forward.resets`), each start its token's decay's
    reset (`chunk_forward.RESET`)."""
    found = hosted(operands, given=given, delta=delta)
    if aligned:
        found["g"] = np.where(np.asarray(starts, bool)[0, :, None], chunk_forward.RESET, found["g"])
    return {name: _laid(value, table, chunk) for name, value in found.items()}


def _begins(table, starts) -> np.ndarray:
    """Whether each laid chunk begins a document on the zero memory (`chunked_launch.Sequences`): its first
    token a document's start past the row's first, a document laid from a chunk's edge, or on a row's own
    chunks one starting on its chunk's first token, whose run starts from none
    (`chunk_forward._aligned_runs`); one starting inside a row's own chunk is laid on the memory the run
    before it leaves, its reset zeroing that within the chunk."""
    return np.asarray([first > 0 and starts is not None and bool(np.asarray(starts)[0, first])
                       for first, _ in table])


def _summed_parts(x, parts: int, rows: int, taken: int | None = None) -> np.ndarray:
    """A record's stacked parts (`mainloop.Operand`, `parts` of them) summed, exactly, `[rows, ...]`: its
    first `taken` alone where given."""
    return np.asarray(x, np.float64).reshape(parts, rows, -1)[:taken].sum(0)


def _memories(h, limbs: int, held: int, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    """The memories each chunk enters `[laid, heads, key_width, value_width]` (`shape`) as stored, their
    `limbs` parts summed (`Run.limbs`), and as the output launch reads them (`mainloop.Call.entered`,
    `Run.read`): limbed, the leading limb alone."""
    laid, heads, key_width, _ = shape

    def entering(taken=None):
        return _summed_parts(h, limbs, laid * heads * key_width, taken).reshape(shape)

    return entering(), entering(1 if limbs != held else None)


def _chunked(named, laid: int, chunks: int, chunk: int) -> dict[str, np.ndarray]:
    """Each named backward record `(x, width)`, its stacked parts summed exactly, laid `[N, H, C, width]`
    over the `laid` chunks of `chunk` tokens its launches lay, the first `chunks` of them: `H` its own heads,
    a value head's, or a key head's where its launch sums a key head's value heads into one record (the
    queries' and keys' gradients; the scores' without the delta rule, `mainloop_backward._query_key`)."""
    def chunked(x, width):
        x = np.asarray(x, np.float64)
        heads = x.shape[-1] // width
        rows = x.reshape(-1, laid * chunk, heads * width).sum(0)
        return rows.reshape(laid, chunk, heads, width).transpose(0, 2, 1, 3)[:chunks]

    return {name: chunked(x, width) for name, (x, width) in named.items()}


def _laid(x: np.ndarray, table: np.ndarray, chunk: int) -> np.ndarray:
    """A row's `[T, ...]` laid `chunk` tokens at a time by `table` (`laid_chunks`), `[N C, ...]`: each chunk's
    tokens, its rows past them zero."""
    found = np.zeros((len(table) * chunk, *x.shape[1:]), x.dtype)
    for n, (first, count) in enumerate(table):
        found[n * chunk:n * chunk + count] = x[first:first + count]
    return found


def hosted(operands: tuple, *, given: int = 1, delta: bool = True) -> dict[str, np.ndarray]:
    """A call's operands `(q, k, v, g, beta, h0)` as its launches read them, one row's, float64 (`Run`'s): the
    queries, keys and values in their common dtype, in its `given` parts summed exactly (`product.formed`; an
    fp32 one-part operand itself, which its products read as TF32), the delta rule's write gate rounded to it
    (without the rule its own fp32), the log decay fp32. Computed on the host's CPU: a GPU tier's prepare's
    device computes nothing (row 8497)."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels.templates import product

    q, k, v, g, beta, _ = operands
    dtype = jnp.result_type(q, k, v)

    def host(x):
        held = np.asarray(x).astype(dtype).astype(np.float32)
        if given > 1:
            with jax.default_device(jax.devices("cpu")[0]):
                return sum(np.asarray(part, np.float64) for part in product.formed(held, given))[0]
        return np.asarray(held, np.float64)[0]

    gate = host(beta) if delta else np.asarray(np.asarray(beta, np.float32), np.float64)[0]
    return {"q": host(q), "k": host(k), "v": host(v), "g": np.asarray(g, np.float64)[0], "beta": gate}


def enclosed(run: Run, lane: Lane) -> dict[str, Iv]:
    """Each record's enclosure `[N, H, ...]` (`enclosures`), each chunk's step from the fp32 memory it enters:
    `a`, `w`, `c`, `o`; `h`, the memory each chunk enters as stored; `read`, a limbed call's leading limb of
    it, the fp32 memory rounded once as its store saturates it (`Run.limbed`, `saturated`); and `leaving`,
    the fp32 memory it leaves."""
    writes = {"delta": enclosures, "keys": keys_gated_enclosures, "values": values_gated_enclosures}
    enclose = writes[run.write]
    lane = dataclasses.replace(lane, held=run.held, given=run.given, wide=run.wide, pairing=run.pairing,
                               merged=run.merged, tf32=run.tf32, solve=run.solve, unit_pairs=run.unit_pairs,
                               anchored=run.anchored, rounded_prefix=run.rounded_prefix, clamped=run.clamped)
    found: dict[str, list] = {}
    for n in range(run.chunks):
        for head in range(run.heads):
            step = enclose(run.step(n, head), run.scale, lane)
            carried = point(run.entered(n, head))
            step["leaving"], step["h"] = step["h"], stored_memory(carried, lane, run.limbs)
            if run.limbed:
                step["read"] = saturated(carried, BFLOAT16)
            for name, iv in step.items():
                found.setdefault(name, []).append(iv)
    return {name: Iv(*(np.stack([getattr(iv, end) for iv in ivs]).reshape(run.chunks, run.heads,
                                                                           *ivs[0].lo.shape)
                       for end in ("lo", "hi"))) for name, ivs in found.items()}


def records(run: Run) -> dict[str, np.ndarray]:
    """Each record `[N, H, ...]`, as `enclosed` names them."""
    held = {"a": run.a, "w": run.w, "c": run.c, "o": run.o, "h": run.h, "leaving": run.carries[1:],
            "read": run.read}
    return {name: held[name] for name in (*WRITES[run.write], *(("read",) if run.limbed else ()))}


def witness(run: Run, lane: Lane) -> dict:
    """Whether each record of `run` lies inside its step's enclosure (`enclosed`), by record `[N, H, ...]`."""
    found, recorded_ = enclosed(run, lane), records(run)
    return {name: within(recorded_[name], found[name]) for name in recorded_}


def refusals(faulty: Run, claimed: Run, lane: Lane) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A fault's refusals, by record: `faulty`'s records held to the enclosures `claimed` gives them (the
    call's own operands and memories, about `faulty`'s records), and where those are separated from the
    enclosures on what the faulty kernel was given (`faulty`'s own, `native_certificates.separated`)."""
    truth, fault, found = enclosed(claimed, lane), enclosed(faulty, lane), records(faulty)
    return {name: (within(found[name], truth[name]), separated(truth[name], fault[name])) for name in found}


def rounded_cumsums(g, chunk: int) -> np.ndarray:
    """Log decays `[1, T, H]` whose exact prefix within each chunk of `chunk` tokens is `g`'s cumulative sum
    in fp32, token by
    token (row 2066's defect, the decay from a difference of rounded cumulative sums): each token's the
    difference of two neighbouring rounded sums, rounded to fp32, so the kernel's compensated prefix carries
    their rounding."""
    shape = np.shape(g)
    chunked = np.asarray(g, np.float32).reshape(shape[0], -1, chunk, shape[-1])
    sums = np.cumsum(chunked, axis=2, dtype=np.float32)
    before = np.concatenate([np.zeros_like(sums[:, :, :1]), sums[:, :, :-1]], axis=2)
    return (sums - before).astype(np.float32).reshape(shape)


def shifted(operands: tuple) -> tuple:
    """A call's operands `(q, k, v, g, beta, h0)` with each token one later: a neutral token first (no key,
    value, decay or write), the last dropped, so each chunk's boundary falls one token early (NumPy's, as a
    GPU tier's prepare computes nothing)."""
    def later(x):
        return np.concatenate([np.zeros_like(x[:, :1]), x[:, :-1]], axis=1)

    *tokens, h0 = operands
    return (*map(later, tokens), h0)


REGIMES = ("mild", "slow", "steep", "decay")
"""Each draw's log decays a token (`draw`): Gated DeltaNet's (`-softplus(N(0, 1) - 1)`, as
tests/test_recurrence_mosaic.py draws them), a memory kept across chunks (`-U(0, 0.01)`), one forgotten within
a few tokens (`-U(1, 3)`), and a decay alone (-0.4 a token and no write, `beta = 0`), whose fp32 cumulative
sums within a chunk drift 1.5e-5 from the exact ones by its end (row 2066's defect's), where the decay's
enclosure is 7e-7 of it wide."""


FLOOR = -5.0
"""The least log decay a token the draws give a decay a key dimension (Kimi delta attention's lower
bound)."""


def draw(seed: int, regime: str, *, length: int = 192, heads: int = 1, width: int = 64,
         per_key: bool = False, dtype=None, steep: bool = False):
    """A call's operands `(q, k, v, g, beta, h0)` of one row of `length` tokens (chunks' boundaries among
    them at every chunk the template derives), in `dtype` (bf16 by default): unit queries and keys,
    normal values, the regime's log decays (`REGIMES`), a write gate in (0, 1), an initial memory; `per_key`,
    a decay a key dimension in (`FLOOR`, 0) instead (Kimi delta attention's bounded gate), and where `steep`,
    one key dimension of one token in each 64-token span at -2^26 beside them, its layer declaring no bound
    (`declared_bound`): the call clamps it (`mainloop.clamps`) or keeps its prefix compensated (row 12067)."""
    import jax.numpy as jnp

    rng = np.random.default_rng([2084, 3, seed, REGIMES.index(regime)])

    def unit(shape):
        x = rng.normal(size=shape)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    q, k = unit((1, length, 1, width)), unit((1, length, 1, width))
    v = rng.normal(size=(1, length, heads, width))
    shape = (1, length, heads)
    assert per_key or not steep, "a steep column is a decay a key dimension's"
    g = {"mild": lambda: -np.log1p(np.exp(rng.normal(size=shape) - 1.0)),
         "slow": lambda: -0.01 * rng.uniform(size=shape), "steep": lambda: -rng.uniform(1, 3, shape),
         "decay": lambda: np.full(shape, -0.4)}[regime]()
    if per_key:
        g = FLOOR / (1 + np.exp(1.0 - rng.normal(size=(*shape, width))))
    if steep:
        # One key dimension of one token in each 64-token span, the mild ones after it in its chunk.
        for start in range(0, length, 64):
            g[0, start + int(rng.integers(2, 48)), :, int(rng.integers(width))] = -2.0 ** 26
    beta = 0.0 if regime == "decay" else 1 / (1 + np.exp(-rng.normal(size=shape)))
    h0 = 0.3 * rng.normal(size=(1, heads, width, width))
    dtype = jnp.bfloat16 if dtype is None else dtype
    # NumPy's (ml_dtypes' 16-bit types), as a site's draws are: a GPU tier's prepare computes on no device,
    # not even their placement (row 8497).
    return (np.asarray(q, dtype), np.asarray(k, dtype), np.asarray(v, dtype), np.asarray(g, np.float32),
            np.asarray(np.broadcast_to(beta, shape), dtype), np.asarray(h0, np.float32))


def shifted_refusals(operands: tuple, lane: Lane) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """An off-by-one chunk boundary (`refusals`): the call run on its tokens one later (`shifted`), each
    record held to the step on the call's own chunks' operands."""
    faulty = recorded(*shifted(operands))
    return refusals(faulty, dataclasses.replace(faulty, **hosted(operands)), lane)


def shared_decay_refusals(operands: tuple, lane: Lane) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A decay a key dimension dropped for its head's mean (a kernel that reads one decay a head,
    `refusals`): the call run on the mean of each token's decays over its key dimensions, each record held
    to the step on the call's own per-key decays (NumPy's, as a GPU tier's prepare computes nothing)."""
    q, k, v, g, beta, h0 = operands
    shared = np.broadcast_to(np.mean(g, -1, keepdims=True, dtype=np.float32), g.shape).copy()
    faulty = recorded(q, k, v, shared, beta, h0)
    return refusals(faulty, dataclasses.replace(faulty, **hosted(operands)), lane)


def cumsum_refusals(operands: tuple, lane: Lane) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The decay from a difference of rounded cumulative sums (`refusals`, `rounded_cumsums`): the call run on
    those log decays, each record held to the step on its own."""
    q, k, v, g, beta, h0 = operands
    chunk = recorded(*operands, carried=False).chunk
    faulty = recorded(q, k, v, np.asarray(rounded_cumsums(g, chunk)), beta, h0)
    return refusals(faulty, dataclasses.replace(faulty, g=hosted(operands)["g"]), lane)


def _identity_before(operands: tuple, first: int) -> tuple:
    """A call's operands `(q, k, v, g, beta)` with every token before `first` the identity (no decay, key,
    value or write), at the call's own shape, in NumPy: its walk up to `first` leaves the memory it enters as
    it was, bit for bit (`S 1 + 0`, as `_through`'s past its last), so a call from `first` on runs the program
    the whole call runs (a tail of its own shape, or a packed call's documents, were two programs more each,
    their forwards 5 to 7 s each of a GPU tier's sm90 prepare)."""
    before = np.arange(np.shape(operands[0])[1]) < first
    return tuple(np.where(before.reshape(1, -1, *([1] * (np.ndim(x) - 2))), np.zeros_like(x), x)
                 for x in operands[:5])


def handed_refusals(operands: tuple, truth: Run, at: int, lane: Lane) -> tuple[np.ndarray, np.ndarray]:
    """A state rounded to bf16 where fp32 is held: the call from chunk `at` on (`_identity_before`), from the
    fp32 memory `truth`'s chunks before it leave rounded to bf16, its chunks' leaving memories from `at` on
    held to the step from the memory unrounded (`refusals`)."""
    import ml_dtypes as dtypes

    carry = truth.carries[at]
    handed = np.asarray(np.asarray(carry, np.float32).astype(dtypes.bfloat16), np.float32)
    tail = recorded(*_identity_before(operands, at * truth.chunk), handed[None])
    claimed = dataclasses.replace(tail, carries=np.concatenate([tail.carries[:at], carry[None],
                                                                tail.carries[at + 1:]]))
    held, apart = refusals(tail, claimed, lane)["leaving"]
    return held[at:], apart[at:]


def dropped_refusals(operands: tuple, truth: Run, at: int, lane: Lane) -> tuple[np.ndarray, np.ndarray]:
    """A dropped carry: chunk `at` entering the zero memory a new document starts from (the call from the zero
    memory, its tokens before chunk `at` the identity, `_identity_before`), its stored entering memory held to
    the memory the step before it leaves, rounded as stored; the fault's interval is that zero."""
    faulty = recorded(*_identity_before(operands, at * truth.chunk), np.zeros_like(operands[5]),
                      carried=False)
    leaving = enclosed(truth, lane)["leaving"]
    stored = stored_memory(Iv(leaving.lo[at - 1], leaving.hi[at - 1]), lane, truth.limbs)
    return within(faulty.h[at], stored), separated(stored, point(np.zeros_like(stored.lo)))


def assert_refusals(found: dict, shares: dict) -> None:
    """A fault's refusals by record (`refusals`): no record held where its intervals separate, and those more
    than `shares[record]` of each record where the fault is claimed to land
    (`native_certificates.assert_refused`)."""
    from native_certificates import assert_refused

    for name, (held, apart) in found.items():
        assert not np.any(held & apart), name
    for name, share in shares.items():
        assert_refused(*found[name], share)


DROPPED_SHARE = 0.95
"""The least share of the memory the first chunk leaves at which a dropped carry is refused (99.99% natively
on an A100 and an H100)."""
HANDED_SHARE = 0.6
"""The least share of the fp32 memory the second chunk leaves at which its entering memory rounded to bf16,
where fp32 is held, is refused (74% natively)."""
CUMSUM_SHARES = {"leaving": 0.5}
"""The least share of each chunk's leaving fp32 memory at which decays from a difference of fp32 cumulative
sums (row 2066's defect) are refused (75% natively; the 16-bit records' grid hides it)."""
SHIFTED_SHARES = {"w": 0.95, "c": 0.95, "o": 0.95}
"""The least shares of the weighted keys, corrected values and outputs at which each chunk's boundary a
token early is refused (99.9% natively)."""


def assert_carry_faults_refused(lane: Lane, heads: int | None = None) -> None:
    """A memory kept across chunks (`REGIMES`' 'slow'): the second chunk entering the zero memory a new
    document starts from, refused at `DROPPED_SHARE` of the memory the first chunk leaves; and the second
    chunk run from that memory rounded to bf16 where fp32 is held, at `HANDED_SHARE` of the fp32 memory it
    leaves."""
    from native_certificates import assert_refused

    operands = draw(1, "slow", length=128, **({} if heads is None else {"heads": heads}))
    truth = recorded(*operands)
    # Every run recorded before any is judged: a GPU tier's prepare gives each zeros (`launched`), which a
    # judgement refuses, and a run after it would go unprepared.
    dropped, handed = dropped_refusals(operands, truth, 1, lane), handed_refusals(operands, truth, 1, lane)
    assert_refused(*dropped, DROPPED_SHARE)
    assert_refused(*handed, HANDED_SHARE)


def assert_step_faults_refused(lane: Lane, heads: int | None = None) -> None:
    """Decays from a difference of fp32 cumulative sums in a decay alone, refused at `CUMSUM_SHARES`; and each
    chunk's boundary a token early, at `SHIFTED_SHARES`; no record held where its intervals separate."""
    import tier_wire

    sized = {} if heads is None else {"heads": heads}
    cumsum = cumsum_refusals(draw(1, "decay", length=128, **sized), lane)
    shifted = shifted_refusals(draw(1, "mild", length=128, **sized), lane)
    # Every run recorded: a GPU tier's prepare gives each zeros, which judge nothing (row 7882).
    if tier_wire.preparing():
        return
    assert_refusals(cumsum, CUMSUM_SHARES)
    assert_refusals(shifted, SHIFTED_SHARES)


KEY_DECAY_SHARES = {"leaving": 0.5}
"""The least share of each chunk's leaving fp32 memory at which a decay a key dimension read as its head's
mean is refused."""


def assert_key_decays_witnessed(lane: Lane, heads: int = 1, width: int = 64) -> None:
    """The step witness under a decay a key dimension (Kimi delta attention's, `key_enclosures`' pairs): a
    bf16 call of three chunks, every record inside its step's enclosure, and a kernel reading each token's
    mean decay for all its keys refused (`shared_decay_refusals`, `KEY_DECAY_SHARES`). At `width` 128 its
    prefix a running sum down each column (`intra._running`), at 64 the doubling scan."""
    operands = draw(0, "mild", heads=heads, per_key=True, width=width)
    held, shared = witness(recorded(*operands), lane), shared_decay_refusals(operands, lane)
    for name in RECORDS:
        assert np.all(held[name]), (name, np.mean(held[name]))
    assert_refusals(shared, KEY_DECAY_SHARES)


def assert_clamped_key_decays_witnessed(lane: Lane, dtype=None, part: str = "both") -> None:
    """The step witness under a decay a key dimension no bound declares (`declared_bound`), a call of three
    chunks with a steep column (`draw`'s `steep`: one key dimension of one token a chunk at -2^26, mild ones
    beside and after it): every record of its forward inside its step's enclosure, and of a 16-bit call's
    fast backward, which the template trains (`recorded_key_backward`'s), its log decays' gradient judged
    apart: zero at each steep entry, past the clamp, and finite everywhere. A 16-bit call's (`dtype` None,
    bf16) prefix its rounded sum of its decays clamped (`Lane.clamped`); an fp32 call's the compensated pair
    (row 12067). `part` holds the forward's records, the 16-bit call's backward, or both (a case each:
    together a 16-bit call took 133 s, row 12636)."""
    if part not in ("forward", "backward", "both"):
        raise ValueError(f"part is 'forward', 'backward' or 'both', not {part!r}")
    operands = draw(0, "mild", per_key=True, dtype=dtype, steep=True)
    run = recorded(*operands)
    if part != "backward":
        held = witness(run, lane)
        for name in RECORDS:
            assert np.all(held[name]), (name, np.mean(held[name]))
    if dtype is not None or part == "forward":
        return
    assert run.trained, "the template trains a 16-bit call with a steep column"
    back = recorded_key_backward(operands, run=run)
    for name, inside in key_back_witnessed(back, lane).items():
        assert np.all(inside), (name, np.mean(inside))
    # Zero at each steep entry alone: its token's mild columns keep their terms (a mask broadcast over the
    # token zeroed them), which test_kda's steep cell holds against the float64 recurrence (check 1).
    dg, steep = back.grads[3], operands[3] < mainloop.DECAY_FLOOR
    beside = np.any(steep, axis=-1, keepdims=True) & ~steep
    assert np.all(np.isfinite(dg)) and np.all(dg[steep] == 0), (np.sum(~np.isfinite(dg)), dg[steep])
    assert np.all(dg[beside] != 0), np.mean(dg[beside] == 0)


UNGATED_SHARES = {"leaving": 0.5}
"""The least share of each chunk's leaving fp32 memory at which a write gate on the keys' side read as one is
refused."""


SWAPPED_SHARE = 0.9
"""The least share of a limbed call's leading limbs (`Run.read`) refused where its launches read the trailing
limb in its place: at most half a bf16 step of the leading one, outside the fp32 memory's bf16 cell but where
that memory is near zero."""


KEYS_GATED_LENGTH = 768
"""The tokens of a keys-gated call the witness draws: six chunks at the longest chunk its price derives
(`template.chunk_of`: 128 where the most shared memory is), more at a shorter one. At three, a decay's sum
read in both limbs was refused at 88.5% of 192 sums (`BOTH_LIMBS_SHARE`'s 90%), too few to state it."""


def assert_keys_gated_witnessed(lane: Lane, heads: int = 1) -> None:
    """The step witness where the write gate takes the keys' side (`keys_gated_enclosures`, Mamba2's SSD under
    the fast forms): a bf16 training call of three chunks or more without the delta rule
    (`KEYS_GATED_LENGTH`), its boundaries in limbs (`Run.limbed`), every record it keeps inside its step's
    enclosure; a kernel reading every token's write gate as one refused (`UNGATED_SHARES`), and one storing
    its memories' limbs swapped, its output reading the trailing limb, refused (`SWAPPED_SHARE`)."""
    operands = draw(0, "mild", heads=heads, length=KEYS_GATED_LENGTH)
    q, k, v, g, beta, h0 = operands
    run, faulty = (recorded(q, k, v, g, gate, h0, delta=False) for gate in (beta, np.ones_like(beta)))
    assert run.limbed, "a bf16 training call whose keys take the gate passes its boundaries in limbs"
    held = witness(run, lane)
    ungated = refusals(faulty, dataclasses.replace(faulty, **hosted(operands)), lane)
    for name, inside in held.items():
        assert np.all(inside), (name, np.mean(inside))
    assert_refusals(ungated, UNGATED_SHARES)
    swapped = np.mean(~witness(dataclasses.replace(run, read=run.h - run.read), lane)["read"])
    assert swapped >= SWAPPED_SHARE, ("limbs swapped", swapped)


def assert_inference_witnessed(lane: Lane, heads: int = 1) -> None:
    """The step witness of a bf16 forward no gradient follows, with the delta rule and without it (its keys
    taking the write gate), at its own tiles (`Tiles.forward`): its states then output launches, no walk
    forming the output in one (rows 5668, 7877), every record inside its step's enclosure (`recorded`'s
    `inference`)."""
    import tier_wire

    operands = draw(0, "mild", heads=heads)
    runs = (recorded(*operands, inference=True), recorded(*operands, delta=False, inference=True))
    # Both runs recorded: a GPU tier's prepare gives each zeros, which judge nothing (row 7882).
    if tier_wire.preparing():
        return
    for run in runs:
        for name, inside in witness(run, lane).items():
            assert np.all(inside), (name, float(np.mean(inside)))


PARTS_SHARES = {"h": 0.9, "c": 0.9, "o": 0.8}
"""The least share of each record at which an fp32 call whose values are held in parts, run at bf16 instead,
is refused: its stored memories and corrected values (99% of them over two draws, interpreted at 5dd8e1788)
and its outputs (89%); the fp32 memory it leaves carries the call's own rounding as much (41-44%)."""


def assert_parts_witnessed(lane: Lane, heads: int = 1) -> None:
    """The step witness where the launches hold the values they pass in parts (`Lane.held`): an fp32 call of
    three chunks with the delta rule and without it (two parts under the fast forms), and a bf16 call without
    it unrounded (Lightning's, the accurate forms' SSD: its values in three parts), every record each keeps
    inside its step's enclosure; and the fp32 call run in bf16 refused against the fp32 call's enclosures."""
    import jax.numpy as jnp

    wide = draw(0, "mild", heads=heads, dtype=jnp.float32)
    runs = (recorded(*wide), recorded(*wide, delta=False),
            recorded(*draw(0, "mild", heads=heads), delta=False, rounded=False))
    q, k, v, g, beta, h0 = wide
    narrow = recorded(*(x.astype(jnp.bfloat16) for x in (q, k, v)), g, beta.astype(jnp.bfloat16), h0)
    claimed = runs[0]
    held = {"write": claimed.write, "held": claimed.held, "given": claimed.given, "wide": True,
            "pairing": claimed.pairing, "tf32": claimed.tf32}
    as_claimed = dataclasses.replace(narrow, **hosted(wide, given=claimed.given), **held)
    for run in runs:
        inside = witness(run, lane)
        for name in WRITES[run.write]:
            assert np.all(inside[name]), (run.write, run.held, name, np.mean(inside[name]))
    assert_refusals(refusals(narrow, as_claimed, lane), PARTS_SHARES)


class BackStep(NamedTuple):
    """One chunk and value head of a training call's fast backward under the delta rule
    (`mainloop_backward.kept_backward`), its inputs as the launches read them (float64, one value head's):
    the forward's `q`, `k`, `v`, `g`, `beta` and the records the forward kept (the inverse `a`, the weighted
    keys `w`, the corrected values `c` and the memory the chunk entered `h`), the output's gradient `do`, and
    the gradient of the memory the chunk leaves, `grad` (an interval: the next chunk's stored record, or the
    final memory's gradient as given)."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    a: np.ndarray
    w: np.ndarray
    c: np.ndarray
    h: np.ndarray
    do: np.ndarray
    grad: Iv
    dh: np.ndarray
    """The gradient of the memory the chunk leaves as stored (`Kept.dh`), which the query/key launch reads."""
    local: np.ndarray | None
    dv: np.ndarray
    ds: np.ndarray
    dw: np.ndarray
    limbs: int
    """The parts its memory and its gradient are stored in (`Run.limbs`), which the query/key launch reads."""


BACK_RECORDS = ("local", "dv", "entering", "ds", "dq", "dk", "dw", "d_l", "values", "keys")
"""The records the delta rule's fast backward keeps, each a launch's (`Kept`): `_local_back`'s `local`,
`_reverse`'s `dv` and the gradient of the memory each chunk enters (`entering`), `_scores_back`'s `ds`,
`_query_key`'s `dq`, `dk`, `dw`, `_system_back`'s `d_l`, `_values_back`'s `values` and `_keys_back`'s
`keys`."""


def tr(iv: Iv) -> Iv:
    """`iv` transposed."""
    return Iv(iv.lo.T, iv.hi.T)


def back_enclosures(step: BackStep, scale: float, lane: Lane, *, write: str = "delta") -> dict[str, Iv]:
    """Each launch's records of a chunk of a fast backward (fla's DAG, its rounding:
    `mainloop_backward.gradients`), from the inputs it reads (`BackStep`), each register operand staged as
    the call holds it (`staged`), each sum of products a `dot`'s over its operands' parts (the operands and
    the output's gradient `Lane.given`'s, every stored record and staged value `Lane.held`'s):

    - `local`: `A^T do`, `A[t, s] = scale (q_t . k_s) exp2(E_t - E_s)` (`s <= t`), its transpose's product
      `k q^T` decayed and scaled in fp32 and staged (`algebra.local_gradient`);
    - `dv`: `du = (k grad) exp2(E_last - E) + local` (`algebra.reverse_carried`), `grad` staged; without the
      delta rule (the write gate on the keys' side, `write` "keys", the SSD's, or the values', "values"), the
      walk's gate on it, `du beta` fp32 (`algebra.gated_values_back`), stored once in the operands' form
      (`mainloop_backward._local_values`, `back_witnessed`);
    - `entering`: `grad exp2(E_last) + scale q^T (do exp2(E)) - w^T du`, the memory's gradient into the
      chunk (no `w^T du` without the delta rule);
    - `ds`: `do c^T` (by each value column's write gate where the keys take it) decayed, causal and scaled
      (`algebra.scores_gradient`);
    - `dq`, `dk`, `dw`: `scale (do h^T) exp2(E) + ds k`, `(c grad^T) exp2(E_last - E) (beta) + ds^T q`,
      `-du h^T` (`algebra.memory_gradients`, the memory and its gradient in their stored parts,
      `BackStep.limbs`; no `dw` without the delta rule);
    - the delta rule's `d_l`: `-(X^T tril(dX, -1) X^T)` decayed, `dX = dw (k beta exp2 E)^T + du (v beta)^T`,
      `X = I + a` (`algebra.system_gradient`); `values`: `(X^T du) beta` (`algebra.values_gradient`); and
      `keys`: `(X^T dw) exp2(E) beta + (d_l k) beta + (beta d_l)^T k` (`algebra.keys_gradient`)."""
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    raised, gated, pairs = exponents.raised(lane), exponents.gated(lane), exponents.pairs(lane)
    given, held = lane.given, lane.held
    factor = point(np.float32(scale))
    size = np.shape(step.q)[0]
    zeros = point(np.zeros((size, size)))
    rows = Iv(raised.lo[:, None], raised.hi[:, None])
    ranged = Iv(gated.lo[:, None], gated.hi[:, None])
    q, k, v, do = point(step.q), point(step.k), point(step.v), point(step.do)
    beta = np.asarray(step.beta)[:, None]
    keyed_gate = write == "keys"
    # The corrected values: as given where the keys take the gate, else a stored record.
    values_parts = given if keyed_gate else held
    lag = _lags(size)

    transposed = fp32(mul(blocked(k, tr(q), lane, parts=(given, given)), tr(pairs)), lane)
    scores = staged(where(lag.T >= 0, fp32(mul(transposed, factor), lane), zeros), lane)
    local = dot(scores, do, lane, parts=(held, given))
    # The local part as stored where the walk adds it, else as the launch forming the whole holds it
    # (`mainloop.Call.walks_values`).
    du = fp32(add(fp32(mul(blocked(k, staged(step.grad, lane), lane, parts=(given, held)), ranged), lane),
                  local if step.local is None else point(step.local)), lane)
    dv = du if write == "delta" else fp32(mul(du, point(beta)), lane)
    kept = Iv(np.full(step.grad.lo.shape, raised.lo[-1]), np.full(step.grad.lo.shape, raised.hi[-1]))
    # The decayed output gradient fp32 in two bf16 parts against the queries (fla's split product,
    # `mainloop_backward._reverse`): the parts' sum as two parts hold it (`staged`'s `two_parts_reach`).
    read = staged(fp32(mul(do, rows), lane), dataclasses.replace(lane, held=2))
    reads = dot(tr(q), read, lane, parts=(given, 2))
    entering = fp32(add(fused(mul(step.grad, kept), lane), fused(mul(reads, factor), lane)), lane)
    if write == "delta":
        entering = fp32(add(entering, neg(dot(tr(point(step.w)), point(step.dv), lane, parts=(held, held)))),
                        lane)
    ds = blocked(do, tr(point(step.c)), lane, parts=(given, values_parts))
    if keyed_gate:
        ds = fp32(mul(ds, point(beta.T)), lane)
    ds = fp32(mul(fp32(mul(ds, pairs), lane), factor), lane)
    # The delta rule's a value head's record, staged; without it summed over a key head's value heads in
    # fp32 first, then stored (`back_witnessed`).
    ds = where(lag >= 0, ds, zeros)
    if write == "delta":
        ds = staged(ds, lane)
    # The scores' gradient as `_query_key` reads it: the held form's under the delta rule, else the
    # operands' (`mainloop_backward._score_grads`).
    narrow, scored = point(step.ds), (held if write == "delta" else given)
    entered, limbs = tr(point(step.h)), step.limbs
    dq = fp32(add(fp32(mul(fp32(mul(blocked(do, entered, lane, parts=(given, limbs)), rows), lane), factor),
                       lane), dot(narrow, k, lane, parts=(scored, given))), lane)
    dk = fp32(mul(dot(point(step.c), tr(point(step.dh)), lane, parts=(values_parts, limbs)), ranged), lane)
    if keyed_gate:
        dk = fp32(mul(dk, point(beta)), lane)
    dk = fp32(add(dk, dot(tr(narrow), q, lane, parts=(scored, given))), lane)
    found = {**({} if step.local is None else {"local": local}), "dv": dv, "entering": entering, "ds": ds,
             "dq": dq, "dk": dk}
    if write != "delta":
        return found
    dw = neg(dot(point(step.dv), entered, lane, parts=(held, limbs)))
    lower_t = tr(point(step.a))
    weighting = fp32(mul(point(np.asarray(step.beta)), raised), lane)
    keyed = staged(fp32(mul(k, Iv(weighting.lo[:, None], weighting.hi[:, None])), lane), lane)
    valued = staged(fp32(mul(v, point(beta)), lane), lane)
    d_x = dot(point(step.dv), tr(valued), lane, parts=(held, held),
              into=dot(point(step.dw), tr(keyed), lane, parts=(held, held)))
    d_x = staged(where(lag > 0, d_x, zeros), lane)
    d_x = staged(fp32(add(d_x, dot(d_x, lower_t, lane, parts=(held, held))), lane), lane)
    d_x = fp32(add(d_x, dot(lower_t, d_x, lane, parts=(held, held))), lane)
    d_l = staged(where(lag > 0, neg(fp32(mul(d_x, pairs), lane)), zeros), lane)
    du_held = point(step.dv)
    values = fp32(add(du_held, dot(lower_t, staged(du_held, lane), lane, parts=(held, held))), lane)
    values = fp32(mul(values, point(beta)), lane)
    dw_held = point(step.dw)
    through = fp32(add(dw_held, dot(lower_t, staged(dw_held, lane), lane, parts=(held, held))), lane)
    through = fp32(mul(through, rows), lane)
    combined = fp32(add(through, dot(d_l, k, lane, parts=(held, given))), lane)
    weighted = staged(fp32(mul(d_l, point(beta)), lane), lane)
    keys = fp32(add(fp32(mul(combined, point(beta)), lane), dot(tr(weighted), k, lane, parts=(held, given))),
                lane)
    return {**found, "dw": dw, "d_l": d_l, "values": values, "keys": keys}


class BackRun(NamedTuple):
    """A training call's fast backward under the delta rule as its launches kept it (`recorded_backward`):
    its forward's run (`Run`), the output's and final memory's gradients `do` `[N, H, C, Dv]` and `dfinal`
    `[H, Dk, Dv]`, and each launch's records by name (`BACK_RECORDS`), `[N, H, ...]` float64 (the gradient
    of the memory each chunk leaves `dh`, `[N, H, Dk, Dv]`, beside them), with the dtype each is stored in,
    and the step's gradients of its operands `(q, k, v, g, beta, h0)` as the training step returns them."""

    run: Run
    do: np.ndarray
    dfinal: np.ndarray
    dh: np.ndarray
    dh0: np.ndarray
    records: dict
    dtypes: dict
    grads: tuple
    read: np.ndarray | None = None
    """`dh`'s leading part `[N, H, Dk, Dv]`, which its memory decay's sum reads (`traced`)."""
    trace: np.ndarray | None = None
    """`_query_key`'s memory decay's sum `[N, H, Dk]` (`Kept.memory`), each key row's `sum(S dS)` over its
    value columns, fp32."""

    @property
    def traced(self) -> bool:
        """Whether its memory decay's sum reads each memory in one bf16 part (`mainloop.Call.entered`), the
        sum the witness holds (`memory_trace`): a limbed call's leading limb, or a bf16 call's one part."""
        return (self.trace is not None and str(self.dtypes["entering"]) == "bfloat16"
                and (self.run.limbed or self.run.held == 1))

    def step(self, n: int, head: int, lane: Lane) -> BackStep:
        """Chunk `n` and value head `head`'s inputs, the gradient of the memory it leaves the final memory's
        as given for the last, else what the next chunk's stored record holds (`held_cell`)."""
        run, records = self.run, self.records
        last = n == run.chunks - 1
        stored = dataclasses.replace(lane, held=run.limbs)
        grad = point(self.dfinal[head]) if last else held_cell(self.dh[n, head], stored)
        # Where the keys take the gate, the corrected values are the values as given.
        corrected = run.step(n, head).v if run.write == "keys" else run.c[n, head]
        # Without the delta rule there are no weights' gradients, which nothing then reads.
        dw = records["dw"][n, head] if "dw" in records else np.zeros_like(run.w[n, head])
        forward = run.step(n, head)
        # The scores' gradient a key head's without the delta rule (`_chunked`): its first value head's
        # products read it, the rest none (`mainloop_backward._query_key`'s first step's alone).
        scores = records["ds"][n, head * records["ds"].shape[1] // run.heads]
        if records["ds"].shape[1] < run.heads and head % (run.heads // records["ds"].shape[1]):
            scores = np.zeros_like(scores)
        return BackStep(forward.q, forward.k, forward.v, forward.g, forward.beta, forward.a, forward.w,
                        corrected, forward.h, self.do[n, head], grad, self.dh[n, head],
                        records["local"][n, head] if "local" in records else None, records["dv"][n, head],
                        scores, dw, run.limbs)


def _captured_backward(operands: tuple, seed: int, *, delta: bool, extras=lambda prepared: (),
                       named: str = "", run: Run | None = None) -> tuple:
    """The fast backward of a call over one row (`draw`'s `operands`; under the `delta` rule, or without it
    the SSD's route's under the run's fast forms), run as a training step runs it (the route's VJP), and the
    same build's `mainloop_backward.kept_backward` at the forward's kept values (its recording's, `Run.kept`),
    checked to give the step's gradients bit for bit: its forward's run (`recorded`), the output and final
    memory gradients `seed` draws, the launches' outputs as stored (`Kept`, its prepared run left in the
    program) and `extras` of that prepared run, as the program returns them (`named` the program's name
    beside them). `run` is the forward's recording where taken already."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates.recurrence import mainloop, mainloop_backward

    q, k, v, _, _, h0 = operands
    dtype = jnp.result_type(q, k, v)
    run = recorded(*operands, delta=delta) if run is None else run
    rng = np.random.default_rng([2084, seed])
    do = np.asarray(rng.standard_normal(v.shape), dtype)
    dfinal = np.asarray(rng.standard_normal(h0.shape), np.float32)
    scale, rounded = run.scale, run.rounded
    interpret = generation.backend() != "gpu"
    route = witnessed_route(delta, scale=scale, rounded=rounded, decay_bound=declared_bound(operands[3]))

    # The cotangents are the programs' operands, not their constants: a seed's backward is the program
    # another seed's is, compiled once (`launched`'s label naming no seed; a claimed gradient's witness reads
    # seeds 0 and 1, each a program of its own before, 7 and 8 s of a GPU tier's sm90 prepare).
    with jax.default_matmul_precision(None), generation.chosen(gated_delta_rule="mosaic_gpu"):
        native, launches = launched(jax.jit(lambda *x: jax.vjp(route, *x[:6])[1](x[6:])),
                                    (*operands, do, dfinal),
                                    f"training backward, delta {delta}, rounded {rounded}")
        [(bound, tiles)] = [(observed.keyed, observed.config) for observed in launches
                            if isinstance(observed.op, template.Mosaic)]
        unit_pairs, decay_bound = bound.arguments.get("unit_pairs", False), bound.arguments.get("decay_bound")

        # The forward's kept values as its own run kept them (`Run.kept`), the program's operands: the
        # backward's program held its own forward again before, 5 to 9 s of each one's compile.
        forward_kept, tree = jax.tree.flatten(run.kept)

        def kept(*x):
            # Its family read from its operands, a family no identity states (`launched`'s statement).
            family = mainloop.issued(jnp.result_type(*x[:3]))[0]
            inverse, held = jax.tree.unflatten(tree, x[8:])
            grads, saved = mainloop_backward.kept_backward(*x[:8], tiles=tiles, scale=scale, rounded=rounded,
                                                           delta=delta, family=family, interpret=interpret,
                                                           inverse=inverse, kept=held, unit_pairs=unit_pairs,
                                                           decay_bound=decay_bound)
            # The prepared run stays inside the program; the witness reads its records from `Run`.
            return grads, saved._replace(run=None), extras(saved.run)

        label = f"kept backward{named}, delta {delta}, rounded {rounded}"
        grads, saved, extra = launched(jax.jit(kept), (*operands, do, dfinal, *forward_kept), label,
                                       records=False)
    for mine, theirs in zip(grads[:6], native, strict=True):
        assert np.array_equal(np.asarray(mine).view(np.uint8), np.asarray(theirs).view(np.uint8)), \
            "the certify build is the production program"
    return run, do, dfinal, saved, extra, tuple(np.asarray(x) for x in native)


def _back_run(run, do, dfinal, saved, named: dict, laid: int, dh: np.ndarray, grads: tuple) -> BackRun:
    """A captured backward's `BackRun` (`_captured_backward`): its `named` records (each its stored array and
    width) laid a chunk and value head at a time over its `laid` chunks, beside the gradient `dh`
    `[N, H, Dk, Dv]` of the memory each chunk leaves, each with the dtype it is stored in, and the step's
    `grads`."""
    import jax.numpy as jnp

    _, length, heads, value_width = do.shape
    key_width, chunks, chunk = dh.shape[-2], run.chunks, run.chunk
    dtypes = {name: jnp.dtype(x.dtype) for name, (x, _) in named.items()}
    dtypes["entering"] = jnp.dtype(saved.dh.dtype)
    hosted_do = _laid(np.asarray(do, np.float64)[0], laid_chunks(length, None, None, chunk), chunk)
    return BackRun(run, hosted_do.reshape(chunks, chunk, heads, value_width).transpose(0, 2, 1, 3),
                   np.asarray(dfinal, np.float64)[0], dh,
                   np.asarray(saved.dh0, np.float64).reshape(heads, key_width, value_width),
                   _chunked(named, laid, chunks, chunk), dtypes, grads)


def recorded_backward(operands: tuple, seed: int = 0, *, delta: bool = True,
                      run: Run | None = None) -> BackRun:
    """The fast backward of a call over one row as its launches kept it (`_captured_backward`, from the
    forward's recording `run` where taken already), each launch's outputs laid a chunk and value head at a
    time (their parts summed)."""
    run, do, dfinal, saved, _, grads = _captured_backward(operands, seed, delta=delta, run=run)
    _, _, heads, value_width = do.shape
    key_width, chunk = operands[1].shape[-1], run.chunk
    # The chunks the launches lay, of the memories' rows a part (`Run.limbs` of them stacked).
    laid = np.shape(saved.dh)[0] // (run.limbs * heads * key_width)
    # The local part a record of its own where the walk adds it (`mainloop.Call.walks_values`).
    named = {**({} if saved.local is None else {"local": (saved.local, value_width)}),
             "dv": (saved.dv, value_width), "ds": (saved.ds, chunk), "dq": (saved.dq, key_width),
             "dk": (saved.dk, key_width)}
    if delta:
        named |= {"dw": (saved.dw, key_width), "d_l": (saved.d_l, chunk),
                  "values": (saved.values, value_width), "keys": (saved.keys, key_width)}
    parts = np.asarray(saved.dh, np.float64).reshape(-1, laid, heads, key_width, value_width)[:, :run.chunks]
    # The memory decay's sum laid `[key blocks, H, chunk * block]` (`mainloop_backward._query_key`'s).
    blocks = np.shape(saved.memory)[0]
    trace = np.asarray(saved.memory, np.float64).reshape(blocks, heads, laid, -1).transpose(2, 1, 0, 3)
    return _back_run(run, do, dfinal, saved, named, laid, parts.sum(0), grads)._replace(
        read=parts[0], trace=trace.reshape(laid, heads, key_width)[:run.chunks])


def memory_trace(entered: np.ndarray, leaving: np.ndarray, lane: Lane, parts: int = 1) -> Iv:
    """The memory decay's sums `[..., Dk]` of chunks' memories `entered` and their gradients `leaving`,
    `[..., Dk, Dv]` each as `_query_key` reads them, in `parts` bf16 parts each (one, `BackRun.traced`): each
    key row's `sum(S dS)` over the value columns, each term exact, their sum within a product's bound of their
    count (`row_dot`, gamma_n at a truncating add's unit), which bounds every order the launch adds them in
    (its value blocks' products, their fp32 adds and its splits')."""
    return row_dot(point(entered), point(leaving), lane, parts=(parts, parts))


def back_witnessed(back: BackRun, lane: Lane) -> dict[str, np.ndarray]:
    """Whether each record of `back` lies within its launch's enclosure (`back_enclosures`), as stored (in
    its record's dtype): `[N, H, ...]` each, the gradient each chunk's memory enters with the record before
    it (the initial memory's, `dh0`, for the first), a limbed call's leading limb of it that gradient rounded
    once as its store saturates it (`entering_read`, `saturated`), the last chunk's the final memory's
    (`final`, `final_read`); and the memory decay's sum where the witness holds it (`BackRun.traced`,
    `memory_trace`), from the memories its launch reads."""
    run = back.run
    lane = dataclasses.replace(lane, held=run.held, given=run.given, wide=run.wide, pairing=run.pairing,
                               merged=run.merged, tf32=run.tf32, solve=run.solve, unit_pairs=run.unit_pairs,
                               anchored=run.anchored, rounded_prefix=run.rounded_prefix, clamped=run.clamped)

    def stored(iv: Iv, dtype, name: str) -> Iv:
        """An enclosure as its record is stored: fp32 as it is; a 16-bit record its one rounding, or where
        the call holds its values in parts (`Lane.held`), the parts' sum (`staged`); the queries' and keys'
        sums rounded once whatever the parts (`mainloop_backward._query_key_summed`; staged, a correctly
        rounded bf16 sum lay outside its unrounded three parts' enclosure, row 11849), and so without the
        delta rule the values' gradient, the walk's gated one finished in the operands' form
        (`mainloop_backward._local_values`), and the scores', a key head's in the operands' form
        (`mainloop_backward._score_grads`): as three parts, none of a values-gated call's values' gradient
        and 56% of its scores' lay inside (row 11873)."""
        if dtype == np.float32:
            return iv
        if name == "entering" and run.limbs != run.held:
            # A limbed call's memory gradients in its limbs (`Run.limbs`).
            return staged(iv, dataclasses.replace(lane, held=run.limbs))
        once = (run.held == 1 or name in ("dq", "dk")
                or (name in ("dv", "ds") and run.write != "delta"))
        return cast(iv, {"bfloat16": BFLOAT16, "float16": FLOAT16}[str(dtype)]) if once else staged(iv, lane)

    found: dict[str, list] = {}
    for n in range(run.chunks):
        steps = [back_enclosures(back.step(n, head, lane), run.scale, lane, write=run.write)
                 for head in range(run.heads)]
        for name in steps[0]:
            if name == "entering":
                for head in range(run.heads):
                    record = back.dh0[head] if n == 0 else back.dh[n - 1, head]
                    dtype = np.float32 if n == 0 else back.dtypes["entering"]
                    found.setdefault(name, []).append(within(record, stored(steps[head][name], dtype, name)))
                    if n and run.limbed:
                        found.setdefault("entering_read", []).append(
                            within(back.read[n - 1, head], saturated(steps[head][name], BFLOAT16)))
                continue
            # A key head's record the fp32 sum of its value heads', added in their order (`_chunked`).
            records = back.records[name]
            group = run.heads // records.shape[1]
            for owner in range(records.shape[1]):
                summed = steps[owner * group][name]
                for head in range(owner * group + 1, (owner + 1) * group):
                    summed = fp32(add(summed, steps[head][name]), lane)
                held = within(records[n, owner], stored(summed, back.dtypes[name], name))
                found.setdefault(name, []).append(held)
        if back.traced:
            found["memory"] = [*found.get("memory", []), *(
                within(back.trace[n, head], memory_trace(run.read[n, head], back.read[n, head], lane))
                for head in range(run.heads))]
    # The last chunk's memory gradient as `_reverse` stores it before its walk, the final memory's as given,
    # which `_query_key` reads: its parts' sum, and a limbed call's leading limb.
    final = [point(back.dfinal[head]) for head in range(run.heads)]
    found["final"] = [within(back.dh[-1, head], stored(final[head], back.dtypes["entering"], "entering"))
                      for head in range(run.heads)]
    if run.limbed:
        found["final_read"] = [within(back.read[-1, head], saturated(final[head], BFLOAT16))
                               for head in range(run.heads)]
    return {name: np.stack(held) for name, held in found.items()}


CARRIED_GRADIENT_SHARES = {"local": 0.9, "entering": 0.9}
"""The least share of the records reading the output's gradient at which a backward that read another
output's and final memory's gradients (another seed's) is refused: 99.9% of the local and memory gradients
interpreted at 1e3091f19. The records each launch forms from the claimed records alone (`dv` from the
claimed local gradient and memory's, its last chunk's alone from the final memory's) refuse only where
the given gradients enter them."""


class BackwardForm(NamedTuple):
    """A form of the fast backward the step witness takes: its draw's dtype (None its default, bf16), whether
    the delta rule holds, its rounding (None its route's) and its draw's tokens (None its default)."""

    dtype: type | None
    delta: bool
    rounded: bool | None = None
    length: int | None = None


BACKWARD_FORMS = {"bf16 under the delta rule": BackwardForm(None, delta=True),
                  "bf16, its keys gated": BackwardForm(None, delta=False, length=KEYS_GATED_LENGTH),
                  "bf16 under the accurate forms": BackwardForm(None, delta=False, rounded=False),
                  "fp32 under the delta rule": BackwardForm(np.float32, delta=True)}
"""The fast backward's forms the step witness takes (`assert_backward_form_witnessed`): a bf16 call of three
chunks under the delta rule and without it (the SSD's, its keys taking the gate), a bf16 call without it under
the accurate forms (its values held in three parts, its write gate on the values' side, its queries' and
keys' sums and its values' gradient stored once in bf16: rows 11849, 11873), and an fp32 call under the delta
rule (its values in parts)."""


UNTRAINED = {("sm80", "fp32 under the delta rule"), ("sm80", "bf16 under the accurate forms")}
"""The fast backward's forms (`BACKWARD_FORMS`) the template trains on no target of a generation
(`Mosaic.trains`), whose training step takes another kernel there: on an A100, an fp32 call's (its registers
264 to 328 a thread) and a bf16 call's under the accurate forms, its values in three parts (at 9827af608,
the witness's draw of two heads, which its native cells take). Every other form is trained wherever the
witness runs it and a declared one refused, so a form the template stops training fails its witness rather
than passing it unwitnessed, and a declared one it trains again fails until struck (row 13550)."""


def backward_form_held(lane: Lane, form: str, heads: int = 1) -> tuple[BackRun, dict] | None:
    """The fast backward's records in one of its forms (`BACKWARD_FORMS`) and whether each lies inside its
    step's enclosure (`back_witnessed`); None where the form is declared untrained on the target its
    launches run for (`UNTRAINED`, `template.Mosaic.launched`), whose call the template must then refuse to
    train (`Run.trained`), as it must train every other."""
    held = BACKWARD_FORMS[form]
    operands = draw(0, "mild", heads=heads, dtype=held.dtype, **({} if held.length is None
                                                                 else {"length": held.length}))
    run = recorded(*operands, delta=held.delta, rounded=held.rounded)
    target = template.Mosaic.launched().generation
    untrained = (target, form) in UNTRAINED
    assert run.trained != untrained, (f"the template trains {'a' if run.trained else 'no'} {form} call on "
                                      f"{target}, declared otherwise (UNTRAINED)")
    if untrained:
        return None
    back = recorded_backward(operands, delta=held.delta, run=run)
    return back, back_witnessed(back, lane)


DROPPED_GATE_SHARE = 0.9
"""The least share of a values-gated backward's values' gradient records refused where its walk dropped
their write gate (`dropped_gate_held`)."""


def dropped_gate_held(back: BackRun, lane: Lane) -> np.ndarray:
    """Whether each values' gradient record of a values-gated fast backward (`Run.write` 'values') whose walk
    dropped its write gate, `du` where it stores `du beta` (each row its record over its token's gate; a
    zero gate's row as it is), lies inside its step's enclosure (`back_witnessed`): the fault the witness of
    that gradient's gate refuses (row 12087)."""
    run = back.run
    gates = run.beta.reshape(run.chunks, run.chunk, run.heads).transpose(0, 2, 1)[..., None]
    held = back.records["dv"]
    # Stored as the gated record is, so the control's only fault is the dropped gate.
    dropped = np.where(gates != 0, held / np.where(gates != 0, gates, 1.0), held)
    dropped = np.asarray(np.asarray(dropped, back.dtypes["dv"]), np.float64)
    return back_witnessed(back._replace(records={**back.records, "dv": dropped}), lane)["dv"]


BOTH_LIMBS_SHARE = 0.9
"""The least share of a limbed call's memory decay's sums (`BackRun.trace`) refused wherever its launch read
both limbs of each memory: each term moved by up to half a bf16 step, the sum's bound a few fp32 steps."""


def both_limbs_apart(back: BackRun, lane: Lane) -> np.ndarray:
    """Where a limbed call's memory decay's sums (`Run.limbed`) read from both limbs of each memory and its
    gradient (`memory_trace` of their stored sums in two parts, the terms its issuer takes) are separated from
    those its leading limbs give (`back_witnessed`'s): there a launch reading both is refused, whatever order
    or tile it sums in (`native_certificates.separated`), `[N, H, Dk]`."""
    run = back.run
    return separated(memory_trace(run.read, back.read, lane), memory_trace(run.h, back.dh, lane, parts=2))


def assert_backward_held(held: tuple[BackRun, dict] | None, lane: Lane) -> None:
    """A form's fast backward (`backward_form_held`'s) witnessed: every record each launch keeps inside its
    step's enclosure (row 2084 (e)), where it gates the values a walk that dropped the gate refused
    (`dropped_gate_held`, `DROPPED_GATE_SHARE`), and where it passes its boundaries in limbs a decay's sum
    read in both refused (`both_limbs_apart`, `BOTH_LIMBS_SHARE`); none of a form declared untrained there
    (`UNTRAINED`)."""
    if held is None:
        return
    back, inside = held
    for name, found in inside.items():
        assert np.all(found), (back.run.write, back.run.held, name, np.mean(found))
    if back.run.write == "values":
        refused = np.mean(~dropped_gate_held(back, lane))
        assert refused >= DROPPED_GATE_SHARE, ("a dropped write gate", refused)
    if back.run.limbed:
        apart = np.mean(both_limbs_apart(back, lane))
        assert apart >= BOTH_LIMBS_SHARE, ("a decay's sum read in both limbs", apart)


def assert_backward_form_witnessed(lane: Lane, form: str, heads: int = 1) -> None:
    """The step witness of the fast backward (`back_enclosures`) in one of its forms, trained unless declared
    untrained on the target (`backward_form_held`, `assert_backward_held`)."""
    assert_backward_held(backward_form_held(lane, form, heads), lane)


def claimed_gradients_held(lane: Lane, heads: int = 1) -> dict:
    """Whether each record of a fast backward that read another output's and final memory's gradients
    (another seed's), claimed for those given, lies inside its step's enclosure (`back_witnessed`)."""
    operands = draw(0, "mild", heads=heads)
    # One forward recording read by both backwards (base's: recorded again, it took a quarter of the witness).
    run = recorded(*operands, delta=True)
    back = recorded_backward(operands, run=run)
    other = recorded_backward(operands, seed=1, run=run)
    return back_witnessed(back._replace(dh=other.dh, dh0=other.dh0, records=other.records, read=other.read,
                                        trace=other.trace), lane)


def assert_claimed_refused(held: dict) -> None:
    """Claimed gradients' records (`claimed_gradients_held`) refused at `CARRIED_GRADIENT_SHARES`."""
    for name, share in CARRIED_GRADIENT_SHARES.items():
        assert np.mean(~held[name]) >= share, (name, np.mean(~held[name]))


def assert_claimed_gradients_refused(lane: Lane, heads: int = 1) -> None:
    """A fast backward that read another output's and final memory's gradients (another seed's) refused by
    the step witness (`CARRIED_GRADIENT_SHARES`): its records, claimed for those given."""
    assert_claimed_refused(claimed_gradients_held(lane, heads))


def assert_backward_witnessed(lane: Lane, heads: int = 1) -> None:
    """The step witness of the fast backward in each of its forms (`assert_backward_form_witnessed`) and a
    backward that read another output's and final memory's gradients refused
    (`assert_claimed_gradients_refused`), every form recorded before any is judged, as a GPU tier's prepare
    reaches each run only so (`launched`)."""
    held = [backward_form_held(lane, form, heads) for form in BACKWARD_FORMS]
    claimed = claimed_gradients_held(lane, heads)
    for found in held:
        assert_backward_held(found, lane)
    assert_claimed_refused(claimed)


class KeyBackStep(NamedTuple):
    """One chunk and value head of a decay a key dimension's fast backward (`key_backward.gradients`), its
    inputs as the launches read them (float64, one value head's): the forward's `q`, `k`, `v`, `g` `[C, Dk]`,
    `beta`, its intra scores `scores` (stored, scaled and decayed), inverse `a` and weighted keys `w`, its
    gated keys `kg`
    (stored, `algebra.key_decayed_write`'s), its corrected values `c` and the memory the chunk entered `h`;
    the output's gradient `do` and the gradient of the memory the chunk leaves, `grad` (an interval) and
    `dh` (its record); and the records later launches read: `local`, `dv` (the reverse walk's), `d_scores`,
    `d_system` (the values launch's inverse part plus the memory launch's)."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    g: np.ndarray
    beta: np.ndarray
    scores: np.ndarray
    a: np.ndarray
    w: np.ndarray
    kg: np.ndarray
    c: np.ndarray
    h: np.ndarray
    do: np.ndarray
    grad: Iv
    dh: np.ndarray
    local: np.ndarray
    dv: np.ndarray
    d_scores: np.ndarray
    d_system: np.ndarray


def key_pairs_back(d_pairs: Iv, rows, k: np.ndarray, exponents: Exponents, lane: Lane) -> tuple:
    """`algebra.key_decayed_pairs_back`'s gradients through a chunk's pairs `P[i, j] = sum_k r_ik k_jk
    exp2(E_ik - E_jk)` (`key_pairs`'), given their gradient `d_pairs` `[C, C]` (as stored, scaled as they
    were): the rows' `sum_j dP_ij k_j exp2(E_i - E_j)` and the keys' `sum_i dP_ij r_i exp2(E_i - E_j)`, each
    `[C, Dk]` fp32. The launch factors each pair's decay at sub-chunk boundaries and sums the pieces in an
    order of its own, its products in two bf16 parts of the pairs' gradient (`_parted`); the enclosure is the
    exact sum within its terms' one native sum's bound (as `key_pairs`'), each term's decay `between`'s."""
    exact, bound = exponents.exact, exponents.bound
    decay = between(exact[:, None, :], bound[:, None, :], exact[None, :, :], bound[None, :, :], lane)
    lag = _lags(np.shape(k)[0])[:, :, None] >= 0
    decay = where(lag, decay, point(np.zeros(decay.lo.shape)))
    gradient = Iv(d_pairs.lo[:, :, None], d_pairs.hi[:, :, None])
    weighted = mul(gradient, decay)
    d_rows = mul(weighted, point(np.asarray(k)[None, :, :]))
    held = held_iv(rows)
    d_keys = mul(weighted, Iv(held.lo[:, None, :], held.hi[:, None, :]))

    def summed(terms: Iv, axis: int) -> Iv:
        each = np.maximum(np.abs(terms.lo), np.abs(terms.hi))
        magnitude, count = each.sum(axis), terms.lo.shape[axis]
        # Each term's product read the pairs' gradient in two bf16 parts: its reach (`two_parts_reach`, the
        # owner), its absolute term once a term (a unit key's decayed product scales a part's loss by at
        # most 1).
        slack = (allowance(magnitude, count, TRUNCATING["float32"], truncating_underflow(lane.flushes))
                 + two_parts_reach(each * (1 + 2.0 ** -7), lane).sum(axis))
        return outward(terms.lo.sum(axis) - slack, terms.hi.sum(axis) + slack)

    return summed(d_rows, 1), summed(d_keys, 0)


def key_back_enclosures(step: KeyBackStep, scale: float, lane: Lane) -> dict[str, Iv]:
    """Each launch's records of a chunk of a decay a key dimension's fast backward (fla_kda's DAG,
    `key_backward.gradients`), from the inputs it reads (`KeyBackStep`):

    - `_key_scores_back`: `d_scores = do c^T`, causal (`algebra.key_scores_back`), and `local = scores^T do`;
    - `_reverse`: `dv = kg grad + local` (`algebra.key_reverse_carried`, the gated keys' product taking no
      row's decay), and the memory entered's `grad exp2(E_last) + qg^T do - w^T dv`, `qg` the queries gated
      to the chunk's start and scaled, `do` as given;
    - `_key_memory_back` (`algebra.key_memory_block`): `dq_m = scale exp2(E) (do h^T)`, `dk_m = exp2(E_last -
      E) (c dh^T) + d(kg beta) exp2(E) beta`, `d(kg beta) = -(dw + L^T dw)`, `dw = dv h^T`;
    - `_key_values_back` (`algebra.key_values_back`): `values = beta (dv + L^T dv)`, and the keys' system's
      gradient `d_system = -(X^T tril(dA, -1) X^T)` (`algebra.key_system_back`), `X = I + L`, `dA = du (v
      beta)^T - dw (k exp2(E) beta)^T` (the memory launch's part, `key_memory_block`'s, beside the values');
    - `_key_pairs_back`: the pairs' transpose of the scores' gradient scaled (`key_pairs_back`) for `dq_p`,
      and of the system's for `dk_p`."""
    exponents = Exponents.of(step.g, rounded=lane.rounded_prefix, clamped=lane.clamped)
    raised = exponents.raised(lane)
    factor = point(np.float32(scale))
    size = np.shape(step.q)[0]
    zeros = point(np.zeros((size, size)))
    lag = _lags(size)
    q, do = point(step.q), point(step.do)
    beta = np.asarray(step.beta)[:, None]
    d_scores = where(lag >= 0, dot(do, tr(point(step.c)), lane), zeros)
    local = dot(tr(point(step.scores)), do, lane)
    dv = fp32(add(dot(point(step.kg), staged(step.grad, lane), lane), point(step.local)), lane)
    last = Iv(np.broadcast_to(raised.lo[-1][:, None], step.grad.lo.shape),
              np.broadcast_to(raised.hi[-1][:, None], step.grad.lo.shape))
    query_gated = staged(fp32(mul(fp32(mul(q, raised), lane), factor), lane), lane)
    entering = fp32(add(fused(mul(step.grad, last), lane), dot(tr(query_gated), do, lane)), lane)
    entering = fp32(add(entering, neg(dot(tr(point(step.w)), point(step.dv), lane))), lane)
    d_query = fp32(mul(fp32(mul(dot(do, tr(point(step.h)), lane), raised), lane), factor), lane)
    exact, bound = exponents.exact, exponents.bound
    spread = bound[-1][None, :] + bound + 2.0 ** -46 * (np.abs(exact[-1])[None, :] + np.abs(exact)) + FRACTION
    to_last = exp2(outward(exact[-1][None, :] - exact - spread, exact[-1][None, :] - exact + spread), lane)
    d_key = fp32(mul(dot(point(step.c), tr(point(step.dh)), lane), to_last), lane)
    d_weight = staged(dot(point(step.dv), tr(point(step.h)), lane), lane)
    lower_t = tr(point(step.a))
    d_gated = neg(fp32(add(d_weight, dot(lower_t, d_weight, lane)), lane))
    dk_memory = fp32(add(d_key, fp32(mul(fp32(mul(d_gated, raised), lane), point(beta)), lane)), lane)
    du = point(step.dv)
    values = fp32(mul(fp32(add(du, dot(lower_t, du, lane)), lane), point(beta)), lane)
    gated = staged(fp32(mul(fp32(mul(point(step.k), raised), lane), point(beta)), lane), lane)
    valued = staged(fp32(mul(point(step.v), point(beta)), lane), lane)
    d_a = fp32(add(neg(dot(d_weight, tr(gated), lane)), dot(du, tr(valued), lane)), lane)
    d_a = staged(where(lag > 0, d_a, zeros), lane)
    right = staged(fp32(add(d_a, dot(d_a, lower_t, lane)), lane), lane)
    d_system = where(lag > 0, neg(fp32(add(right, dot(lower_t, right, lane)), lane)), zeros)
    d_scores_scaled = fp32(mul(point(step.d_scores), factor), lane)
    dq_pairs, scored_keys = key_pairs_back(d_scores_scaled, step.q, step.k, exponents, lane)
    keyed_rows = fp32(mul(point(step.k), point(beta)), lane)
    d_keyed, system_keys = key_pairs_back(point(step.d_system), keyed_rows, step.k, exponents, lane)
    # The keys' gradient summed over both pairs (`algebra.key_decayed_pairs_back`'s 'keys').
    keys = fp32(add(scored_keys, system_keys), lane)
    dk_pairs = fp32(add(fp32(mul(d_keyed, point(beta)), lane), keys), lane)
    return {"d_scores": d_scores, "local": local, "dv": dv, "entering": entering, "dq_memory": d_query,
            "dk_memory": dk_memory, "values": values, "d_system": d_system, "dq_pairs": dq_pairs,
            "dk_pairs": dk_pairs}


KEY_BACK_RECORDS = ("d_scores", "local", "dv", "entering", "dq_memory", "dk_memory", "values", "d_system",
                    "dq_pairs", "dk_pairs")
"""The records a decay a key dimension's fast backward keeps (`key_backward.KeyKept`), one value head's."""


def recorded_key_backward(operands: tuple, seed: int = 0, *, run: Run | None = None) -> BackRun:
    """The fast backward of a call under the delta rule and a decay a key dimension over one row
    (`draw(..., per_key=True)`'s `operands`) as its launches kept it (`_captured_backward`,
    `key_backward.KeyKept`; `run` its forward's recording where taken already): its records and its
    forward's stored intra scores and gated keys, `[N, H, ...]` float64."""
    run, do, dfinal, saved, (scores, gated_keys), grads = _captured_backward(
        operands, seed, delta=True, extras=lambda prepared: (prepared.scores, prepared.keys),
        named=", its scores and gated keys", run=run)
    _, _, heads, value_width = do.shape
    key_width, chunk = operands[1].shape[-1], run.chunk
    laid = np.shape(saved.dh)[0] // (heads * key_width)
    named = {"d_scores": (saved.d_scores, chunk), "local": (saved.local, value_width),
             "dv": (saved.dv, value_width), "dq_memory": (saved.dq_memory, key_width),
             "dk_memory": (saved.dk_memory, key_width), "values": (saved.values, value_width),
             "d_system": (saved.d_system, chunk), "dq_pairs": (saved.dq_pairs, key_width),
             "dk_pairs": (saved.dk_pairs, key_width), "scores": (scores, chunk),
             "kg": (gated_keys, key_width)}
    dh = np.asarray(saved.dh, np.float64).reshape(laid, heads, key_width, value_width)
    return _back_run(run, do, dfinal, saved, named, laid, dh[:run.chunks], grads)


def key_back_witnessed(back: BackRun, lane: Lane) -> dict[str, np.ndarray]:
    """`back_witnessed` under a decay a key dimension (`key_back_enclosures`): whether each record lies
    within its launch's enclosure as stored."""
    run, records = back.run, back.records
    lane = dataclasses.replace(lane, rounded_prefix=run.rounded_prefix, clamped=run.clamped)

    def stored(iv: Iv, dtype) -> Iv:
        return iv if dtype == np.float32 else cast(iv, {"bfloat16": BFLOAT16, "float16": FLOAT16}[str(dtype)])

    found: dict[str, list] = {}
    for n in range(run.chunks):
        for head in range(run.heads):
            last = n == run.chunks - 1
            grad = point(back.dfinal[head]) if last else held_cell(back.dh[n, head], lane)
            forward = run.step(n, head)
            step = KeyBackStep(forward.q, forward.k, forward.v, forward.g, forward.beta,
                               records["scores"][n, head], forward.a, forward.w, records["kg"][n, head],
                               forward.c,
                               forward.h, back.do[n, head], grad, back.dh[n, head], records["local"][n, head],
                               records["dv"][n, head], records["d_scores"][n, head],
                               records["d_system"][n, head])
            enclosed_ = key_back_enclosures(step, run.scale, lane)
            # The pairs launch finishes the queries' and keys' gradients, the memory launch's record added to
            # its pairs' sum as it stores them (`key_backward._key_pairs_back`).
            for name, memory in (("dq_pairs", "dq_memory"), ("dk_pairs", "dk_memory")):
                enclosed_[name] = fp32(add(point(records[memory][n, head]), enclosed_[name]), lane)
            for name in KEY_BACK_RECORDS:
                if name == "entering":
                    record = back.dh0[head] if n == 0 else back.dh[n - 1, head]
                    dtype = np.float32 if n == 0 else back.dtypes["entering"]
                else:
                    record, dtype = records[name][n, head], back.dtypes[name]
                found.setdefault(name, []).append(within(record, stored(enclosed_[name], dtype)))
    return {name: np.stack(held) for name, held in found.items()}


def assert_key_backward_witnessed(lane: Lane, heads: int = 1) -> None:
    """The step witness of a decay a key dimension's fast backward (`key_back_enclosures`, Kimi delta
    attention's): a bf16 call of three chunks, every record each launch keeps inside its step's enclosure."""
    back = recorded_key_backward(draw(0, "mild", heads=heads, per_key=True))
    held = key_back_witnessed(back, lane)
    for name, inside in held.items():
        assert np.all(inside), (name, np.mean(inside))
