//! Exact `f64` summation: a Kulisch superaccumulator.
//!
//! Every finite `f64` is an integer multiple of `2^-1074` (the least subnormal) below `2^1024` in
//! magnitude: `±significand · 2^(shift - 1074)` with a 53-bit significand and `shift ≤ 2045`. The
//! exact sum of any of them is therefore an integer count of `2^-1074`, which [`ExactSum`] keeps in
//! [`SUM_LIMBS`] two's-complement 64-bit limbs and rounds once, to nearest with ties to even, when
//! it [finishes](ExactSum::finish).

/// The limbs of an [`ExactSum`]. A summand is below `2^2098` counts of `2^-1074`, so 34 limbs
/// (2176 bits, `±2^2175`) hold the exact sum of any `2^77` summands without wrapping: more than any
/// `usize` count of additions.
pub const SUM_LIMBS: usize = 34;

/// The bits of `+inf`.
const INFINITY_BITS: u64 = 0x7ff0_0000_0000_0000;

/// The bits of the quiet NaN a NaN sum finishes as.
pub const QUIET_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// An order-independent exact `f64` accumulator. The finite summands' exact sum is an integer
/// count of `2^-1074` in two's complement; [`finish`](Self::finish) rounds it once to nearest, ties
/// to even, overflowing to an infinity, an exact zero finishing as `+0.0`. A non-finite summand adds
/// in IEEE arithmetic beside it (`non_finite`, `0.0` until one arrives), and once there is one it is
/// the result: `+inf` and `-inf` make NaN, and NaN stays, finishing as the quiet NaN
/// [`QUIET_NAN_BITS`] whatever bits the platform's arithmetic gave it. The order of the summands
/// never changes the result, and for non-negative summands a subset never sums to more.
/// Allocation-free.
#[derive(Debug, Clone)]
pub struct ExactSum {
    limbs: [u64; SUM_LIMBS],
    non_finite: f64,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self {
            limbs: [0; SUM_LIMBS],
            non_finite: 0.0,
        }
    }
}

impl ExactSum {
    pub fn new() -> Self {
        Self::default()
    }

    /// Back to the empty sum.
    pub fn reset(&mut self) {
        self.limbs = [0; SUM_LIMBS];
        self.non_finite = 0.0;
    }

    /// Adds `x`: a finite one's exact count of `2^-1074` into the limbs, any other into
    /// `non_finite`.
    pub fn add(&mut self, x: f64) {
        if !x.is_finite() {
            self.non_finite += x;
            return;
        }
        let bits = x.to_bits();
        // A zero of either sign adds nothing (pricing adds every field of a sparse `Work`).
        if bits.is_multiple_of(1 << 63) {
            return;
        }
        let biased = (bits >> 52) % 0x800;
        let fraction = bits % (1 << 52);
        // `x = ±significand · 2^(shift - 1074)`; a subnormal's significand is its fraction.
        let (significand, shift) = if biased == 0 {
            (fraction, 0)
        } else {
            (fraction + (1 << 52), (biased - 1) as usize)
        };
        let limb = shift / 64;
        let offset = shift % 64;
        let low = significand << offset;
        let high = if offset == 0 {
            0
        } else {
            significand >> (64 - offset)
        };
        if bits >> 63 == 0 {
            self.add_at(limb, low, high);
        } else {
            self.subtract_at(limb, low, high);
        }
    }

    /// Adds `low + high · 2^64` at limb `limb` (`limb + 1 < SUM_LIMBS`), carrying up; a carry out
    /// of the top limb wraps, as two's complement does.
    fn add_at(&mut self, limb: usize, low: u64, high: u64) {
        let a = self.limbs[limb];
        let sum = a.wrapping_add(low);
        self.limbs[limb] = sum;
        let b = self.limbs[limb + 1];
        let next = b.wrapping_add(high);
        let carried = next.wrapping_add(u64::from(sum < a));
        self.limbs[limb + 1] = carried;
        // At most one of the two additions into limb `limb + 1` wraps (`high < 2^53`).
        let mut carry = u64::from(next < b) + u64::from(carried < next);
        let mut i = limb + 2;
        while carry != 0 && i < SUM_LIMBS {
            let v = self.limbs[i].wrapping_add(1);
            self.limbs[i] = v;
            carry = u64::from(v == 0);
            i += 1;
        }
    }

    /// Subtracts `low + high · 2^64` at limb `limb` (`limb + 1 < SUM_LIMBS`), borrowing up; a borrow
    /// out of the top limb wraps, as two's complement does.
    fn subtract_at(&mut self, limb: usize, low: u64, high: u64) {
        let a = self.limbs[limb];
        self.limbs[limb] = a.wrapping_sub(low);
        let borrowed = u64::from(a < low);
        let b = self.limbs[limb + 1];
        let next = b.wrapping_sub(high);
        self.limbs[limb + 1] = next.wrapping_sub(borrowed);
        // At most one of the two subtractions from limb `limb + 1` wraps (`high < 2^53`).
        let mut borrow = u64::from(b < high) + u64::from(next < borrowed);
        let mut i = limb + 2;
        while borrow != 0 && i < SUM_LIMBS {
            let v = self.limbs[i];
            self.limbs[i] = v.wrapping_sub(1);
            borrow = u64::from(v == 0);
            i += 1;
        }
    }

    /// The exact sum rounded once to nearest, ties to even: `±inf` from `2^1024` on (where a tie
    /// rounds to the even infinity), an exact zero as `+0.0`; `non_finite` once a summand was not
    /// finite, a NaN as the quiet NaN [`QUIET_NAN_BITS`].
    pub fn finish(&self) -> f64 {
        if !self.non_finite.is_finite() {
            if self.non_finite.is_nan() {
                return f64::from_bits(QUIET_NAN_BITS);
            }
            return self.non_finite;
        }
        let negative = self.limbs[SUM_LIMBS - 1] >> 63;
        let mut magnitude = self.limbs;
        if negative == 1 {
            negate(&mut magnitude);
        }
        let mut top = SUM_LIMBS;
        while top > 0 && magnitude[top - 1] == 0 {
            top -= 1;
        }
        if top == 0 {
            return 0.0;
        }
        let sign = negative << 63;
        // The magnitude's highest set bit: below bit 53 it is exact, its bits a subnormal's or
        // (from bit 52) the least normal binade's.
        let high_bit = 64 * (top - 1) + 63 - magnitude[top - 1].leading_zeros() as usize;
        if high_bit < 53 {
            return f64::from_bits(sign + magnitude[0]);
        }
        // 53 significant bits above `shift`, then the round bit and the sticky bits below it: the
        // value is `significand · 2^(shift - 1074)`, biased exponent `shift + 1`, and a significand
        // rounded up to `2^53` carries into the exponent field.
        let shift = high_bit - 52;
        let mut significand = bits_from(&magnitude, shift);
        if bit_at(&magnitude, shift - 1)
            && (significand % 2 == 1 || any_below(&magnitude, shift - 1))
        {
            significand += 1;
        }
        if shift >= 2046 {
            return f64::from_bits(sign + INFINITY_BITS);
        }
        f64::from_bits(sign + ((shift as u64) << 52) + significand)
    }
}

/// `limbs` negated, as two's complement.
fn negate(limbs: &mut [u64; SUM_LIMBS]) {
    let mut carry = 1u64;
    let mut i = 0;
    while i < SUM_LIMBS {
        let w = (u64::MAX - limbs[i]).wrapping_add(carry);
        if carry == 1 {
            carry = u64::from(w == 0);
        }
        limbs[i] = w;
        i += 1;
    }
}

/// The bits of `limbs` from bit `from` up, as many as a `u64` holds (`from < 64 · SUM_LIMBS`): the
/// two limbs' parts are disjoint, so their sum is their union.
fn bits_from(limbs: &[u64; SUM_LIMBS], from: usize) -> u64 {
    let limb = from / 64;
    let offset = from % 64;
    let low = limbs[limb] >> offset;
    if offset == 0 || limb + 1 == SUM_LIMBS {
        low
    } else {
        low + (limbs[limb + 1] << (64 - offset))
    }
}

/// Bit `at` of `limbs` (`at < 64 · SUM_LIMBS`).
fn bit_at(limbs: &[u64; SUM_LIMBS], at: usize) -> bool {
    (limbs[at / 64] >> (at % 64)) % 2 == 1
}

/// Whether any bit of `limbs` below bit `at` is set (`at < 64 · SUM_LIMBS`).
fn any_below(limbs: &[u64; SUM_LIMBS], at: usize) -> bool {
    let limb = at / 64;
    let mut i = 0;
    while i < limb && limbs[i] == 0 {
        i += 1;
    }
    i < limb || !limbs[limb].is_multiple_of(1u64 << (at % 64))
}

/// A recorder standing in for an accumulator in Kani harnesses about who feeds it: `limbs[0]`
/// counts the summands and `limbs[1..]` keep their bits in order, so a harness reads the summands
/// an accumulator was fed without the model checker reasoning about the sum; and a finish that
/// returns the value a harness chose for it (any value of any class), noting which accumulator it
/// finished, so a harness checks how the value reaches its output.
#[cfg(kani)]
impl ExactSum {
    pub fn kani_record(&mut self, x: f64) {
        let n = self.limbs[0] as usize;
        self.limbs[1 + n] = x.to_bits();
        self.limbs[0] += 1;
    }

    /// The recorder's count (`0`), then each summand's bits in order (`1..`).
    pub fn kani_recorded(&self, i: usize) -> u64 {
        self.limbs[i]
    }

    /// Sets the value finish `n` returns.
    pub fn kani_will_finish(n: usize, value: f64) {
        kani_finishes::BITS[n].store(value.to_bits(), core::sync::atomic::Ordering::Relaxed);
    }

    pub fn kani_finish_noted(&self) -> f64 {
        use core::sync::atomic::Ordering::Relaxed;
        let n = kani_finishes::COUNT.fetch_add(1, Relaxed);
        assert!(n < kani_finishes::NOTED);
        kani_finishes::FROM[n].store(self as *const Self as usize, Relaxed);
        f64::from_bits(kani_finishes::BITS[n].load(Relaxed))
    }

    /// How many finishes there were.
    pub fn kani_finishes() -> usize {
        kani_finishes::COUNT.load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Finish `n`'s accumulator address and the value it returned.
    pub fn kani_finished(n: usize) -> (usize, f64) {
        use core::sync::atomic::Ordering::Relaxed;
        (
            kani_finishes::FROM[n].load(Relaxed),
            f64::from_bits(kani_finishes::BITS[n].load(Relaxed)),
        )
    }
}

/// The values `kani_finish_noted` returns and the accumulators it finished, of the harnesses' at most
/// `NOTED` finishes.
#[cfg(kani)]
mod kani_finishes {
    use core::sync::atomic::{AtomicU64, AtomicUsize};

    pub const NOTED: usize = 2;
    pub static COUNT: AtomicUsize = AtomicUsize::new(0);
    pub static FROM: [AtomicUsize; NOTED] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    pub static BITS: [AtomicU64; NOTED] = [AtomicU64::new(0), AtomicU64::new(0)];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(values: &[f64]) -> f64 {
        let mut acc = ExactSum::new();
        for &v in values {
            acc.add(v);
        }
        acc.finish()
    }

    fn pow2(e: i32) -> f64 {
        f64::from_bits(((1023 + e) as u64) << 52)
    }

    #[test]
    fn sums_exactly_in_any_order_and_rounds_once_to_nearest_even() {
        // Cancellation across the whole range leaves the small terms exactly.
        let wide = [
            1e240, 1e200, 1e160, 1e120, 1e80, 1e40, 1.0, 1e-40, 1e-80, 1e-120, 1e-160, -1e240,
            -1e200, -1e160, -1e120, -1e80, -1e40,
        ];
        let mut reversed = wide;
        reversed.reverse();
        assert_eq!(sum(&wide), sum(&reversed));
        assert_eq!(sum(&wide), 1.0);
        // Past 2^1024 midway and back: no intermediate overflow.
        assert_eq!(sum(&[pow2(1023), pow2(1023), -pow2(1023)]), pow2(1023));
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 42.5]), 42.5);
        // Three halves of 2^-53 above 1: 1 + 1.5 ulp rounds to 1 + 2 ulp; one half ties to even 1.
        let half_ulp = pow2(-53);
        assert_eq!(sum(&[1.0, half_ulp, half_ulp, half_ulp]), 1.0 + 2.0 * pow2(-52));
        assert_eq!(sum(&[1.0, half_ulp]), 1.0);
        assert_eq!(sum(&[-1.0, -half_ulp]), -1.0);
        assert_eq!(sum(&[-1.0, -half_ulp, -half_ulp, -half_ulp]), -1.0 - 2.0 * pow2(-52));
    }

    #[test]
    fn overflows_to_infinity_at_the_tie_and_keeps_subnormals_exact() {
        // M + b + c sits below the overflow tie (2^1024 - 2^970) in every order; + 2^864 ties to
        // the even infinity, of either sign.
        let (p970, p917, p864) = (pow2(970), pow2(917), pow2(864));
        let (b, c) = (p970 - p917, p917 - p864);
        for order in [[f64::MAX, b, c], [b, c, f64::MAX], [c, f64::MAX, b]] {
            assert_eq!(sum(&order), f64::MAX);
            assert_eq!(sum(&[order[0], order[1], order[2], p864]), f64::INFINITY);
            let negated = order.map(|v| -v);
            assert_eq!(sum(&negated), -f64::MAX);
            assert_eq!(sum(&[negated[0], negated[1], negated[2], -p864]), f64::NEG_INFINITY);
        }
        // Subnormals: a million of the least one, and a residue across f64::MAX.
        let least = f64::from_bits(1);
        let mut acc = ExactSum::new();
        for _ in 0..1_000_000 {
            acc.add(least);
        }
        assert_eq!(acc.finish().to_bits(), 1_000_000);
        assert_eq!(sum(&[f64::MAX, least, -f64::MAX]).to_bits(), 1);
        // The subnormals' top doubled is the least normal, exactly; the first rounding is in the
        // binade of 2^-1021 (quantum 2^-1073), where half a quantum ties to the even significand.
        let half_least_normal = f64::from_bits(1 << 51);
        assert_eq!(sum(&[half_least_normal, half_least_normal]), pow2(-1022));
        assert_eq!(sum(&[pow2(-1021), least]), pow2(-1021));
        assert_eq!(sum(&[pow2(-1021), least, least, least]), pow2(-1021) + 4.0 * least);
        assert_eq!(sum(&[-pow2(-1021), -least]), -pow2(-1021));
        assert_eq!(sum(&[-pow2(-1021), -least, -least, -least]), -pow2(-1021) - 4.0 * least);
    }

    #[test]
    fn non_finite_summands_decide_and_zeros_finish_positive() {
        assert_eq!(sum(&[1.0, f64::INFINITY, -3.0]), f64::INFINITY);
        assert_eq!(sum(&[f64::NEG_INFINITY, f64::MAX, f64::MAX]), f64::NEG_INFINITY);
        assert_eq!(
            sum(&[f64::INFINITY, 2.0, f64::NEG_INFINITY]).to_bits(),
            QUIET_NAN_BITS
        );
        assert_eq!(sum(&[f64::NAN, f64::INFINITY]).to_bits(), QUIET_NAN_BITS);
        let signalling = f64::from_bits(0xfff4_0000_0000_0001);
        assert_eq!(sum(&[1.0, signalling]).to_bits(), QUIET_NAN_BITS);
        assert_eq!(sum(&[-0.0, -0.0]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[-2.5, 2.5]).to_bits(), 0.0f64.to_bits());
        let mut acc = ExactSum::new();
        acc.add(f64::NAN);
        acc.add(1.0);
        acc.reset();
        acc.add(1.0);
        assert_eq!(acc.finish(), 1.0);
    }
}
