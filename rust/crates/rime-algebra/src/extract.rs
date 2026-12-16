//! Native Rust DAG extraction (`greedy-dag` + exact multi-level DAG solver) over dense e-graphs.
//!
//! Replaces `dew.algebra.extract` Python loops and per-e-node `DagCostModel` callbacks with
//! zero-callback dense arena extraction priced directly by `rime-facts::Work` (`Fused`/`Walk`),
//! reusing `rime_canon::cert::tarjan_reachable` for SCC cycle detection.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_canon::cert::{GraphView, tarjan_reachable};
use rime_facts::work::{FusedSchedule, PricedTarget, WalkSchedule, Work};

/// Relative slack matching `extract.FEASIBLE` (1e-6) for lexicographic level bounds.
pub const FEASIBLE_SLACK: f64 = 1e-6;

/// Order-independent exact floating-point accumulator (Shewchuk 1997 `Grow-Expansion` with
/// exact round-to-nearest finalization matching Python `math.fsum`).
///
/// Stores up to 8 non-overlapping partials inline (one 64-byte cache line, zero heap allocation on
/// the common path) and spills arbitrarily many additional partials to `overflow` with zero static
/// cap. Guarantees that for any finite non-negative summands and any subset `A ⊆ B` summed in any
/// order, `finish(A) <= finish(B)` with **zero** summation-order ULP drift. Shared across
/// `ExtractGraph::price_chosen`, `RegionPriceSpec::sum_nodes_to_cost`, `ChunkPriceSpec`, and
/// `MilpSession` so solving, pruning, and reporting use one exact canonical accumulator.
#[derive(Debug, Clone)]
pub struct ExactSum {
    inline: [f64; 8],
    overflow: Vec<f64>,
    len: usize,
    /// Exact multiples of `2^1023` stripped via Sterbenz's Lemma so intermediate `TwoSum` never
    /// overflows `f64::MAX` for any finite input sequence.
    overflow_units: i64,
    non_finite: f64,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self {
            inline: [0.0; 8],
            overflow: Vec::new(),
            len: 0,
            overflow_units: 0,
            non_finite: 0.0,
        }
    }
}

impl ExactSum {
    const INLINE_CAP: usize = 8;
    const SPLIT_2P1023: f64 = f64::from_bits((1023u64 + 1023) << 52);
    const SPLIT_2P1022: f64 = f64::from_bits((1023u64 + 1022) << 52);
    const SPLIT_2P1021: f64 = f64::from_bits((1023u64 + 1021) << 52);
    const TINY_SCALE_CUTOFF: f64 = f64::from_bits((1023u64 - 963) << 52);
    const STICKY_SCALED: f64 = f64::from_bits((1023u64 - 1022) << 52);

    #[inline]
    fn strip_overflow(x: &mut f64, units: &mut i64) {
        if *x >= Self::SPLIT_2P1023 {
            // Exact by Sterbenz's Lemma (`2^1023 <= x < 2^1024`).
            *x -= Self::SPLIT_2P1023;
            *units = units.saturating_add(1);
        } else if *x <= -Self::SPLIT_2P1023 {
            *x += Self::SPLIT_2P1023;
            *units = units.saturating_sub(1);
        }
    }

    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-reserves overflow limb storage so repeated `reset()` + `add()` evaluations never
    /// allocate on the heap even for expansions exceeding `INLINE_CAP` limbs.
    #[inline]
    pub fn reserve_overflow(&mut self, cap: usize) {
        self.overflow.reserve(cap);
    }

    #[inline]
    fn get(&self, idx: usize) -> f64 {
        if idx < Self::INLINE_CAP {
            self.inline[idx]
        } else {
            self.overflow[idx - Self::INLINE_CAP]
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, val: f64) {
        if idx < Self::INLINE_CAP {
            self.inline[idx] = val;
        } else {
            self.overflow[idx - Self::INLINE_CAP] = val;
        }
    }

    #[inline]
    fn push(&mut self, val: f64) {
        if self.len < Self::INLINE_CAP {
            self.inline[self.len] = val;
        } else {
            self.overflow.push(val);
        }
        self.len += 1;
    }

    #[inline]
    fn truncate(&mut self, new_len: usize) {
        if new_len < self.len && self.len > Self::INLINE_CAP {
            self.overflow.truncate(new_len.saturating_sub(Self::INLINE_CAP));
        }
        self.len = new_len;
    }

    #[inline]
    pub fn reset(&mut self) {
        self.reset_bounded(usize::MAX);
    }

    #[inline]
    pub fn reset_bounded(&mut self, max_len: usize) {
        if max_len > Self::INLINE_CAP && self.len > Self::INLINE_CAP {
            self.overflow.clear();
        }
        self.len = 0;
        self.overflow_units = 0;
        self.non_finite = 0.0;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > Self::INLINE_CAP {
            self.overflow.clear();
        }
        self.len = 0;
        self.overflow_units = 0;
    }

    #[inline]
    pub fn add(&mut self, x: f64) {
        self.add_bounded(x, usize::MAX);
    }

    /// Adds `x` to the Shewchuk expansion given the caller's known upper bound `max_len >= self.len`
    /// prior to this call (e.g. loop iteration index `ci` after `reset`). When `max_len < INLINE_CAP`,
    /// the result is guaranteed to stay within `self.inline` with zero heap `overflow` access.
    #[inline]
    pub fn add_bounded(&mut self, x: f64, max_len: usize) {
        self.add_core_bounded::<true>(x, max_len);
    }

    #[inline]
    fn add_core_bounded<const STRIP: bool>(&mut self, mut x: f64, max_len: usize) {
        if x == 0.0 {
            return;
        }
        if !x.is_finite() {
            self.non_finite += x;
            if max_len > Self::INLINE_CAP {
                self.clear();
            } else {
                self.len = 0;
                self.overflow_units = 0;
            }
            return;
        }
        if self.non_finite != 0.0 || self.non_finite.is_nan() {
            return;
        }
        if STRIP {
            Self::strip_overflow(&mut x, &mut self.overflow_units);
            if x == 0.0 {
                return;
            }
        }
        let len = if self.len < max_len { self.len } else { max_len };
        if max_len == 0 || len == 0 {
            self.inline[0] = x;
            self.len = 1;
            return;
        }
        if max_len == 1 || len == 1 {
            let mut y = self.inline[0];
            if x.abs() < y.abs() {
                let tmp = x;
                x = y;
                y = tmp;
            }
            // Both `|x|, |y| < 2^1023`, so `|x + y| <= f64::MAX` is strictly finite.
            let mut hi = x + y;
            let lo = y - (hi - x);
            if STRIP {
                Self::strip_overflow(&mut hi, &mut self.overflow_units);
            }
            if lo != 0.0 && hi != 0.0 {
                self.inline[0] = lo;
                self.inline[1] = hi;
                self.len = 2;
            } else if hi != 0.0 {
                self.inline[0] = hi;
                self.len = 1;
            } else if lo != 0.0 {
                self.inline[0] = lo;
                self.len = 1;
            } else {
                self.len = 0;
            }
            return;
        }
        let mut write = 0usize;
        let inline_cap = if max_len < Self::INLINE_CAP {
            max_len
        } else {
            Self::INLINE_CAP
        };
        let inline_n = if len < inline_cap { len } else { inline_cap };
        let mut read = 0usize;
        while read < inline_cap && read < inline_n {
            let mut y = self.inline[read];
            if x.abs() < y.abs() {
                let tmp = x;
                x = y;
                y = tmp;
            }
            let mut hi = x + y;
            let lo = y - (hi - x);
            if STRIP {
                Self::strip_overflow(&mut hi, &mut self.overflow_units);
            }
            if lo != 0.0 {
                self.inline[write] = lo;
                write += 1;
            }
            x = hi;
            read += 1;
        }
        if max_len < Self::INLINE_CAP {
            if x != 0.0 {
                self.inline[write] = x;
                self.len = write + 1;
            } else {
                self.len = write;
            }
            return;
        }
        if len > Self::INLINE_CAP {
            let mut oidx = Self::INLINE_CAP;
            while oidx < len {
                let mut y = self.overflow[oidx - Self::INLINE_CAP];
                if x.abs() < y.abs() {
                    let tmp = x;
                    x = y;
                    y = tmp;
                }
                let mut hi = x + y;
                let lo = y - (hi - x);
                if STRIP {
                    Self::strip_overflow(&mut hi, &mut self.overflow_units);
                }
                if lo != 0.0 {
                    self.set(write, lo);
                    write += 1;
                }
                x = hi;
                oidx += 1;
            }
        }
        self.truncate(write);
        if x != 0.0 {
            self.push(x);
        }
    }

    #[inline]
    fn copy_prefix_into(&self, dst: &mut ExactSum, count: usize) {
        dst.reset();
        let inl = count.min(Self::INLINE_CAP);
        dst.inline[..inl].copy_from_slice(&self.inline[..inl]);
        if count > Self::INLINE_CAP {
            let extra = count - Self::INLINE_CAP;
            dst.overflow.extend_from_slice(&self.overflow[..extra]);
        }
        dst.len = count;
    }

    #[cold]
    fn finish_overflow_with_scratch(&self, scratch: &mut ExactSum) -> f64 {
        let units = self.overflow_units;
        if units >= 3 {
            return f64::INFINITY;
        }
        if units <= -3 {
            return f64::NEG_INFINITY;
        }
        let n = self.len;
        let top = if n > 0 { self.get(n - 1) } else { 0.0 };
        if units == 2 && top >= 0.0 {
            return f64::INFINITY;
        }
        if units == -2 && top <= 0.0 {
            return f64::NEG_INFINITY;
        }
        if (units == 1 && top < -Self::SPLIT_2P1022) || (units == -1 && top > Self::SPLIT_2P1022) {
            let rem_top = top + if units > 0 {
                Self::SPLIT_2P1023
            } else {
                -Self::SPLIT_2P1023
            };
            let rem_len = n.saturating_sub(1);
            self.copy_prefix_into(scratch, rem_len);
            scratch.add_core_bounded::<false>(rem_top, usize::MAX);
            return scratch.finish_shewchuk_core(usize::MAX);
        }
        let unit_scaled = (units as f64) * Self::SPLIT_2P1021;
        scratch.reset();
        let mut last_tiny = 0.0f64;
        for i in 0..n {
            let v = self.get(i);
            if v != 0.0 && v.abs() < Self::TINY_SCALE_CUTOFF {
                last_tiny = v;
            }
        }
        if last_tiny > 0.0 {
            scratch.push(Self::STICKY_SCALED);
        } else if last_tiny < 0.0 {
            scratch.push(-Self::STICKY_SCALED);
        }
        for i in 0..n {
            let v = self.get(i);
            if v.abs() >= Self::TINY_SCALE_CUTOFF {
                scratch.push(v * 0.25);
            }
        }
        scratch.add_core_bounded::<false>(unit_scaled, usize::MAX);
        let r = scratch.finish_shewchuk_core(usize::MAX);
        if r >= Self::SPLIT_2P1022 {
            f64::INFINITY
        } else if r <= -Self::SPLIT_2P1022 {
            f64::NEG_INFINITY
        } else {
            r * 4.0
        }
    }

    /// Non-recursive finalizer for `overflow_units != 0`. Keeps small `max_len <= 4` expansions
    /// strictly inline (zero `Vec` clone/grow) so bounded proofs stay heap-free and non-recursive.
    #[cold]
    fn finish_overflow_bounded(&self, max_len: usize) -> f64 {
        if max_len > 4 {
            let mut scratch = ExactSum::new();
            return self.finish_overflow_with_scratch(&mut scratch);
        }
        let units = self.overflow_units;
        if units >= 3 {
            return f64::INFINITY;
        }
        if units <= -3 {
            return f64::NEG_INFINITY;
        }
        let n = if self.len < max_len { self.len } else { max_len };
        let top = if n > 0 { self.inline[n - 1] } else { 0.0 };
        if units == 2 && top >= 0.0 {
            return f64::INFINITY;
        }
        if units == -2 && top <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // When `units == ±1` and the expansion opposes by `> 2^1022`, total magnitude is `< 2^1022`
        // (potentially down to subnormals): by Sterbenz's Lemma (`2^1022 < |top| < 2^1023`),
        // `top ± 2^1023` is exact in one `f64` add with zero rounding error and `< 2^1022`.
        if (units == 1 && top < -Self::SPLIT_2P1022) || (units == -1 && top > Self::SPLIT_2P1022) {
            let rem_top = top + if units > 0 {
                Self::SPLIT_2P1023
            } else {
                -Self::SPLIT_2P1023
            };
            let rem_len = n.saturating_sub(1);
            let mut folded = ExactSum {
                inline: self.inline,
                overflow: Vec::new(),
                len: rem_len,
                overflow_units: 0,
                non_finite: 0.0,
            };
            folded.add_core_bounded::<false>(rem_top, max_len.saturating_sub(1));
            return folded.finish_shewchuk_core(max_len);
        }
        // Otherwise exact total magnitude lies in `[2^1021, 2^1024)`: scale all limbs `>= 2^-963`
        // directly by `0.25` (exact and preserves Shewchuk non-overlapping order with ULP >= 2^-1017),
        // fold any smaller tail into a single non-overlapping sticky limb `±2^-1022` (sign of the
        // largest non-zero tiny limb), add `units * 2^1021` once, and round once to nearest-even.
        let unit_scaled = (units as f64) * Self::SPLIT_2P1021;
        let mut scaled = ExactSum::new();
        let mut last_tiny = 0.0f64;
        let mut i = 0usize;
        while i < max_len && i < n {
            let v = self.inline[i];
            if v != 0.0 && v.abs() < Self::TINY_SCALE_CUTOFF {
                last_tiny = v;
            }
            i += 1;
        }
        let mut w = 0usize;
        if last_tiny > 0.0 {
            scaled.inline[w] = Self::STICKY_SCALED;
            w += 1;
        } else if last_tiny < 0.0 {
            scaled.inline[w] = -Self::STICKY_SCALED;
            w += 1;
        }
        let mut j = 0usize;
        while j < max_len && j < n {
            let v = self.inline[j];
            if v.abs() >= Self::TINY_SCALE_CUTOFF {
                scaled.inline[w] = v * 0.25;
                w += 1;
            }
            j += 1;
        }
        scaled.len = w;
        // At most `n <= max_len` entries exist (either a tiny limb was replaced by one sticky
        // limb or no tiny limb existed), so `w <= max_len <= 4` holds unconditionally.
        scaled.add_core_bounded::<false>(unit_scaled, max_len);
        let r = scaled.finish_shewchuk_core(max_len + 1);
        if r >= Self::SPLIT_2P1022 {
            f64::INFINITY
        } else if r <= -Self::SPLIT_2P1022 {
            f64::NEG_INFINITY
        } else {
            r * 4.0
        }
    }

    #[inline]
    pub fn finish(&self) -> f64 {
        self.finish_bounded(usize::MAX)
    }

    /// Correctly rounds the Shewchuk expansion while reusing `scratch`'s backing buffer on the
    /// near-MAX overflow path (zero per-call heap allocations once `scratch` is warmed).
    #[inline]
    pub fn finish_with_scratch(&self, scratch: &mut ExactSum) -> f64 {
        if self.non_finite != 0.0 || self.non_finite.is_nan() {
            return self.non_finite;
        }
        if self.overflow_units != 0 {
            return self.finish_overflow_with_scratch(scratch);
        }
        self.finish_shewchuk_core(usize::MAX)
    }

    /// Correctly rounds the Shewchuk expansion given `max_len >= self.len`.
    #[inline]
    pub fn finish_bounded(&self, max_len: usize) -> f64 {
        if self.non_finite != 0.0 || self.non_finite.is_nan() {
            return self.non_finite;
        }
        if self.overflow_units != 0 {
            return self.finish_overflow_bounded(max_len);
        }
        self.finish_shewchuk_core(max_len)
    }

    #[inline]
    fn finish_shewchuk_core(&self, max_len: usize) -> f64 {
        let mut n = if self.len < max_len { self.len } else { max_len };
        if max_len == 0 || n == 0 {
            return 0.0;
        }
        if max_len == 1 || n == 1 {
            return self.inline[0];
        }
        if max_len <= Self::INLINE_CAP {
            let mut hi = self.inline[n - 1];
            n -= 1;
            let mut rem = max_len - 1;
            while rem > 0 && n > 0 {
                rem -= 1;
                let x = hi;
                let y = self.inline[n - 1];
                n -= 1;
                hi = x + y;
                let lo = y - (hi - x);
                if lo != 0.0 {
                    if n > 0 {
                        let next = self.inline[n - 1];
                        if (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0) {
                            let nudged = lo * 2.0;
                            let maybe = hi + nudged;
                            if nudged == maybe - hi {
                                hi = maybe;
                            }
                        }
                    }
                    break;
                }
            }
            return hi;
        }
        let mut hi = self.get(n - 1);
        n -= 1;
        let mut inline_rem = Self::INLINE_CAP;
        while n > 0 && (self.len > Self::INLINE_CAP || inline_rem > 0) {
            if inline_rem > 0 {
                inline_rem -= 1;
            }
            let x = hi;
            let y = self.get(n - 1);
            n -= 1;
            hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                if n > 0 {
                    let next = self.get(n - 1);
                    if (lo < 0.0 && next < 0.0) || (lo > 0.0 && next > 0.0) {
                        let nudged = lo * 2.0;
                        let maybe = hi + nudged;
                        if nudged == maybe - hi {
                            hi = maybe;
                        }
                    }
                }
                break;
            }
        }
        hi
    }
}

/// One lexicographic level of a DAG's price (`extract.Level`):
/// `valued = max(summed..., peak) + added`.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub summed: Vec<f64>,
    pub peak: f64,
    pub added: f64,
}

impl Default for Level {
    fn default() -> Self {
        Self {
            summed: Vec::new(),
            peak: 0.0,
            added: 0.0,
        }
    }
}

impl Level {
    pub fn new(summed: Vec<f64>, peak: f64, added: f64) -> Self {
        Self { summed, peak, added }
    }

    /// Scalar value of this level: `max(summed..., peak) + added`.
    pub fn valued(&self) -> f64 {
        let best = match self.summed.as_slice() {
            [] => self.peak,
            [v] => {
                if *v > self.peak {
                    *v
                } else {
                    self.peak
                }
            }
            [a, b] => {
                let mut m = self.peak;
                if *a > m {
                    m = *a;
                }
                if *b > m {
                    m = *b;
                }
                m
            }
            slice => {
                let mut m = self.peak;
                for &v in slice {
                    if v > m {
                        m = v;
                    }
                }
                m
            }
        };
        best + self.added
    }

    /// Parallel composition of two levels (elementwise summed pieces, max peak, summed added).
    pub fn add_level(&self, other: &Self) -> Self {
        let len = self.summed.len().max(other.summed.len());
        let mut summed = Vec::with_capacity(len);
        for i in 0..len {
            let a = self.summed.get(i).copied().unwrap_or(0.0);
            let b = other.summed.get(i).copied().unwrap_or(0.0);
            summed.push(a + b);
        }
        Self {
            summed,
            peak: self.peak.max(other.peak),
            added: self.added + other.added,
        }
    }
}

/// Multi-level lexicographic price composed additively over unique chosen e-nodes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultiLevelCost {
    pub levels: Vec<Level>,
}

impl MultiLevelCost {
    /// A cost no other is dearer than: +∞ at its first level.
    pub fn unpayable() -> Self {
        Self {
            levels: vec![Level::new(Vec::new(), f64::INFINITY, 0.0)],
        }
    }

    pub fn zero(num_levels: usize) -> Self {
        Self {
            levels: vec![Level::default(); num_levels],
        }
    }

    /// Builds the 2-level `Fused` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_fused(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = FusedSchedule {
            facts: target.clone(),
        };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Builds the 2-level `Walk` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_walk(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = WalkSchedule {
            facts: target.clone(),
        };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Concatenates two multi-level costs (e.g. `carry.Priced`: sequential levels then parallel).
    pub fn concat(&self, other: &Self) -> Self {
        let mut levels = Vec::with_capacity(self.levels.len() + other.levels.len());
        levels.extend(self.levels.iter().cloned());
        levels.extend(other.levels.iter().cloned());
        Self { levels }
    }

    /// Composes two costs over disjoint sets of chosen e-nodes.
    pub fn add_cost(&self, other: &Self) -> Self {
        let len = self.levels.len().max(other.levels.len());
        let mut levels = Vec::with_capacity(len);
        for i in 0..len {
            let a = self.levels.get(i).cloned().unwrap_or_default();
            let b = other.levels.get(i).cloned().unwrap_or_default();
            levels.push(a.add_level(&b));
        }
        Self { levels }
    }

    /// Exact lexicographic comparison of valued levels.
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        let len = self.levels.len().max(other.levels.len());
        for i in 0..len {
            let a = self.levels.get(i).map_or(0.0, Level::valued);
            let b = other.levels.get(i).map_or(0.0, Level::valued);
            if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
                continue;
            }
            if a < b {
                return Ordering::Less;
            }
            if a > b {
                return Ordering::Greater;
            }
        }
        Ordering::Equal
    }

    /// Whether `self` is strictly dearer than `optimum` beyond `FEASIBLE_SLACK` (`extract._dearer`).
    ///
    /// Guarantees `self.is_dearer_than(optimum) => self.cmp_exact(optimum) == Ordering::Greater`
    /// across ALL finite and infinite `f64` values, including differences smaller than `FEASIBLE_SLACK`:
    /// if `self` is strictly cheaper at level `i` (`ours < theirs`), it immediately returns `false`
    /// rather than treating level `i` as a tie and deferring to a higher tiebreak level.
    pub fn is_dearer_than(&self, optimum: &Self) -> bool {
        let len = self.levels.len().max(optimum.levels.len());
        for i in 0..len {
            let ours = self.levels.get(i).map_or(0.0, Level::valued);
            let theirs = optimum.levels.get(i).map_or(0.0, Level::valued);
            if ours.is_infinite()
                && theirs.is_infinite()
                && ours.is_sign_positive() == theirs.is_sign_positive()
            {
                continue;
            }
            if ours > theirs + FEASIBLE_SLACK * theirs.abs() {
                return true;
            }
            if ours < theirs {
                return false;
            }
        }
        false
    }
}

/// One candidate e-node in the dense extraction graph.
#[derive(Debug, Clone)]
pub struct ExtractNode {
    pub id: usize,
    pub owner: usize,
    pub op: String,
    /// Ordered child class indices (may contain duplicates matching positional arguments).
    pub children: Vec<usize>,
    /// Unique child class indices in first-seen order (used for DAG constraints).
    pub unique_children: Vec<usize>,
    pub cost: MultiLevelCost,
}

/// Dense integer-indexed extraction graph built directly from an in-memory e-graph.
#[derive(Debug, Clone)]
pub struct ExtractGraph {
    pub num_classes: usize,
    pub nodes: Vec<ExtractNode>,
    pub class_nodes: Vec<Vec<usize>>,
    pub num_levels: usize,
    class_sizes: Vec<usize>,
    max_class_size: usize,
    max_arity: usize,
    max_level_width: usize,
    /// `true` iff every edge `(owner -> child)` satisfies `child > owner` (guarantees acyclicity).
    strictly_ordered_dag: bool,
    level_widths: Vec<usize>,
    level_has_added: Vec<bool>,
}

impl ExtractGraph {
    pub fn new(num_classes: usize, num_levels: usize) -> Self {
        Self::with_capacity(num_classes, 0, num_levels)
    }

    pub fn with_capacity(num_classes: usize, node_capacity: usize, num_levels: usize) -> Self {
        let mut class_nodes = Vec::with_capacity(num_classes);
        for _ in 0..num_classes {
            class_nodes.push(Vec::new());
        }
        Self {
            num_classes,
            nodes: Vec::with_capacity(node_capacity),
            class_nodes,
            num_levels,
            class_sizes: vec![0usize; num_classes],
            max_class_size: 0,
            max_arity: 0,
            max_level_width: 0,
            strictly_ordered_dag: true,
            level_widths: vec![0usize; num_levels],
            level_has_added: vec![false; num_levels],
        }
    }

    pub fn add_node(
        &mut self,
        owner: usize,
        op: impl Into<String>,
        children: Vec<usize>,
        cost: MultiLevelCost,
    ) -> usize {
        assert!(owner < self.num_classes, "owner class out of bounds");
        for (lvl_idx, lvl) in cost.levels.iter().enumerate() {
            if lvl_idx < self.num_levels {
                if lvl.summed.len() > self.level_widths[lvl_idx] {
                    self.level_widths[lvl_idx] = lvl.summed.len();
                }
                if lvl.summed.len() > self.max_level_width {
                    self.max_level_width = lvl.summed.len();
                }
                if lvl.added != 0.0 || lvl.added.is_nan() {
                    self.level_has_added[lvl_idx] = true;
                }
            }
        }
        let mut unique_children = Vec::with_capacity(children.len());
        if children.len() <= 8 {
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if !contains_usize(&unique_children, c) {
                    unique_children.push(c);
                }
            }
        } else {
            let mut seen = BTreeSet::new();
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if seen.insert(c) {
                    unique_children.push(c);
                }
            }
        }
        if unique_children.len() > self.max_arity {
            self.max_arity = unique_children.len();
        }
        for &c in &unique_children {
            if c <= owner {
                self.strictly_ordered_dag = false;
            }
        }
        let id = self.nodes.len();
        self.nodes.push(ExtractNode {
            id,
            owner,
            op: op.into(),
            children,
            unique_children,
            cost,
        });
        self.class_nodes[owner].push(id);
        self.class_sizes[owner] += 1;
        if self.class_sizes[owner] > self.max_class_size {
            self.max_class_size = self.class_sizes[owner];
        }
        id
    }

    /// Breadth-first list of classes reachable from `root`, `root` first.
    pub fn reachable_classes(&self, root: usize) -> Vec<usize> {
        let mut seen = vec![false; self.num_classes];
        let mut order = Vec::new();
        let mut q = VecDeque::new();
        seen[root] = true;
        q.push_back(root);
        while let Some(cls) = q.pop_front() {
            order.push(cls);
            for &nid in &self.class_nodes[cls] {
                for &child in &self.nodes[nid].unique_children {
                    if !seen[child] {
                        seen[child] = true;
                        q.push_back(child);
                    }
                }
            }
        }
        order
    }

    /// Computes cyclic SCC ids over reachable classes using `rime_canon::cert::tarjan_reachable`.
    /// Returns `map[class_id] = Some(scc_id)` for classes belonging to a cycle (size > 1 or self-loop).
    pub fn cyclic_class_sccs(&self, root: usize) -> BTreeMap<usize, u32> {
        let n = self.num_classes;
        let kinds = vec![0u8; n];
        let payload_starts = vec![0usize; n];
        let payload_ends = vec![0usize; n];
        let payloads: Vec<u8> = Vec::new();
        let mut edge_starts = vec![0usize; n];
        let mut edge_ends = vec![0usize; n];
        let mut edges = Vec::new();
        let mut has_self_loop = vec![false; n];

        let mut seen_stamp = vec![0usize; n];
        for cls in 0..n {
            edge_starts[cls] = edges.len();
            let stamp = cls + 1;
            for &nid in &self.class_nodes[cls] {
                for &ch in &self.nodes[nid].unique_children {
                    if ch == cls {
                        has_self_loop[cls] = true;
                    }
                    if seen_stamp[ch] != stamp {
                        seen_stamp[ch] = stamp;
                        edges.push(ch as u32);
                    }
                }
            }
            edge_ends[cls] = edges.len();
        }

        let view = GraphView {
            kinds: &kinds,
            payload_starts: &payload_starts,
            payload_ends: &payload_ends,
            payloads: &payloads,
            edge_starts: &edge_starts,
            edge_ends: &edge_ends,
            edges: &edges,
        };
        let tarjan = tarjan_reachable(&view, root);
        let mut cyclic = BTreeMap::new();
        for scc_idx in 0..tarjan.scc_count() {
            let members = tarjan.scc_slice(scc_idx);
            let is_cycle = members.len() > 1
                || (members.len() == 1 && has_self_loop[members[0]]);
            if is_cycle {
                for &cls in members {
                    cyclic.insert(cls, scc_idx as u32);
                }
            }
        }
        cyclic
    }

    /// Evaluates the exact order-independent deduplicated DAG cost of `chosen_nodes` using
    /// `ExactSum` (guaranteeing exact subset monotonicity for branch-and-bound lower bounds).
    pub fn price_chosen(&self, chosen_nodes: &[usize]) -> MultiLevelCost {
        assert!(
            chosen_nodes.len() <= self.nodes.len(),
            "deduplicated DAG selection cannot exceed total node count"
        );
        let mut level_offsets = vec![0usize; self.num_levels + 1];
        let mut total_summed = 0usize;
        for lvl_idx in 0..self.num_levels {
            level_offsets[lvl_idx] = total_summed;
            total_summed += self.level_widths[lvl_idx];
        }
        level_offsets[self.num_levels] = total_summed;
        let mut summed_acc = vec![ExactSum::new(); total_summed];
        let mut peaks = vec![0.0f64; self.num_levels];
        let mut added_acc = vec![ExactSum::new(); self.num_levels];
        let node_cap = self.nodes.len();
        let mut ci = 0usize;
        while ci < node_cap && ci < chosen_nodes.len() {
            let nid = chosen_nodes[ci];
            let cost = &self.nodes[nid].cost;
            for lvl_idx in 0..self.num_levels {
                if lvl_idx >= cost.levels.len() {
                    break;
                }
                let lvl = &cost.levels[lvl_idx];
                let base = level_offsets[lvl_idx];
                let width = self.level_widths[lvl_idx];
                let mut s_idx = 0usize;
                while s_idx < width && s_idx < lvl.summed.len() {
                    summed_acc[base + s_idx].add(lvl.summed[s_idx]);
                    s_idx += 1;
                }
                if lvl.peak > peaks[lvl_idx] {
                    peaks[lvl_idx] = lvl.peak;
                }
                if self.level_has_added[lvl_idx] {
                    added_acc[lvl_idx].add(lvl.added);
                }
            }
            ci += 1;
        }
        let mut levels = Vec::with_capacity(self.num_levels);
        for lvl_idx in 0..self.num_levels {
            let start = level_offsets[lvl_idx];
            let end = level_offsets[lvl_idx + 1];
            let width = end - start;
            let summed = if width == 0 {
                Vec::new()
            } else if width == 1 {
                vec![summed_acc[start].finish()]
            } else {
                let mut v = Vec::with_capacity(width);
                for acc in &summed_acc[start..end] {
                    v.push(acc.finish());
                }
                v
            };
            let added = if self.level_has_added[lvl_idx] {
                added_acc[lvl_idx].finish()
            } else {
                0.0
            };
            levels.push(Level::new(summed, peaks[lvl_idx], added));
        }
        MultiLevelCost { levels }
    }
}

/// Output of DAG extraction (greedy or exact).
#[derive(Debug, Clone)]
pub struct ExtractionResult {
    /// Selected node ID per chosen class (`chosen_by_class[class] = Some(node_id)`).
    pub chosen_by_class: BTreeMap<usize, usize>,
    /// Sorted unique chosen node IDs reachable from `root`.
    pub chosen_nodes: Vec<usize>,
    /// Total deduplicated multi-level cost of `chosen_nodes`.
    pub total_cost: MultiLevelCost,
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied DAG cost aggregation
/// over `(chosen_by_class, chosen_nodes)` (allowing dependency-aware objectives such as chunk
/// critical-path span to share ONE exact price across greedy, B&B, MILP, and reporting).
pub fn extract_greedy_dag_with_choices<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_dag: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&BTreeMap<usize, usize>, &[usize], usize) -> MultiLevelCost,
{
    #[derive(Clone)]
    struct ClassChoice {
        /// Sorted unique `(class_id, node_id)` pairs in the extracted DAG rooted at this class.
        dag: Vec<(usize, usize)>,
        cost: MultiLevelCost,
    }

    let reachable = graph.reachable_classes(root);
    let mut is_reach = vec![false; graph.num_classes];
    for &c in &reachable {
        is_reach[c] = true;
    }

    let mut best: Vec<Option<ClassChoice>> = vec![None; graph.num_classes];
    let mut scratch_nodes: Vec<usize> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &cls in &reachable {
            for &nid in &graph.class_nodes[cls] {
                let node = &graph.nodes[nid];
                // Skip self-loop nodes and nodes with unsettled children.
                if node.unique_children.contains(&cls) {
                    continue;
                }
                if !node
                    .unique_children
                    .iter()
                    .all(|&ch| best[ch].is_some())
                {
                    continue;
                }
                // Merge child DAGs, rejecting any cycle or conflicting choice on a shared class.
                let mut merged: BTreeMap<usize, usize> = BTreeMap::new();
                merged.insert(cls, nid);
                let mut valid = true;
                for &ch in &node.unique_children {
                    if let Some(ch_best) = &best[ch] {
                        for &(sub_cls, sub_nid) in &ch_best.dag {
                            if sub_cls == cls {
                                // Child transitively depends on `cls`: cycle!
                                valid = false;
                                break;
                            }
                            // In greedy-dag, if two branches pick different nodes for a shared
                            // class, keep the deterministic first/canonical entry; check cycle-free.
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                        if !valid {
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                // Verify merged choices form a cycle-free DAG rooted at `cls` AND prune any
                // unreachable orphan classes left over from conflicting shared-class overrides.
                let Some(pruned) = prune_and_check_acyclic(graph, cls, &merged) else {
                    continue;
                };
                scratch_nodes.clear();
                scratch_nodes.extend(pruned.values().copied());
                let total = price_dag(&pruned, &scratch_nodes, cls);
                let take = match &best[cls] {
                    None => true,
                    Some(prev) => total.cmp_exact(&prev.cost) == Ordering::Less,
                };
                if take {
                    best[cls] = Some(ClassChoice {
                        dag: pruned.into_iter().collect(),
                        cost: total,
                    });
                    changed = true;
                }
            }
        }
    }

    let root_best = best[root].as_ref()?;
    let chosen_by_class: BTreeMap<usize, usize> = root_best.dag.iter().copied().collect();
    let mut chosen_nodes: Vec<usize> = chosen_by_class.values().copied().collect();
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = price_dag(&chosen_by_class, &chosen_nodes, root);
    Some(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    })
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied node-set cost aggregation.
pub fn extract_greedy_dag_with<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_nodes: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&[usize]) -> MultiLevelCost,
{
    extract_greedy_dag_with_choices(graph, root, |_, nodes, _| price_nodes(nodes))
}

/// Sorts and deduplicates node indices in canonical ascending order, using an inline insertion
/// sort for small DAGs (`<= 8` nodes) to avoid std `driftsort` overhead on tiny selections.
fn sort_unique_nodes(nodes: &mut Vec<usize>) {
    if nodes.len() <= 8 {
        for i in 1..nodes.len() {
            let mut j = i;
            while j > 0 && nodes[j - 1] > nodes[j] {
                nodes.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut write = 0usize;
        for read in 0..nodes.len() {
            if write == 0 || nodes[read] != nodes[write - 1] {
                nodes[write] = nodes[read];
                write += 1;
            }
        }
        nodes.truncate(write);
    } else {
        nodes.sort_unstable();
        nodes.dedup();
    }
}

/// Native Rust `greedy-dag` fixed-point extractor (zero callbacks, prices shared nodes once).
pub fn extract_greedy_dag(graph: &ExtractGraph, root: usize) -> Option<ExtractionResult> {
    extract_greedy_dag_with(graph, root, |nodes| graph.price_chosen(nodes))
}

/// Dense, allocation-minimal 3-color iterative DFS cycle check over functional class->children choices
/// (Aeneas-extractable pure safe sequential core). Returns `Some(visited_mask)` of classes reachable
/// from `root` iff the induced subgraph is acyclic, or `None` if a cycle is encountered.
pub fn check_acyclic_dense(
    num_classes: usize,
    root: usize,
    children_of: &[&[usize]],
    present: &[bool],
) -> Option<Vec<bool>> {
    if root >= num_classes || !present[root] {
        return None;
    }
    // 0 = unvisited, 1 = on stack, 2 = done.
    // Every class is pushed at most once (when `color[ch] == 0`), so fixed-length arrays of size
    // `num_classes` hold the entire DFS stack with zero dynamic growth.
    let mut color = vec![0u8; num_classes];
    let mut stack_cls = vec![0usize; num_classes];
    let mut stack_idx = vec![0usize; num_classes];
    color[root] = 1;
    stack_cls[0] = root;
    stack_idx[0] = 0;
    let mut sp = 1usize;

    while sp > 0 {
        let top = sp - 1;
        let cur_cls = stack_cls[top];
        if !present[cur_cls] {
            return None;
        }
        let children = children_of[cur_cls];
        let idx = stack_idx[top];
        if idx < children.len() {
            let ch = children[idx];
            stack_idx[top] = idx + 1;
            if ch >= num_classes || !present[ch] {
                return None;
            }
            match color[ch] {
                1 => return None, // back-edge -> cycle
                0 => {
                    color[ch] = 1;
                    if sp >= num_classes {
                        return None;
                    }
                    stack_cls[sp] = ch;
                    stack_idx[sp] = 0;
                    sp += 1;
                }
                _ => {}
            }
        } else {
            color[cur_cls] = 2;
            sp -= 1;
        }
    }
    let mut reachable = vec![false; num_classes];
    for i in 0..num_classes {
        reachable[i] = color[i] == 2;
    }
    Some(reachable)
}

/// Checks acyclicity of a class->node assignment starting at `root` (3-color iterative DFS)
/// and returns the minimal pruned map containing ONLY classes reachable from `root`.
pub(crate) fn prune_and_check_acyclic(
    graph: &ExtractGraph,
    root: usize,
    choices: &BTreeMap<usize, usize>,
) -> Option<BTreeMap<usize, usize>> {
    let n = graph.num_classes;
    let mut present = vec![false; n];
    let mut children_of: Vec<&[usize]> = vec![&[]; n];
    for (&cls, &nid) in choices {
        if cls < n {
            present[cls] = true;
            children_of[cls] = &graph.nodes[nid].unique_children;
        }
    }
    let reachable = check_acyclic_dense(n, root, &children_of, &present)?;
    let mut pruned: BTreeMap<usize, usize> = BTreeMap::new();
    for (&cls, &nid) in choices {
        if cls < n && reachable[cls] {
            pruned.insert(cls, nid);
        }
    }
    Some(pruned)
}

/// One node in a reconstructed shared-DAG extracted term (`O(V+E)`, zero tree blowup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedNode {
    pub op: String,
    /// Positional child node indices into `ExtractedTermArena::nodes`.
    pub children: Vec<u32>,
}

/// Flat postorder-indexed shared DAG of an extracted term (eliminates exponential tree expansion
/// and Python recursion-stack overflow on deep shared chunk/scan terms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedTermArena {
    pub nodes: Vec<ExtractedNode>,
    pub root: u32,
}

/// Reconstructs an `ExtractedTermArena` in `O(V+E)` iterative postorder from `result`.
pub fn reconstruct_term_dag(
    graph: &ExtractGraph,
    root: usize,
    result: &ExtractionResult,
) -> Option<ExtractedTermArena> {
    let mut class_to_arena: BTreeMap<usize, u32> = BTreeMap::new();
    let mut nodes: Vec<ExtractedNode> = Vec::with_capacity(result.chosen_by_class.len());
    let mut stack: Vec<(usize, bool)> = vec![(root, false)];

    while let Some((cls, ready)) = stack.pop() {
        if class_to_arena.contains_key(&cls) {
            continue;
        }
        let &nid = result.chosen_by_class.get(&cls)?;
        let node = &graph.nodes[nid];
        if ready {
            let mut children = Vec::with_capacity(node.children.len());
            for &ch_cls in &node.children {
                children.push(*class_to_arena.get(&ch_cls)?);
            }
            let arena_id = nodes.len() as u32;
            nodes.push(ExtractedNode {
                op: node.op.clone(),
                children,
            });
            class_to_arena.insert(cls, arena_id);
        } else {
            stack.push((cls, true));
            for &ch_cls in node.unique_children.iter().rev() {
                if !class_to_arena.contains_key(&ch_cls) {
                    stack.push((ch_cls, false));
                }
            }
        }
    }

    let root_id = *class_to_arena.get(&root)?;
    Some(ExtractedTermArena {
        nodes,
        root: root_id,
    })
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost using
/// caller-supplied exact DAG pricing.
pub fn extract_multiple_with<F>(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
    mut price_nodes: F,
) -> Vec<ExtractionResult>
where
    F: FnMut(&[usize]) -> MultiLevelCost,
{
    if max_variants == 0 {
        return Vec::new();
    }
    let Some(base) = extract_greedy_dag_with(graph, root, &mut price_nodes) else {
        return Vec::new();
    };
    let mut out = vec![base.clone()];
    if max_variants == 1 {
        return out;
    }
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    seen.insert(base.chosen_nodes.clone());

    // Precompute one greedy DAG per reachable class for fast variant assembly.
    let reachable = graph.reachable_classes(root);
    let mut per_class: BTreeMap<usize, ExtractionResult> = BTreeMap::new();
    for &cls in &reachable {
        if let Some(res) = extract_greedy_dag_with(graph, cls, &mut price_nodes) {
            per_class.insert(cls, res);
        }
    }

    // Try alternate nodes at `root` first, then alternate nodes at each reachable class in `base`.
    let mut candidate_classes = vec![root];
    for &cls in base.chosen_by_class.keys() {
        if cls != root {
            candidate_classes.push(cls);
        }
    }

    'outer: for cls in candidate_classes {
        let mut alts = graph.class_nodes[cls].clone();
        alts.sort_by(|&a, &b| graph.nodes[a].cost.cmp_exact(&graph.nodes[b].cost));
        for alt_nid in alts {
            if graph.nodes[alt_nid].unique_children.contains(&cls) {
                continue;
            }
            let mut merged = base.chosen_by_class.clone();
            merged.insert(cls, alt_nid);
            let mut complete = true;
            for &ch in &graph.nodes[alt_nid].unique_children {
                if !merged.contains_key(&ch) {
                    if let Some(sub) = per_class.get(&ch) {
                        for (&sub_cls, &sub_nid) in &sub.chosen_by_class {
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                    } else {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let Some(pruned) = prune_and_check_acyclic(graph, root, &merged) else {
                continue;
            };
            let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
            sort_unique_nodes(&mut chosen_nodes);
            if seen.insert(chosen_nodes.clone()) {
                let total_cost = price_nodes(&chosen_nodes);
                out.push(ExtractionResult {
                    chosen_by_class: pruned,
                    chosen_nodes,
                    total_cost,
                });
                if out.len() >= max_variants {
                    break 'outer;
                }
            }
        }
    }

    out.sort_by(|a, b| a.total_cost.cmp_exact(&b.total_cost));
    out
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost
/// (native replacement for `EGraph.extract_multiple` in `dew.algebra.error`).
pub fn extract_multiple(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
) -> Vec<ExtractionResult> {
    extract_multiple_with(graph, root, max_variants, |nodes| graph.price_chosen(nodes))
}

/// Result of exact multi-level DAG extraction.
#[derive(Debug, Clone)]
pub enum ExactExtraction {
    /// Proven globally optimal DAG solved natively in pure Rust.
    Solved(ExtractionResult),
    /// Branch-and-bound budget exceeded; sparse CSR MILP problem ready for external solver.
    NeedsExternalMilp {
        greedy_fallback: ExtractionResult,
        milp: SparseMilpBase,
    },
}

/// Canonical sparse CSR constraint formulation matching `extract._Program` (zero Python loops).
#[derive(Debug, Clone)]
pub struct SparseMilpBase {
    pub candidate_node_ids: Vec<usize>,
    pub num_order_vars: usize,
    pub num_levels: usize,
    pub width: usize,
    pub row_indptr: Vec<usize>,
    pub row_indices: Vec<usize>,
    pub row_data: Vec<f64>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub var_upper: Vec<f64>,
}

/// Builds the exact sparse CSR MILP base constraints (`extract._Program.__init__`) in Rust.
pub fn build_milp_base(graph: &ExtractGraph, root: usize) -> SparseMilpBase {
    let reachable = graph.reachable_classes(root);
    let mut reach_classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut candidate_node_ids = Vec::new();
    let mut node_pos: BTreeMap<usize, usize> = BTreeMap::new();
    for &cls in &reachable {
        let members = graph.class_nodes[cls].clone();
        for &nid in &members {
            let pos = candidate_node_ids.len();
            node_pos.insert(nid, pos);
            candidate_node_ids.push(nid);
        }
        reach_classes.insert(cls, members);
    }

    let cyclic = graph.cyclic_class_sccs(root);
    let mut order_var: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, &cls) in cyclic.keys().enumerate() {
        order_var.insert(cls, candidate_node_ids.len() + idx);
    }

    let num_nodes = candidate_node_ids.len();
    let num_order = order_var.len();
    let num_levels = graph.num_levels;
    let width = num_nodes + num_order + num_levels;
    let mut var_upper = vec![1.0; width];
    let big = (num_order + 1) as f64;
    for u in &mut var_upper[num_nodes..num_nodes + num_order] {
        *u = num_order as f64;
    }
    for u in &mut var_upper[num_nodes + num_order..] {
        *u = f64::INFINITY;
    }

    let mut row_indptr = vec![0usize];
    let mut row_indices = Vec::new();
    let mut row_data = Vec::new();
    let mut row_lower = Vec::new();
    let mut row_upper = Vec::new();

    let mut push_row = |entries: &BTreeMap<usize, f64>, low: f64, high: f64| {
        for (&col, &val) in entries {
            row_indices.push(col);
            row_data.push(val);
        }
        row_indptr.push(row_indices.len());
        row_lower.push(low);
        row_upper.push(high);
    };

    // Root must choose exactly one node.
    let mut root_row = BTreeMap::new();
    for &nid in &reach_classes[&root] {
        root_row.insert(node_pos[&nid], 1.0);
    }
    push_row(&root_row, 1.0, 1.0);

    // Precompute parent candidate nodes for every non-root reachable class so upward reachability
    // constraints forbid selecting disconnected orphan classes (`sum_{parents} y_p >= sum_{c} y_n`).
    let mut parents_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &owner in &reachable {
        for &nid in &reach_classes[&owner] {
            let npos = node_pos[&nid];
            for &child in &graph.nodes[nid].unique_children {
                if child != owner && reach_classes.contains_key(&child) {
                    parents_of.entry(child).or_default().push(npos);
                }
            }
        }
    }

    for &owner in &reachable {
        let members = &reach_classes[&owner];
        let mut cls_row = BTreeMap::new();
        for &nid in members {
            cls_row.insert(node_pos[&nid], 1.0);
        }
        push_row(&cls_row, 0.0, 1.0);

        // Non-root upward reachability: a non-root class can only be selected if at least one
        // active parent node references it. Together with SCC acyclicity, every active class in
        // every feasible solution is provably reachable from `root` (zero orphan classes).
        if owner != root {
            let mut up_row = BTreeMap::new();
            if let Some(parents) = parents_of.get(&owner) {
                for &ppos in parents {
                    *up_row.entry(ppos).or_insert(0.0) += 1.0;
                }
            }
            for &nid in members {
                *up_row.entry(node_pos[&nid]).or_insert(0.0) -= 1.0;
            }
            push_row(&up_row, 0.0, f64::INFINITY);
        }

        for &nid in members {
            let npos = node_pos[&nid];
            for &child in &graph.nodes[nid].unique_children {
                if !reach_classes.contains_key(&child) {
                    continue;
                }
                if child == owner {
                    var_upper[npos] = 0.0;
                    continue;
                }
                let mut dep_row = BTreeMap::new();
                for &cm in &reach_classes[&child] {
                    dep_row.insert(node_pos[&cm], 1.0);
                }
                *dep_row.entry(npos).or_insert(0.0) -= 1.0;
                push_row(&dep_row, 0.0, f64::INFINITY);

                if let (Some(&o_scc), Some(&c_scc)) = (cyclic.get(&owner), cyclic.get(&child))
                    && o_scc == c_scc
                {
                    let mut ord_row = BTreeMap::new();
                    ord_row.insert(order_var[&owner], 1.0);
                    ord_row.insert(order_var[&child], -1.0);
                    ord_row.insert(npos, -big);
                    push_row(&ord_row, 1.0 - big, f64::INFINITY);
                }
            }
        }
    }

    SparseMilpBase {
        candidate_node_ids,
        num_order_vars: num_order,
        num_levels,
        width,
        row_indptr,
        row_indices,
        row_data,
        row_lower,
        row_upper,
        var_upper,
    }
}

fn contains_usize_bounded(haystack: &[usize], max_len: usize, needle: usize) -> bool {
    let mut i = 0usize;
    while i < max_len && i < haystack.len() {
        if haystack[i] == needle {
            return true;
        }
        i += 1;
    }
    false
}

fn contains_usize(haystack: &[usize], needle: usize) -> bool {
    contains_usize_bounded(haystack, haystack.len(), needle)
}

/// Totally-ordered cost scalar supporting exact lexicographic comparison and conservative
/// lower-bound pruning inside `extract_exact_dag_dense_core`.
trait CostVal: Copy + Default {
    fn cmp_val(a: Self, b: Self) -> Ordering;
    /// Returns `Some(true)` if `cur` strictly exceeds `lim` (prune), `Some(false)` if `cur` is
    /// strictly better or incomparable/NaN (cannot prune on lower levels), or `None` on exact
    /// equality (proceed to next lexicographic level).
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool>;
}

impl CostVal for f64 {
    #[inline]
    fn cmp_val(a: Self, b: Self) -> Ordering {
        if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
            Ordering::Equal
        } else if a < b {
            Ordering::Less
        } else if a > b {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    #[inline]
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool> {
        if cur.is_nan() || lim.is_nan() {
            return Some(false);
        }
        if cur.is_infinite()
            && lim.is_infinite()
            && cur.is_sign_positive() == lim.is_sign_positive()
        {
            return None;
        }
        if cur > lim {
            Some(true)
        } else if cur < lim {
            Some(false)
        } else {
            None
        }
    }
}

impl CostVal for u64 {
    #[inline]
    fn cmp_val(a: Self, b: Self) -> Ordering {
        a.cmp(&b)
    }

    #[inline]
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool> {
        if cur > lim {
            Some(true)
        } else if cur < lim {
            Some(false)
        } else {
            None
        }
    }
}

/// Exact lexicographic comparison of precomputed flat level-value slices over `len` levels.
#[inline]
fn cmp_vals_slice<V: CostVal>(a: &[V], b: &[V], len: usize) -> Ordering {
    let mut i = 0usize;
    while i < len {
        let va = if i < a.len() { a[i] } else { V::default() };
        let vb = if i < b.len() { b[i] } else { V::default() };
        let ord = V::cmp_val(va, vb);
        if ord != Ordering::Equal {
            return ord;
        }
        i += 1;
    }
    Ordering::Equal
}

/// Exact conservative lexicographic lower-bound pruning check on precomputed flat level-value slices.
#[inline]
fn strictly_worse_vals_slice<V: CostVal>(cur: &[V], lim: &[V], len: usize) -> bool {
    let mut i = 0usize;
    while i < len {
        let vc = if i < cur.len() { cur[i] } else { V::default() };
        let vl = if i < lim.len() { lim[i] } else { V::default() };
        if let Some(decision) = V::strictly_worse_lb(vc, vl) {
            return decision;
        }
        i += 1;
    }
    false
}

/// Pre-flattened contiguous node cost table for zero-allocation branch-and-bound evaluation.
struct FlatGraphCosts {
    num_levels: usize,
    total_summed: usize,
    any_peak: bool,
    any_added: bool,
    level_offsets: Vec<usize>,
    level_has_peak: Vec<bool>,
    level_has_added: Vec<bool>,
    node_summed: Vec<f64>,
    node_peak: Vec<f64>,
    node_added: Vec<f64>,
    node_vals: Vec<f64>,
    can_prune: bool,
}

/// Reusable scratch accumulators for `FlatGraphCosts::price_vals_into` (zero per-step allocations).
struct FlatPriceScratch {
    summed_acc: Vec<ExactSum>,
    peaks: Vec<f64>,
    added_acc: Vec<ExactSum>,
}

impl FlatGraphCosts {
    fn from_graph(graph: &ExtractGraph) -> Self {
        let num_levels = graph.num_levels;
        let num_nodes = graph.nodes.len();
        let mut level_offsets = vec![0usize; num_levels + 1];
        let mut total_summed = 0usize;
        let mut l = 0usize;
        while l < num_levels {
            level_offsets[l] = total_summed;
            total_summed += graph.level_widths[l];
            l += 1;
        }
        level_offsets[num_levels] = total_summed;

        let mut any_peak = false;
        let mut any_added = false;
        let mut level_has_peak = vec![false; num_levels];
        let mut level_has_added = vec![false; num_levels];
        let mut node_summed = vec![0.0f64; num_nodes * total_summed];
        let mut node_peak = vec![0.0f64; num_nodes * num_levels];
        let mut node_added = vec![0.0f64; num_nodes * num_levels];
        let mut node_vals = vec![0.0f64; num_nodes * num_levels];
        let mut can_prune = true;

        let mut nid = 0usize;
        while nid < num_nodes {
            let cost = &graph.nodes[nid].cost;
            let mut lvl_idx = 0usize;
            while lvl_idx < num_levels {
                if lvl_idx < cost.levels.len() {
                    let lvl = &cost.levels[lvl_idx];
                    if lvl.peak.is_nan()
                        || lvl.peak < 0.0
                        || lvl.added.is_nan()
                        || lvl.added < 0.0
                    {
                        can_prune = false;
                    }
                    if lvl.peak != 0.0 {
                        any_peak = true;
                        level_has_peak[lvl_idx] = true;
                    }
                    if lvl.added != 0.0 {
                        any_added = true;
                        level_has_added[lvl_idx] = true;
                    }
                    node_peak[nid * num_levels + lvl_idx] = lvl.peak;
                    node_added[nid * num_levels + lvl_idx] = lvl.added;
                    let base = nid * total_summed + level_offsets[lvl_idx];
                    let width = graph.level_widths[lvl_idx];
                    let mut best = lvl.peak;
                    let mut s_idx = 0usize;
                    while s_idx < graph.max_level_width
                        && s_idx < width
                        && s_idx < lvl.summed.len()
                    {
                        let v = lvl.summed[s_idx];
                        if v.is_nan() || v < 0.0 {
                            can_prune = false;
                        }
                        node_summed[base + s_idx] = v;
                        if v.is_nan() || v > best {
                            best = v;
                        }
                        s_idx += 1;
                    }
                    node_vals[nid * num_levels + lvl_idx] = best + lvl.added;
                }
                lvl_idx += 1;
            }
            nid += 1;
        }

        Self {
            num_levels,
            total_summed,
            any_peak,
            any_added,
            level_offsets,
            level_has_peak,
            level_has_added,
            node_summed,
            node_peak,
            node_added,
            node_vals,
            can_prune,
        }
    }

    fn new_scratch(&self) -> FlatPriceScratch {
        let mut summed_acc = Vec::with_capacity(self.total_summed);
        let mut s = 0usize;
        while s < self.total_summed {
            summed_acc.push(ExactSum::new());
            s += 1;
        }
        let mut added_acc = Vec::with_capacity(self.num_levels);
        let mut l = 0usize;
        while l < self.num_levels {
            added_acc.push(ExactSum::new());
            l += 1;
        }
        FlatPriceScratch {
            summed_acc,
            peaks: vec![0.0f64; self.num_levels],
            added_acc,
        }
    }

    #[inline]
    fn cmp_nodes(&self, a: usize, b: usize) -> Ordering {
        let a_base = a * self.num_levels;
        let b_base = b * self.num_levels;
        let mut i = 0usize;
        while i < self.num_levels {
            let va = self.node_vals[a_base + i];
            let vb = self.node_vals[b_base + i];
            if va.is_infinite()
                && vb.is_infinite()
                && va.is_sign_positive() == vb.is_sign_positive()
            {
                i += 1;
                continue;
            }
            if va < vb {
                return Ordering::Less;
            }
            if va > vb {
                return Ordering::Greater;
            }
            i += 1;
        }
        a.cmp(&b)
    }

    /// Evaluates exact order-independent deduplicated level values directly into `out_vals`
    /// with zero heap allocations and zero nested `Vec<Level { Vec<f64> }>` dereferences.
    fn price_vals_into(
        &self,
        chosen_nodes: &[usize],
        max_nodes: usize,
        scratch: &mut FlatPriceScratch,
        out_vals: &mut [f64],
    ) {
        let mut s = 0usize;
        while s < self.total_summed {
            scratch.summed_acc[s].reset_bounded(max_nodes);
            s += 1;
        }
        if self.any_peak || self.any_added {
            let mut l = 0usize;
            while l < self.num_levels {
                if self.any_peak {
                    scratch.peaks[l] = 0.0;
                }
                if self.any_added && self.level_has_added[l] {
                    scratch.added_acc[l].reset_bounded(max_nodes);
                }
                l += 1;
            }
        }
        let mut ci = 0usize;
        while ci < max_nodes && ci < chosen_nodes.len() {
            let nid = chosen_nodes[ci];
            let s_base = nid * self.total_summed;
            let mut si = 0usize;
            while si < self.total_summed {
                scratch.summed_acc[si].add_bounded(self.node_summed[s_base + si], ci);
                si += 1;
            }
            if self.any_peak || self.any_added {
                let l_base = nid * self.num_levels;
                let mut li = 0usize;
                while li < self.num_levels {
                    if self.any_peak && self.level_has_peak[li] {
                        let pk = self.node_peak[l_base + li];
                        if pk.is_nan() || pk > scratch.peaks[li] {
                            scratch.peaks[li] = pk;
                        }
                    }
                    if self.any_added && self.level_has_added[li] {
                        scratch.added_acc[li].add_bounded(self.node_added[l_base + li], ci);
                    }
                    li += 1;
                }
            }
            ci += 1;
        }
        let mut li = 0usize;
        while li < self.num_levels && li < out_vals.len() {
            let start = self.level_offsets[li];
            let end = self.level_offsets[li + 1];
            let mut best = if self.any_peak && self.level_has_peak[li] {
                scratch.peaks[li]
            } else {
                0.0
            };
            let mut si = start;
            while si < self.total_summed && si < end {
                let v = scratch.summed_acc[si].finish_bounded(max_nodes);
                if v.is_nan() || v > best {
                    best = v;
                }
                si += 1;
            }
            let added = if self.any_added && self.level_has_added[li] {
                scratch.added_acc[li].finish_bounded(max_nodes)
            } else {
                0.0
            };
            out_vals[li] = best + added;
            li += 1;
        }
    }
}

fn sift_down_nodes<C>(
    nodes: &mut [usize],
    start: usize,
    mut root_rel: usize,
    end_rel: usize,
    cmp_nodes: &C,
) where
    C: Fn(usize, usize) -> Ordering,
{
    let mut depth = 0usize;
    while depth < 64 && root_rel * 2 + 1 < end_rel {
        depth += 1;
        let left = root_rel * 2 + 1;
        let mut swap = root_rel;
        if cmp_nodes(nodes[start + swap], nodes[start + left]) == Ordering::Less {
            swap = left;
        }
        let right = left + 1;
        if right < end_rel && cmp_nodes(nodes[start + swap], nodes[start + right]) == Ordering::Less
        {
            swap = right;
        }
        if swap == root_rel {
            return;
        }
        let tmp = nodes[start + root_rel];
        nodes[start + root_rel] = nodes[start + swap];
        nodes[start + swap] = tmp;
        root_rel = swap;
    }
}

/// Deterministic in-place `O(k log k)` heapsort for e-class candidate ordering over
/// `nodes[start..end]` with known upper bound `max_len >= end - start` (zero heap
/// allocations, zero `driftsort`/`slice::swap` pointer intrinsics, Aeneas/Kani-clean).
fn heapsort_nodes<C>(
    nodes: &mut [usize],
    start: usize,
    end: usize,
    max_len: usize,
    cmp_nodes: &C,
) where
    C: Fn(usize, usize) -> Ordering,
{
    let raw_n = end - start;
    let n = if raw_n < max_len { raw_n } else { max_len };
    if max_len <= 1 || n <= 1 {
        return;
    }
    if max_len == 2 || n == 2 {
        if n == 2 && cmp_nodes(nodes[start], nodes[start + 1]) == Ordering::Greater {
            let tmp = nodes[start];
            nodes[start] = nodes[start + 1];
            nodes[start + 1] = tmp;
        }
        return;
    }
    let mut heap_start = n / 2;
    let max_build = max_len / 2;
    let mut build_steps = 0usize;
    while build_steps < max_build && heap_start > 0 {
        build_steps += 1;
        heap_start -= 1;
        sift_down_nodes(nodes, start, heap_start, n, cmp_nodes);
    }
    let mut heap_end = n;
    let mut pop_steps = 0usize;
    while pop_steps < max_len && heap_end > 1 {
        pop_steps += 1;
        heap_end -= 1;
        let tmp = nodes[start];
        nodes[start] = nodes[start + heap_end];
        nodes[start + heap_end] = tmp;
        sift_down_nodes(nodes, start, 0, heap_end, cmp_nodes);
    }
}

/// Sentinel for an unchosen class inside dense branch-and-bound arrays (half the footprint of
/// `Option<usize>` with zero discriminant branching).
pub const UNCHOSEN: usize = usize::MAX;

/// Borrowed flat CSR view of an e-graph's non-self-loop candidates and node child adjacency
/// (zero heap allocations, zero `ExtractNode`/`Level`/`String` indirections — Aeneas/Kani-clean).
struct DenseBnbCsr<'a> {
    num_classes: usize,
    max_arity: usize,
    strictly_ordered_dag: bool,
    class_offsets: &'a [usize],
    sorted_nodes: &'a [usize],
    node_child_offsets: &'a [usize],
    node_children: &'a [usize],
}

/// Caller-owned flat mutable scratch buffers for `search_exact_dag_csr` (zero heap allocations
/// during branch-and-bound search; SoA frame layout for cache locality and Aeneas extraction).
struct DenseBnbScratch<'a, V: CostVal> {
    chosen: &'a mut [usize],
    chosen_buf: &'a mut [usize],
    needed_buf: &'a mut [usize],
    in_needed: &'a mut [bool],
    visited: &'a mut [u32],
    acyc_stack: &'a mut [usize],
    frame_cls: &'a mut [usize],
    frame_next_cand: &'a mut [usize],
    frame_active: &'a mut [bool],
    frame_prev_needed: &'a mut [usize],
    cur_vals: &'a mut [V],
    best_choices: &'a mut [usize],
    best_vals: &'a mut [V],
}

/// Allocation-free iterative branch-and-bound kernel over a flat CSR e-graph and caller-owned
/// scratch slices (single production search core called by `extract_exact_dag` and
/// `extract_exact_dag_with`; zero heap allocation, zero `ExtractNode`/`Level` indirections).
/// Returns `Some(improved)` when proven optimal within `step_budget`, or `None` on budget
/// exhaustion, updating `scratch.best_choices` and `scratch.best_vals` in place.
fn search_exact_dag_csr<V, F>(
    csr: &DenseBnbCsr<'_>,
    can_prune: bool,
    root: usize,
    step_budget: usize,
    scratch: &mut DenseBnbScratch<'_, V>,
    mut price_vals: F,
) -> Option<bool>
where
    V: CostVal,
    F: FnMut(&[usize], &[usize], usize, &mut [V]),
{
    let num_classes = csr.num_classes;
    if num_classes == 0 || root >= num_classes {
        return Some(false);
    }
    let val_levels = scratch.best_vals.len();
    let max_arity = csr.max_arity;
    let mut improved = false;

    let mut steps = 1usize;
    if steps > step_budget {
        return None;
    }

    let mut init_i = 0usize;
    while init_i < num_classes {
        scratch.chosen[init_i] = UNCHOSEN;
        scratch.in_needed[init_i] = false;
        scratch.visited[init_i] = 0;
        init_i += 1;
    }
    scratch.needed_buf[0] = root;
    scratch.in_needed[root] = true;
    let mut chosen_len = 0usize;
    let mut needed_len = 1usize;
    let mut visit_epoch = 0u32;

    scratch.frame_cls[0] = root;
    scratch.frame_next_cand[0] = 0;
    scratch.frame_active[0] = false;
    scratch.frame_prev_needed[0] = 1;
    let mut frame_sp = 1usize;

    while frame_sp > 0 {
        let top_idx = frame_sp - 1;
        if scratch.frame_active[top_idx] {
            let prev_len = scratch.frame_prev_needed[top_idx];
            let mut d = 0usize;
            while d < max_arity && prev_len + d < needed_len {
                scratch.in_needed[scratch.needed_buf[prev_len + d]] = false;
                d += 1;
            }
            needed_len = prev_len;
            chosen_len -= 1;
            scratch.chosen[scratch.frame_cls[top_idx]] = UNCHOSEN;
            scratch.frame_active[top_idx] = false;
        }

        let cls = scratch.frame_cls[top_idx];
        let cand_start = csr.class_offsets[cls];
        let cand_len = csr.class_offsets[cls + 1] - cand_start;
        let cand_idx = scratch.frame_next_cand[top_idx];
        if cand_idx >= cand_len {
            frame_sp -= 1;
            continue;
        }
        scratch.frame_next_cand[top_idx] = cand_idx + 1;
        let nid = csr.sorted_nodes[cand_start + cand_idx];

        scratch.chosen[cls] = nid;
        scratch.chosen_buf[chosen_len] = nid;
        chosen_len += 1;

        let feasible = if csr.strictly_ordered_dag {
            true
        } else {
            is_partial_acyclic_dense(
                max_arity,
                csr.node_child_offsets,
                csr.node_children,
                cls,
                scratch.chosen,
                &mut visit_epoch,
                scratch.visited,
                scratch.acyc_stack,
            )
        };
        if !feasible {
            chosen_len -= 1;
            scratch.chosen[cls] = UNCHOSEN;
            if scratch.frame_next_cand[top_idx] >= cand_len {
                frame_sp -= 1;
            }
            continue;
        }

        if can_prune {
            price_vals(scratch.chosen, scratch.chosen_buf, chosen_len, scratch.cur_vals);
            if strictly_worse_vals_slice(scratch.cur_vals, scratch.best_vals, val_levels) {
                chosen_len -= 1;
                scratch.chosen[cls] = UNCHOSEN;
                if scratch.frame_next_cand[top_idx] >= cand_len {
                    frame_sp -= 1;
                }
                continue;
            }
        }

        let prev_needed_len = needed_len;
        let ch_start = csr.node_child_offsets[nid];
        let ch_end = csr.node_child_offsets[nid + 1];
        let mut chi = 0usize;
        while chi < max_arity && ch_start + chi < ch_end {
            let ch = csr.node_children[ch_start + chi];
            if scratch.chosen[ch] == UNCHOSEN && !scratch.in_needed[ch] {
                scratch.in_needed[ch] = true;
                scratch.needed_buf[needed_len] = ch;
                needed_len += 1;
            }
            chi += 1;
        }

        steps += 1;
        if steps > step_budget {
            return None;
        }

        // Find next undecided needed class (prefer smallest branching factor).
        let mut pick_cls = UNCHOSEN;
        let mut pick_branch = usize::MAX;
        let mut ni = 0usize;
        while ni < num_classes && ni < needed_len {
            let c = scratch.needed_buf[ni];
            if scratch.chosen[c] == UNCHOSEN {
                let deg = csr.class_offsets[c + 1] - csr.class_offsets[c];
                if deg < pick_branch {
                    pick_branch = deg;
                    pick_cls = c;
                    if deg <= 1 {
                        break;
                    }
                }
            }
            ni += 1;
        }

        if pick_cls != UNCHOSEN && pick_branch > 0 {
            scratch.frame_active[top_idx] = true;
            scratch.frame_prev_needed[top_idx] = prev_needed_len;
            scratch.frame_cls[frame_sp] = pick_cls;
            scratch.frame_next_cand[frame_sp] = 0;
            scratch.frame_active[frame_sp] = false;
            scratch.frame_prev_needed[frame_sp] = needed_len;
            frame_sp += 1;
        } else {
            if pick_cls == UNCHOSEN {
                if !can_prune {
                    price_vals(scratch.chosen, scratch.chosen_buf, chosen_len, scratch.cur_vals);
                }
                if cmp_vals_slice(scratch.cur_vals, scratch.best_vals, val_levels) == Ordering::Less
                {
                    // By invariant every chosen class was added via a live root-reachable edge and
                    // passed `is_partial_acyclic_dense` on insertion, so `chosen` is a complete
                    // acyclic DAG rooted at `root` whose exact node set is `&chosen_buf[..chosen_len]`.
                    let mut vi = 0usize;
                    while vi < val_levels {
                        scratch.best_vals[vi] = scratch.cur_vals[vi];
                        vi += 1;
                    }
                    let mut ci = 0usize;
                    while ci < num_classes {
                        scratch.best_choices[ci] = scratch.chosen[ci];
                        ci += 1;
                    }
                    improved = true;
                }
            }
            let mut d = 0usize;
            while d < max_arity && prev_needed_len + d < needed_len {
                scratch.in_needed[scratch.needed_buf[prev_needed_len + d]] = false;
                d += 1;
            }
            needed_len = prev_needed_len;
            chosen_len -= 1;
            scratch.chosen[cls] = UNCHOSEN;
            if scratch.frame_next_cand[top_idx] >= cand_len {
                frame_sp -= 1;
            }
        }
    }

    Some(improved)
}

/// Core iterative dense branch-and-bound solver: flattens `graph` into a contiguous CSR once,
/// allocates flat SoA scratch buffers once, and runs `search_exact_dag_csr`.
#[allow(clippy::too_many_arguments)]
fn extract_exact_dag_dense_core<V, C, F>(
    graph: &ExtractGraph,
    can_prune: bool,
    root: usize,
    step_budget: usize,
    mut best_choices: Vec<usize>,
    mut best_vals: Vec<V>,
    cmp_nodes: C,
    price_vals: F,
) -> Option<(Vec<usize>, Vec<V>, bool)>
where
    V: CostVal,
    C: Fn(usize, usize) -> Ordering,
    F: FnMut(&[usize], &[usize], usize, &mut [V]),
{
    let num_classes = graph.num_classes;
    if num_classes == 0 || root >= num_classes {
        return Some((best_choices, best_vals, false));
    }

    let num_nodes = graph.nodes.len();
    let max_class_size = graph.max_class_size;
    let max_arity = graph.max_arity;
    let mut total_edges = 0usize;
    let mut nid_i = 0usize;
    while nid_i < num_nodes {
        total_edges += graph.nodes[nid_i].unique_children.len();
        nid_i += 1;
    }
    let mut node_child_offsets = vec![0usize; num_nodes + 1];
    let mut node_children = Vec::with_capacity(total_edges);
    nid_i = 0;
    while nid_i < num_nodes {
        node_child_offsets[nid_i] = node_children.len();
        let chs = &graph.nodes[nid_i].unique_children;
        let mut ci = 0usize;
        while ci < max_arity && ci < chs.len() {
            node_children.push(chs[ci]);
            ci += 1;
        }
        nid_i += 1;
    }
    node_child_offsets[num_nodes] = node_children.len();

    let mut class_offsets = vec![0usize; num_classes + 1];
    let mut sorted_nodes = Vec::with_capacity(num_nodes);
    let mut cls_i = 0usize;
    while cls_i < num_classes {
        class_offsets[cls_i] = sorted_nodes.len();
        let members = &graph.class_nodes[cls_i];
        let mut mi = 0usize;
        while mi < max_class_size && mi < members.len() {
            let nid = members[mi];
            let ch_start = node_child_offsets[nid];
            let ch_end = node_child_offsets[nid + 1];
            if !contains_usize_bounded(&node_children[ch_start..ch_end], max_arity, cls_i) {
                sorted_nodes.push(nid);
            }
            mi += 1;
        }
        let start = class_offsets[cls_i];
        let end = sorted_nodes.len();
        heapsort_nodes(&mut sorted_nodes, start, end, max_class_size, &cmp_nodes);
        cls_i += 1;
    }
    class_offsets[num_classes] = sorted_nodes.len();

    let csr = DenseBnbCsr {
        num_classes,
        max_arity,
        strictly_ordered_dag: graph.strictly_ordered_dag,
        class_offsets: &class_offsets,
        sorted_nodes: &sorted_nodes,
        node_child_offsets: &node_child_offsets,
        node_children: &node_children,
    };
    let val_levels = best_vals.len();
    let mut chosen = vec![UNCHOSEN; num_classes];
    let mut chosen_buf = vec![0usize; num_classes];
    let mut needed_buf = vec![0usize; num_classes];
    let mut in_needed = vec![false; num_classes];
    let mut visited = vec![0u32; num_classes];
    let mut acyc_stack = vec![0usize; num_classes];
    let mut frame_cls = vec![0usize; num_classes];
    let mut frame_next_cand = vec![0usize; num_classes];
    let mut frame_active = vec![false; num_classes];
    let mut frame_prev_needed = vec![0usize; num_classes];
    let mut cur_vals = vec![V::default(); val_levels];
    let mut scratch = DenseBnbScratch {
        chosen: &mut chosen,
        chosen_buf: &mut chosen_buf,
        needed_buf: &mut needed_buf,
        in_needed: &mut in_needed,
        visited: &mut visited,
        acyc_stack: &mut acyc_stack,
        frame_cls: &mut frame_cls,
        frame_next_cand: &mut frame_next_cand,
        frame_active: &mut frame_active,
        frame_prev_needed: &mut frame_prev_needed,
        cur_vals: &mut cur_vals,
        best_choices: &mut best_choices,
        best_vals: &mut best_vals,
    };
    let improved = search_exact_dag_csr(&csr, can_prune, root, step_budget, &mut scratch, price_vals)?;
    Some((best_choices, best_vals, improved))
}

/// Exact multi-level DAG extraction for a concrete, verified monotone production objective
/// (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) that writes level values directly into
/// caller-owned `out_vals` with ZERO per-candidate heap allocation.
///
/// `can_prune` MUST ONLY be `true` when the concrete objective mathematically guarantees
/// `price_vals(partial)[i] <= price_vals(full)[i]` for every level `i` and every valid completion
/// `full ⊇ partial`.
#[allow(clippy::too_many_arguments)]
pub fn extract_exact_dag_monotone_slice<F, G>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    can_prune: bool,
    greedy_seed: ExtractionResult,
    price_vals: F,
    finalize_cost: G,
) -> Option<ExactExtraction>
where
    F: FnMut(&[usize], &[usize], usize, &mut [f64]),
    G: FnOnce(&BTreeMap<usize, usize>, &[usize]) -> MultiLevelCost,
{
    let mut seed_choices: Vec<usize> = vec![UNCHOSEN; graph.num_classes];
    for (&cls, &nid) in &greedy_seed.chosen_by_class {
        seed_choices[cls] = nid;
    }
    let flat = FlatGraphCosts::from_graph(graph);
    let val_levels = graph.num_levels.max(greedy_seed.total_cost.levels.len());
    let mut seed_vals = vec![0.0f64; val_levels];
    for (i, slot) in seed_vals.iter_mut().enumerate() {
        *slot = greedy_seed.total_cost.levels.get(i).map_or(0.0, Level::valued);
    }

    let Some((best_choices, _, improved)) = extract_exact_dag_dense_core(
        graph,
        can_prune,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        |a, b| flat.cmp_nodes(a, b),
        price_vals,
    ) else {
        let milp = build_milp_base(graph, root);
        return Some(ExactExtraction::NeedsExternalMilp {
            greedy_fallback: greedy_seed,
            milp,
        });
    };

    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = if improved {
        finalize_cost(&chosen_by_class, &chosen_nodes)
    } else {
        greedy_seed.total_cost
    };
    Some(ExactExtraction::Solved(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    }))
}

/// Exact multi-level DAG extraction with an unrestricted caller callback `price_nodes`.
///
/// Because an arbitrary callback is NOT guaranteed to be subset-monotone (e.g. a fusion discount
/// where a root+child pair prices cheaper than the root alone), branch-and-bound lower-bound
/// pruning is unconditionally disabled (`can_prune = false`). Concrete monotone production
/// objectives (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) call
/// `extract_exact_dag_monotone_slice` instead.
pub fn extract_exact_dag_with<F>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    greedy_seed: Option<ExtractionResult>,
    mut price_nodes: F,
) -> Option<ExactExtraction>
where
    F: FnMut(&[usize]) -> MultiLevelCost,
{
    let greedy = match greedy_seed {
        Some(seed) => seed,
        None => extract_greedy_dag_with(graph, root, &mut price_nodes)?,
    };
    let mut seed_choices: Vec<usize> = vec![UNCHOSEN; graph.num_classes];
    for (&cls, &nid) in &greedy.chosen_by_class {
        seed_choices[cls] = nid;
    }
    let flat = FlatGraphCosts::from_graph(graph);
    // Because pruning is disabled (`can_prune = false`), `search_exact_dag_csr` ONLY invokes the
    // callback on complete rooted acyclic DAGs. Compare full arbitrary-width `MultiLevelCost`s via
    // `cmp_exact` directly without truncating to `max(graph.num_levels, seed_width)`.
    let mut best_cost = greedy.total_cost.clone();
    let mut best_rank = u64::MAX;
    let seed_vals = vec![best_rank];

    let Some((best_choices, _, _improved)) = extract_exact_dag_dense_core(
        graph,
        false,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        |a, b| flat.cmp_nodes(a, b),
        |_chosen, nodes, len, out| {
            let c = price_nodes(&nodes[..len]);
            if c.cmp_exact(&best_cost) == Ordering::Less {
                best_cost = c;
                best_rank = best_rank.saturating_sub(1);
                out[0] = best_rank;
            } else {
                out[0] = best_rank;
            }
        },
    ) else {
        let milp = build_milp_base(graph, root);
        return Some(ExactExtraction::NeedsExternalMilp {
            greedy_fallback: greedy,
            milp,
        });
    };

    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    Some(ExactExtraction::Solved(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost: best_cost,
    }))
}

/// Exact multi-level DAG extraction using `ExtractGraph::price_chosen` (zero-allocation B&B loop
/// backed by `FlatGraphCosts` + `FlatPriceScratch`).
pub fn extract_exact_dag(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
) -> Option<ExactExtraction> {
    let greedy = extract_greedy_dag(graph, root)?;
    let mut seed_choices: Vec<usize> = vec![UNCHOSEN; graph.num_classes];
    for (&cls, &nid) in &greedy.chosen_by_class {
        seed_choices[cls] = nid;
    }
    let flat = FlatGraphCosts::from_graph(graph);
    let mut scratch = flat.new_scratch();
    let val_levels = graph.num_levels.max(greedy.total_cost.levels.len());
    let mut seed_vals = vec![0.0f64; val_levels];
    for (i, slot) in seed_vals.iter_mut().enumerate() {
        *slot = greedy.total_cost.levels.get(i).map_or(0.0, Level::valued);
    }
    let max_nodes = graph.num_classes;
    let Some((best_choices, _, improved)) = extract_exact_dag_dense_core(
        graph,
        flat.can_prune,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        |a, b| flat.cmp_nodes(a, b),
        |_chosen, nodes, len, out| flat.price_vals_into(&nodes[..len], max_nodes, &mut scratch, out),
    ) else {
        let milp = build_milp_base(graph, root);
        return Some(ExactExtraction::NeedsExternalMilp {
            greedy_fallback: greedy,
            milp,
        });
    };
    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = if improved {
        graph.price_chosen(&chosen_nodes)
    } else {
        greedy.total_cost
    };
    Some(ExactExtraction::Solved(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    }))
}

/// Checks that inserting a choice at `start_cls` does not close any cycle in the partial choice slice
/// using preallocated fixed-capacity scratch buffers and flat CSR adjacency (zero heap allocations
/// and zero per-node pointer chasing per B&B branch).
#[allow(clippy::too_many_arguments)]
fn is_partial_acyclic_dense(
    max_arity: usize,
    node_child_offsets: &[usize],
    node_children: &[usize],
    start_cls: usize,
    chosen: &[usize],
    visit_epoch: &mut u32,
    visited: &mut [u32],
    stack: &mut [usize],
) -> bool {
    let max_pops = visited.len();
    *visit_epoch = visit_epoch.wrapping_add(1);
    if *visit_epoch == 0 {
        let mut vi = 0usize;
        while vi < max_pops {
            visited[vi] = 0;
            vi += 1;
        }
        *visit_epoch = 1;
    }
    let epoch = *visit_epoch;
    let mut sp = 0usize;
    let start_nid = chosen[start_cls];
    if start_nid != UNCHOSEN {
        let ch_start = node_child_offsets[start_nid];
        let ch_end = node_child_offsets[start_nid + 1];
        let mut ci = 0usize;
        while ci < max_arity && ch_start + ci < ch_end {
            let ch = node_children[ch_start + ci];
            if ch == start_cls {
                return false;
            }
            if chosen[ch] != UNCHOSEN && visited[ch] != epoch {
                visited[ch] = epoch;
                stack[sp] = ch;
                sp += 1;
            }
            ci += 1;
        }
    }
    let mut pops = 0usize;
    while sp > 0 && pops < max_pops {
        pops += 1;
        sp -= 1;
        let cur = stack[sp];
        if cur == start_cls {
            return false;
        }
        let cur_nid = chosen[cur];
        if cur_nid != UNCHOSEN {
            let ch_start = node_child_offsets[cur_nid];
            let ch_end = node_child_offsets[cur_nid + 1];
            let mut ci = 0usize;
            while ci < max_arity && ch_start + ci < ch_end {
                let ch = node_children[ch_start + ci];
                if ch == start_cls {
                    return false;
                }
                if chosen[ch] != UNCHOSEN && visited[ch] != epoch {
                    visited[ch] = epoch;
                    stack[sp] = ch;
                    sp += 1;
                }
                ci += 1;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_level(v: f64) -> MultiLevelCost {
        MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        }
    }

    #[test]
    fn exact_beats_greedy_on_shared_node_diamond() {
        // Classic greedy-dag trap:
        // Root class 0 -> (class 1, class 2) [cost 0]
        // Shared class 3 -> leaf [cost 10]
        // Class 1 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Class 2 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Greedy picks direct leaf for both (7 + 7 = 14), missing shared class 3 (10 + 1 + 1 = 12)!
        let mut g = ExtractGraph::new(4, 1);
        g.add_node(0, "root", vec![1, 2], single_level(0.0));
        g.add_node(1, "direct1", vec![], single_level(7.0));
        g.add_node(1, "use_shared1", vec![3], single_level(1.0));
        g.add_node(2, "direct2", vec![], single_level(7.0));
        g.add_node(2, "use_shared2", vec![3], single_level(1.0));
        g.add_node(3, "shared_heavy", vec![], single_level(10.0));

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 14.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 12.0);
        assert!(greedy.total_cost.is_dearer_than(&exact.total_cost));
    }

    #[test]
    fn cyclic_egraph_breaks_cycles_cleanly() {
        // Class 0 <-> Class 1 cycle, with escape leaf in Class 1 (cost 5) and Class 0 (cost 20).
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "c0_to_c1", vec![1], single_level(2.0));
        g.add_node(0, "c0_leaf", vec![], single_level(20.0));
        g.add_node(1, "c1_to_c0", vec![0], single_level(1.0));
        g.add_node(1, "c1_leaf", vec![], single_level(5.0));

        let sccs = g.cyclic_class_sccs(0);
        assert_eq!(sccs.len(), 2);

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 7.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 7.0);

        let milp = build_milp_base(&g, 0);
        assert_eq!(milp.candidate_node_ids.len(), 4);
        assert_eq!(milp.num_order_vars, 2);
    }

    #[test]
    fn multi_level_fused_and_walk_costs_compose_from_rime_facts() {
        let h100 = PricedTarget::new(rime_facts::catalog::target_by_generation("sm90").unwrap()).unwrap();
        let w_cheap = Work {
            flops: 1e9,
            ..Work::default()
        };
        let w_dear = Work {
            flops: 4e9,
            ..Work::default()
        };
        let mut g = ExtractGraph::new(1, 2);
        g.add_node(0, "dear", vec![], MultiLevelCost::from_fused(&w_dear, &h100, 0.0));
        g.add_node(0, "cheap", vec![], MultiLevelCost::from_fused(&w_cheap, &h100, 0.0));

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 1000).unwrap() else {
            panic!("expected solved");
        };
        assert_eq!(exact.chosen_nodes, vec![1]);
    }

    #[test]
    fn dearer_respects_sub_tolerance_strict_ordering() {
        // Sub-tolerance level-0 improvement must never be flagged dearer via level 1:
        // a = (1 - 2^-25, 2), b = (1, 1): a is STRICTLY cheaper at level 0 so MUST NOT be dearer!
        let a = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0 - 2.0_f64.powi(-25)], 0.0, 0.0),
                Level::new(vec![2.0], 0.0, 0.0),
            ],
        };
        let b = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0], 0.0, 0.0),
                Level::new(vec![1.0], 0.0, 0.0),
            ],
        };
        assert_eq!(a.cmp_exact(&b), Ordering::Less);
        assert!(!a.is_dearer_than(&b));

        // When a is slightly higher within tolerance at level 0 and strictly higher at level 1,
        // is_dearer_than is true AND cmp_exact is Greater.
        let c = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0 + 2.0_f64.powi(-25)], 0.0, 0.0),
                Level::new(vec![2.0], 0.0, 0.0),
            ],
        };
        assert!(c.is_dearer_than(&b));
        assert_eq!(c.cmp_exact(&b), Ordering::Greater);
    }

    #[test]
    fn milp_base_upward_reachability_forbids_orphan_classes() {
        // Class 0 -> choice A (leaf 0, cost 1) OR choice B (child class 1, cost 2).
        // Class 1 -> leaf 1 (cost 0). An orphan selection y_0A=1 AND y_1=1 must violate upward row!
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "a", vec![], single_level(1.0));
        g.add_node(0, "b", vec![1], single_level(2.0));
        g.add_node(1, "orphan_leaf", vec![], single_level(0.0));
        let milp = build_milp_base(&g, 0);
        // Evaluate row residuals for y = [1 (0a), 0 (0b), 1 (1_leaf)]:
        let y = [1.0, 0.0, 1.0];
        let mut violated = false;
        for r in 0..milp.row_lower.len() {
            let mut sum = 0.0;
            for k in milp.row_indptr[r]..milp.row_indptr[r + 1] {
                let col = milp.row_indices[k];
                if col < y.len() {
                    sum += milp.row_data[k] * y[col];
                }
            }
            if sum < milp.row_lower[r] - 1e-9 || sum > milp.row_upper[r] + 1e-9 {
                violated = true;
            }
        }
        assert!(violated, "orphan selection must be infeasible under MILP base constraints");
    }

    #[test]
    fn exact_bnb_never_prunes_better_level0_despite_worse_level1_inside_1e12() {
        // Exact counterexample: incumbent (1.0, 1.0) vs candidate (1.0 - 2^-45, 2.0) with a
        // zero-cost descendant. Level 0 is strictly cheaper by 2^-45 (< 1e-12) so B&B MUST NOT
        // prune via level 1 even when seeded with (1.0, 1.0)!
        let two_level = |l0: f64, l1: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0), Level::new(vec![l1], 0.0, 0.0)],
        };
        let eps = 2.0_f64.powi(-45);
        let mut g = ExtractGraph::new(3, 2);
        let n_incumbent = g.add_node(0, "incumbent", vec![1], two_level(1.0, 1.0));
        let n_better = g.add_node(0, "better_l0", vec![2], two_level(1.0 - eps, 2.0));
        let n_leaf1 = g.add_node(1, "leaf1", vec![], two_level(0.0, 0.0));
        g.add_node(2, "leaf2", vec![], two_level(0.0, 0.0));

        // Seed B&B with the suboptimal incumbent (1.0, 1.0).
        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        seed_map.insert(1, n_leaf1);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent, n_leaf1],
            total_cost: two_level(1.0, 1.0),
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), |nodes| g.price_chosen(nodes)).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_better));
        assert_eq!(exact.total_cost.levels[0].valued(), 1.0 - eps);
        assert_eq!(exact.total_cost.levels[1].valued(), 2.0);

        // ExactSum order independence & subset monotonicity across extreme magnitude ratios.
        let vals = [1.0, 2.0_f64.powi(-53), 2.0_f64.powi(-53), 2.0_f64.powi(-53)];
        let mut fwd = ExactSum::new();
        for &v in &vals {
            fwd.add(v);
        }
        let mut rev = ExactSum::new();
        for &v in vals.iter().rev() {
            rev.add(v);
        }
        assert_eq!(fwd.finish(), rev.finish());
        assert!(fwd.finish() > 1.0);

        // Overflow beyond the 8-element inline buffer preserves exact Shewchuk cancellation
        // and order-independence with zero static cap.
        let wide = [
            1e240, 1e200, 1e160, 1e120, 1e80, 1e40, 1.0, 1e-40, 1e-80, 1e-120, 1e-160, -1e240,
            -1e200, -1e160, -1e120, -1e80, -1e40,
        ];
        let mut s_fwd = ExactSum::new();
        for &v in &wide {
            s_fwd.add(v);
        }
        let mut s_rev = ExactSum::new();
        for &v in wide.iter().rev() {
            s_rev.add(v);
        }
        assert_eq!(s_fwd.finish(), 1.0);
        assert_eq!(s_rev.finish(), 1.0);
    }

    #[test]
    fn exact_bnb_with_unrestricted_callback_never_prunes_fusion_discount() {
        // Exact non-monotone counterexample: incumbent leaf priced 1.0, alternate root priced 2.0
        // alone but 0.0 once combined with its child (fusion discount). Because `extract_exact_dag_with`
        // accepts an unrestricted callback, it MUST NOT prune using stored `graph.nodes[*].cost`!
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::new(2, 1);
        let n_incumbent = g.add_node(0, "incumbent_leaf", vec![], one(1.0));
        let n_alt_root = g.add_node(0, "alt_root", vec![1], one(2.0));
        let n_child = g.add_node(1, "child", vec![], one(0.0));

        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent],
            total_cost: one(1.0),
        };
        let price_fusion = |nodes: &[usize]| -> MultiLevelCost {
            if nodes.contains(&n_alt_root) && nodes.contains(&n_child) {
                one(0.0)
            } else if nodes.contains(&n_alt_root) {
                one(2.0)
            } else {
                one(1.0)
            }
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), price_fusion).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_alt_root));
        assert_eq!(exact.chosen_by_class.get(&1), Some(&n_child));
        assert_eq!(exact.total_cost.levels[0].valued(), 0.0);
    }

    #[test]
    fn exact_sum_handles_intermediate_overflow_near_f64_max_bit_exactly() {
        // Exact boundary counterexample:
        // M = f64::MAX = 2^1024 - 2^971, b = 2^970 - 2^917, c = 2^917 - 2^864.
        // Exact sum M + b + c = (2^1024 - 2^970) - 2^864 < overflow tie threshold (2^1024 - 2^970),
        // so exact IEEE-754 RNE rounds to `f64::MAX` in EVERY permutation, while adding +2^864 hits
        // the exact halfway tie (even target = +inf) and rounds to `+inf`.
        let m = f64::MAX;
        let p970 = f64::from_bits((1023u64 + 970) << 52);
        let p917 = f64::from_bits((1023u64 + 917) << 52);
        let p864 = f64::from_bits((1023u64 + 864) << 52);
        let b = p970 - p917;
        let c = p917 - p864;
        for perm in [
            [m, b, c],
            [m, c, b],
            [b, m, c],
            [b, c, m],
            [c, m, b],
            [c, b, m],
        ] {
            let mut acc = ExactSum::new();
            for v in perm {
                acc.add(v);
            }
            assert_eq!(acc.finish(), f64::MAX, "perm {perm:?} must round to f64::MAX");
            acc.add(p864);
            assert_eq!(acc.finish(), f64::INFINITY, "adding +2^864 must tie-to-even to +inf");
        }
        // Full cancellation across f64::MAX preserves subnormal residuals down to 2^-1074.
        let sub = f64::from_bits(1);
        let mut cancel = ExactSum::new();
        cancel.add(m);
        cancel.add(sub);
        cancel.add(-m);
        assert_eq!(cancel.finish().to_bits(), sub.to_bits());
    }

    #[test]
    fn flat_graph_costs_match_price_chosen_exact() {
        let mut g = ExtractGraph::new(3, 2);
        let n0 = g.add_node(
            0,
            "r",
            vec![1, 2],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![1.0, 0.25], 0.5, 0.125),
                    Level::new(vec![2.0], 0.0, 0.0),
                ],
            },
        );
        let n1 = g.add_node(
            1,
            "a",
            vec![],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![0.5, 1.75], 2.5, 0.25),
                    Level::new(vec![0.5], 0.0, 0.5),
                ],
            },
        );
        let n2 = g.add_node(
            2,
            "b",
            vec![],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![2.0_f64.powi(-45), 0.1], 0.0, 0.0),
                    Level::new(vec![3.0], 4.0, 0.0),
                ],
            },
        );
        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        let mut vals = [0.0f64; 2];
        for subset in [&[n0][..], &[n0, n1][..], &[n0, n1, n2][..], &[n2, n0, n1][..]] {
            let expected = g.price_chosen(subset);
            flat.price_vals_into(subset, g.nodes.len(), &mut scratch, &mut vals);
            assert_eq!(vals[0], expected.levels[0].valued());
            assert_eq!(vals[1], expected.levels[1].valued());
        }
    }
    #[test]
    fn flat_graph_costs_price_vals_exact_sum_dyadic_exhaustive() {
        let eps = f64::from_bits((1023u64 - 45) << 52);
        assert_eq!(eps.to_bits(), 2.0_f64.powi(-45).to_bits());
        assert_eq!(
            f64::from_bits((1023u64 - 25) << 52).to_bits(),
            2.0_f64.powi(-25).to_bits()
        );
        let two = |l0: f64, l1: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0), Level::new(vec![l1], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(4, 6, 2);
        g.add_node(0, "r", vec![1, 2], two(0.0, 0.0));
        g.add_node(1, "d1", vec![], two(1.0 - 3.0 * eps, 7.0));
        g.add_node(1, "u1", vec![3], two(1.0 - 2.0 * eps, 5.0));
        g.add_node(2, "d2", vec![], two(1.0 - 1.0 * eps, 3.0));
        g.add_node(2, "u2", vec![3], two(1.0, 15.0));
        g.add_node(3, "s", vec![], two(3.0 * eps, 11.0));
        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        let mut out = [0.0f64; 2];
        for k in 1..=4usize {
            for a in 0..6usize {
                for b in 0..6usize {
                    for c in 0..6usize {
                        let seq = [a, b, c, (a + b + c) % 6];
                        flat.price_vals_into(&seq[..k], 4, &mut scratch, &mut out);
                        let mut ref0 = 0.0f64;
                        let mut ref1 = 0.0f64;
                        for &nid in &seq[..k] {
                            ref0 += flat.node_summed[nid * 2];
                            ref1 += flat.node_summed[nid * 2 + 1];
                        }
                        assert_eq!(out[0].to_bits(), ref0.to_bits(), "l0 mismatch k={k} seq={:?}", &seq[..k]);
                        assert_eq!(out[1].to_bits(), ref1.to_bits(), "l1 mismatch k={k} seq={:?}", &seq[..k]);
                    }
                }
            }
        }
    }

    #[test]
    fn unrestricted_callback_skips_partial_assignments_and_preserves_extra_levels() {
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(2, 3, 1);
        g.add_node(0, "leaf", vec![], one(1.0));
        g.add_node(0, "pair_root", vec![1], one(10.0));
        g.add_node(1, "child", vec![], one(10.0));

        let mut seed_by_class = BTreeMap::new();
        seed_by_class.insert(0, 0);
        let seed = ExtractionResult {
            chosen_by_class: seed_by_class,
            chosen_nodes: vec![0],
            total_cost: MultiLevelCost {
                levels: vec![
                    Level::new(vec![1.0], 0.0, 0.0),
                    Level::new(vec![5.0], 0.0, 0.0),
                ],
            },
        };
        let mut saw_partial = false;
        let out = extract_exact_dag_with(&g, 0, 1000, Some(seed), |nodes| {
            let has_root1 = nodes.contains(&1);
            let has_child = nodes.contains(&2);
            if has_root1 && !has_child {
                saw_partial = true;
            }
            if has_root1 && has_child {
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![1.0], 0.0, 0.0),
                        Level::new(vec![5.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![], 0.0, -1.0),
                    ],
                }
            } else {
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![1.0], 0.0, 0.0),
                        Level::new(vec![5.0], 0.0, 0.0),
                    ],
                }
            }
        })
        .expect("extraction succeeds");
        assert!(!saw_partial, "unrestricted callback must not be called on partial DAGs");
        match out {
            ExactExtraction::Solved(res) => {
                assert_eq!(res.chosen_by_class.get(&0), Some(&1));
                assert_eq!(res.chosen_by_class.get(&1), Some(&2));
                assert_eq!(res.total_cost.levels.len(), 4);
                assert_eq!(res.total_cost.levels[3].valued(), -1.0);
            }
            ExactExtraction::NeedsExternalMilp { .. } => panic!("expected Solved"),
        }

        let mut scratch = ExactSum::new();
        let mut s1 = ExactSum::new();
        s1.add(f64::MAX);
        s1.add(f64::MAX);
        s1.add(-f64::MAX);
        s1.add(-f64::MAX);
        s1.add(42.5);
        assert_eq!(s1.finish_with_scratch(&mut scratch), 42.5);
        assert_eq!(s1.finish(), 42.5);

        let mut s2 = ExactSum::new();
        s2.add(f64::MAX);
        s2.add(-1.0e290);
        assert_eq!(s2.finish_with_scratch(&mut scratch), s2.finish());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `check_acyclic_dense` on 4-class branching/diamond graphs (outdegree up to 2):
    /// rejects every reachable cycle and accepts every valid DAG with exact reachability.
    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_acyclic_dense_rejects_cycles_and_accepts_branching_dags() {
        // Class 0 has 2 outgoing edges (branching root -> c0a, c0b).
        // Classes 1, 2, 3 each have 0 or 1 outgoing edge (can form diamonds AND cycles).
        let c0a: usize = kani::any();
        let c0b: usize = kani::any();
        let c1: usize = kani::any();
        let c2: usize = kani::any();
        let c3: usize = kani::any();
        let has1: bool = kani::any();
        let has2: bool = kani::any();
        let has3: bool = kani::any();
        kani::assume(c0a < 4 && c0b < 4 && c1 < 4 && c2 < 4 && c3 < 4);

        let adj0 = [c0a, c0b];
        let adj1 = [c1];
        let adj2 = [c2];
        let adj3 = [c3];
        let empty: [usize; 0] = [];
        let children_of: [&[usize]; 4] = [
            &adj0[..],
            if has1 { &adj1[..] } else { &empty[..] },
            if has2 { &adj2[..] } else { &empty[..] },
            if has3 { &adj3[..] } else { &empty[..] },
        ];
        let present = [true; 4];

        // Ground-truth transitive reachability matrix via Floyd-Warshall (4 vertices).
        let mut adj = [[false; 4]; 4];
        adj[0][c0a] = true;
        adj[0][c0b] = true;
        if has1 {
            adj[1][c1] = true;
        }
        if has2 {
            adj[2][c2] = true;
        }
        if has3 {
            adj[3][c3] = true;
        }
        let mut reach_mat = adj;
        let mut k = 0usize;
        while k < 4 {
            let mut i = 0usize;
            while i < 4 {
                let mut j = 0usize;
                while j < 4 {
                    if reach_mat[i][k] && reach_mat[k][j] {
                        reach_mat[i][j] = true;
                    }
                    j += 1;
                }
                i += 1;
            }
            k += 1;
        }
        let mut reachable_gt = [false; 4];
        reachable_gt[0] = true;
        let mut v = 0usize;
        while v < 4 {
            if reach_mat[0][v] {
                reachable_gt[v] = true;
            }
            v += 1;
        }
        let mut has_reachable_cycle = false;
        let mut u = 0usize;
        while u < 4 {
            if reachable_gt[u] && reach_mat[u][u] {
                has_reachable_cycle = true;
            }
            u += 1;
        }

        let res = check_acyclic_dense(4, 0, &children_of, &present);
        assert_eq!(res.is_none(), has_reachable_cycle);
        if let Some(reach) = res {
            let mut idx = 0usize;
            while idx < 4 {
                assert_eq!(reach[idx], reachable_gt[idx]);
                idx += 1;
            }
        }
    }

    /// Proves compositional pricing equivalence: on the 4-class diamond graph's `2^-45` dyadic
    /// level-0 costs, `FlatGraphCosts::price_vals_into` (running real `ExactSum` + scratch reuse
    /// Proves compositional pricing equivalence for the `2^-45`-scaled cost domain of the 4-class
    /// diamond graph: `FlatGraphCosts::price_vals_into` (including dirty scratch reuse) matches an
    /// independent exact integer-numerator mathematical oracle computed directly from the raw
    /// symbolic inputs (NOT `flat.node_summed`) bit-for-bit across every sequence of length `1..=4`.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(8)]
    fn kani_flat_graph_costs_price_vals_exact_sum_matches_dyadic() {
        // Exact IEEE-754 binary64 constant 2^-45 (avoids CBMC's over-approximated `powif64` stub).
        const EPS_2M45: f64 = f64::from_bits((1023u64 - 45) << 52);
        const SCALE: u64 = 1u64 << 45;
        const ONE_MINUS: [f64; 4] = [
            1.0,
            1.0 - EPS_2M45,
            1.0 - 2.0 * EPS_2M45,
            1.0 - 3.0 * EPS_2M45,
        ];
        const SH_VALS: [f64; 4] = [0.0, EPS_2M45, 2.0 * EPS_2M45, 3.0 * EPS_2M45];
        let d1_eps: usize = kani::any();
        let u1_eps: usize = kani::any();
        let d2_eps: usize = kani::any();
        let u2_eps: usize = kani::any();
        let sh_eps: usize = kani::any();
        kani::assume(d1_eps < 4 && u1_eps < 4 && d2_eps < 4 && u2_eps < 4 && sh_eps < 4);

        let one = |l0: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(4, 6, 1);
        g.add_node(0, "", vec![1, 2], one(0.0));
        g.add_node(1, "", vec![], one(ONE_MINUS[d1_eps]));
        g.add_node(1, "", vec![3], one(ONE_MINUS[u1_eps]));
        g.add_node(2, "", vec![], one(ONE_MINUS[d2_eps]));
        g.add_node(2, "", vec![3], one(ONE_MINUS[u2_eps]));
        g.add_node(3, "", vec![], one(SH_VALS[sh_eps]));

        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        // Pre-dirty `scratch` with concrete non-zero state to prove `reset_bounded` clears it.
        scratch.summed_acc[0].add_bounded(1.5, 0);

        let k: usize = kani::any();
        let n0: usize = kani::any();
        let n1: usize = kani::any();
        let n2: usize = kani::any();
        let n3: usize = kani::any();
        kani::assume(k >= 1 && k <= 4);
        kani::assume(n0 < 6 && n1 < 6 && n2 < 6 && n3 < 6);
        let seq = [n0, n1, n2, n3];
        let mut out = [0.0f64; 1];
        flat.price_vals_into(&seq[..k], 4, &mut scratch, &mut out);

        // Independent exact integer-numerator oracle over raw inputs (zero reliance on `flat.node_summed`).
        let raw_nums: [u64; 6] = [
            0,
            SCALE - (d1_eps as u64),
            SCALE - (u1_eps as u64),
            SCALE - (d2_eps as u64),
            SCALE - (u2_eps as u64),
            sh_eps as u64,
        ];
        let mut num_sum = 0u64;
        let mut i = 0usize;
        while i < 4 && i < k {
            num_sum += raw_nums[seq[i]];
            i += 1;
        }
        let expected = (num_sum as f64) * EPS_2M45;
        assert_eq!(out[0].to_bits(), expected.to_bits());
    }

    /// Proves compositional pricing equivalence for the integer cost domain (`0..=15`) of the
    /// 4-class diamond graph: `FlatGraphCosts::price_vals_into` matches an independent integer
    /// mathematical oracle over the raw symbolic inputs (NOT `flat.node_summed`) bit-for-bit.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(8)]
    fn kani_flat_graph_costs_price_vals_exact_sum_matches_int() {
        let d1: u8 = kani::any();
        let u1: u8 = kani::any();
        let d2: u8 = kani::any();
        let u2: u8 = kani::any();
        let sh: u8 = kani::any();
        kani::assume(d1 <= 15 && u1 <= 15 && d2 <= 15 && u2 <= 15 && sh <= 15);

        let one = |v: u8| MultiLevelCost {
            levels: vec![Level::new(vec![v as f64], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(4, 6, 1);
        g.add_node(0, "", vec![1, 2], one(0));
        g.add_node(1, "", vec![], one(d1));
        g.add_node(1, "", vec![3], one(u1));
        g.add_node(2, "", vec![], one(d2));
        g.add_node(2, "", vec![3], one(u2));
        g.add_node(3, "", vec![], one(sh));

        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        scratch.summed_acc[0].add_bounded(3.5, 0);

        let k: usize = kani::any();
        let n0: usize = kani::any();
        let n1: usize = kani::any();
        let n2: usize = kani::any();
        let n3: usize = kani::any();
        kani::assume(k >= 1 && k <= 4);
        kani::assume(n0 < 6 && n1 < 6 && n2 < 6 && n3 < 6);
        let seq = [n0, n1, n2, n3];
        let mut out = [0.0f64; 1];
        flat.price_vals_into(&seq[..k], 4, &mut scratch, &mut out);

        // Independent exact integer oracle over raw inputs (zero reliance on `flat.node_summed`).
        let raw_ints: [u64; 6] = [0, d1 as u64, u1 as u64, d2 as u64, u2 as u64, sh as u64];
        let mut int_sum = 0u64;
        let mut i = 0usize;
        while i < 4 && i < k {
            int_sum += raw_ints[seq[i]];
            i += 1;
        }
        assert_eq!(out[0].to_bits(), (int_sum as f64).to_bits());
    }

    /// Proves that `FlatGraphCosts::price_vals_into` preserves sub-ULP rounding residuals across
    /// node-to-flat conversion and matches exact IEEE-754 RNE of `1.0 + (a + b) * 2^-53` in ALL 6
    /// node permutations (where naive left-to-right `f64` addition loses `2^-53` residuals!).
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(6)]
    fn kani_flat_graph_costs_price_vals_rounding_residual_exact() {
        const EPS_2M53: f64 = f64::from_bits((1023u64 - 53) << 52);
        const EPS_2M52: f64 = f64::from_bits((1023u64 - 52) << 52);
        let a: u8 = kani::any();
        let b: u8 = kani::any();
        let perm_idx: usize = kani::any();
        kani::assume(a <= 7 && b <= 7 && perm_idx < 6);

        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(3, 3, 1);
        g.add_node(0, "", vec![], one(1.0));
        g.add_node(1, "", vec![], one((a as f64) * EPS_2M53));
        g.add_node(2, "", vec![], one((b as f64) * EPS_2M53));

        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let seq = PERMS[perm_idx];
        let mut out = [0.0f64; 1];
        flat.price_vals_into(&seq, 3, &mut scratch, &mut out);

        // Exact RNE of `1.0 + s * 2^-53` (`s in 0..=14`): half-ULP ties (`s` odd) round to even ULP.
        let s = (a as u64) + (b as u64);
        let ulps = (s >> 1) + ((s & 1) & ((s >> 1) & 1));
        let expected = 1.0 + (ulps as f64) * EPS_2M52;
        assert_eq!(out[0].to_bits(), expected.to_bits());
    }

    /// Proves the exact `CostVal` order-isomorphism between non-NaN non-negative normalized IEEE-754
    /// `f64` values (`-0.0` normalized to `+0.0`, including subnormals, `2^-45` dyadic sums, and
    /// `+inf`) and `u64` bit/scaled representations.
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_f64_nonneg_order_matches_u64_bits() {
        let a_raw: f64 = kani::any();
        let b_raw: f64 = kani::any();
        kani::assume(!a_raw.is_nan() && !b_raw.is_nan() && a_raw >= 0.0 && b_raw >= 0.0);
        let a = if a_raw == 0.0 { 0.0 } else { a_raw };
        let b = if b_raw == 0.0 { 0.0 } else { b_raw };
        assert_eq!(f64::cmp_val(a, b), u64::cmp_val(a.to_bits(), b.to_bits()));
        assert_eq!(
            f64::strictly_worse_lb(a, b),
            u64::strictly_worse_lb(a.to_bits(), b.to_bits())
        );

        // Exact additive & order isomorphism for the 2^-45 dyadic sum domain `0..=4*2^45`:
        const EPS_2M45: f64 = f64::from_bits((1023u64 - 45) << 52);
        let m0: u64 = kani::any();
        let m1: u64 = kani::any();
        kani::assume(m0 <= (2u64 << 45) && m1 <= (2u64 << 45));
        let f0 = (m0 as f64) * EPS_2M45;
        let f1 = (m1 as f64) * EPS_2M45;
        let fsum = ((m0 + m1) as f64) * EPS_2M45;
        assert_eq!((f0 + f1).to_bits(), fsum.to_bits());
        assert_eq!(f64::cmp_val(f0, f1), u64::cmp_val(m0, m1));
        assert_eq!(f64::strictly_worse_lb(f0, f1), u64::strictly_worse_lb(m0, m1));
    }

    /// Independent Kani witness checker verifying that `best_choices` encodes a valid, rooted,
    /// closed, strictly acyclic DAG with exact root reachability (no dead/orphan classes) and
    /// independently recomputed cost matching `expected_cost`.
    fn assert_valid_dag_choice_and_cost<const N: usize, const L: usize>(
        csr: &DenseBnbCsr<'_>,
        root: usize,
        best_choices: &[usize; N],
        node_costs: &[[u64; L]],
        expected_cost: [u64; L],
    ) {
        assert!(best_choices[root] != UNCHOSEN);
        // 1. Every chosen class picks a candidate node belonging to that class.
        let mut c = 0usize;
        while c < N {
            let nid = best_choices[c];
            if nid != UNCHOSEN {
                let start = csr.class_offsets[c];
                let end = csr.class_offsets[c + 1];
                let mut found = false;
                let mut k = start;
                while k < end {
                    if csr.sorted_nodes[k] == nid {
                        found = true;
                    }
                    k += 1;
                }
                assert!(found, "chosen node does not belong to class");
            }
            c += 1;
        }
        // 2. Exact reachability, closure, and acyclicity via independent iterative 3-color DFS.
        let mut color = [0u8; N];
        let mut st_cls = [0usize; N];
        let mut st_idx = [0usize; N];
        color[root] = 1;
        st_cls[0] = root;
        st_idx[0] = 0;
        let mut sp = 1usize;
        let mut dfs_steps = 0usize;
        while sp > 0 && dfs_steps < N * 4 {
            dfs_steps += 1;
            let top = sp - 1;
            let u = st_cls[top];
            let nid = best_choices[u];
            assert!(nid != UNCHOSEN);
            let ch_start = csr.node_child_offsets[nid];
            let ch_end = csr.node_child_offsets[nid + 1];
            let idx = st_idx[top];
            if ch_start + idx < ch_end {
                st_idx[top] = idx + 1;
                let ch = csr.node_children[ch_start + idx];
                assert!(best_choices[ch] != UNCHOSEN, "chosen DAG missing child class");
                assert!(color[ch] != 1, "chosen DAG contains a cycle");
                if color[ch] == 0 {
                    color[ch] = 1;
                    st_cls[sp] = ch;
                    st_idx[sp] = 0;
                    sp += 1;
                }
            } else {
                color[u] = 2;
                sp -= 1;
            }
        }
        assert_eq!(sp, 0, "DFS did not finish");
        // 3. Exact reachability (no orphan chosen classes) + independent cost recomputation.
        let mut recomputed = [0u64; L];
        let mut ci = 0usize;
        while ci < N {
            let is_chosen = best_choices[ci] != UNCHOSEN;
            assert_eq!(color[ci] == 2, is_chosen, "chosen set must equal reachable set");
            if is_chosen {
                let nc = node_costs[best_choices[ci]];
                let mut li = 0usize;
                while li < L {
                    recomputed[li] += nc[li];
                    li += 1;
                }
            }
            ci += 1;
        }
        let mut li = 0usize;
        while li < L {
            assert_eq!(recomputed[li], expected_cost[li]);
            li += 1;
        }
    }

    /// Proves `heapsort_nodes` + `sift_down_nodes` produces a sorted permutation of `[0, 1, 2]`
    /// for ALL arbitrary `u16` costs without overflow or panic.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_heapsort_nodes_sorts_any_3_nodes() {
        let c0: u16 = kani::any();
        let c1: u16 = kani::any();
        let c2: u16 = kani::any();
        let costs = [c0, c1, c2];
        let mut nodes = [0usize, 1, 2];
        heapsort_nodes(&mut nodes, 0, 3, 3, &|a, b| {
            costs[a].cmp(&costs[b]).then_with(|| a.cmp(&b))
        });
        assert!(nodes[0] < 3 && nodes[1] < 3 && nodes[2] < 3);
        assert!(nodes[0] != nodes[1] && nodes[0] != nodes[2] && nodes[1] != nodes[2]);
        assert!(costs[nodes[0]] <= costs[nodes[1]]);
        assert!(costs[nodes[1]] <= costs[nodes[2]]);
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on the 1-level 4-class shared-diamond e-graph over ALL `u16^5` costs for any given
    /// candidate ordering `(c1, c2)`, proving BOTH optimal cost AND valid rooted acyclic DAG
    /// witness in `best_choices`.
    fn prove_branching_diamond_csr(c1: [usize; 2], c2: [usize; 2]) {
        let d1: u16 = kani::any();
        let u1: u16 = kani::any();
        let d2: u16 = kani::any();
        let u2: u16 = kani::any();
        let sh: u16 = kani::any();

        // Class 0: [0 -> {1, 2}]; Class 1: {1(leaf), 2(->{3})}; Class 2: {3(leaf), 4(->{3})}; Class 3: [5(leaf)].
        let class_offsets = [0usize, 1, 3, 5, 6];
        let sorted_nodes = [0usize, c1[0], c1[1], c2[0], c2[1], 5];
        let node_child_offsets = [0usize, 2, 2, 3, 3, 4, 4];
        let node_children = [1usize, 2, 3, 3];
        let csr = DenseBnbCsr {
            num_classes: 4,
            max_arity: 2,
            strictly_ordered_dag: true,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_cost = [0u64, d1 as u64, u1 as u64, d2 as u64, u2 as u64, sh as u64];
        let c_dd = (d1 as u64) + (d2 as u64);
        let mut chosen = [UNCHOSEN; 4];
        let mut chosen_buf = [0usize; 4];
        let mut needed_buf = [0usize; 4];
        let mut in_needed = [false; 4];
        let mut visited = [0u32; 4];
        let mut acyc_stack = [0usize; 4];
        let mut frame_cls = [0usize; 4];
        let mut frame_next_cand = [0usize; 4];
        let mut frame_active = [false; 4];
        let mut frame_prev_needed = [0usize; 4];
        let mut cur_vals = [0u64; 1];
        let mut best_choices = [0usize, 1, 3, UNCHOSEN];
        let mut best_vals = [c_dd];
        let mut scratch = DenseBnbScratch {
            chosen: &mut chosen,
            chosen_buf: &mut chosen_buf,
            needed_buf: &mut needed_buf,
            in_needed: &mut in_needed,
            visited: &mut visited,
            acyc_stack: &mut acyc_stack,
            frame_cls: &mut frame_cls,
            frame_next_cand: &mut frame_next_cand,
            frame_active: &mut frame_active,
            frame_prev_needed: &mut frame_prev_needed,
            cur_vals: &mut cur_vals,
            best_choices: &mut best_choices,
            best_vals: &mut best_vals,
        };
        search_exact_dag_csr(&csr, true, 0, 128, &mut scratch, |_chosen, nodes, len, out| {
            let mut s = 0u64;
            let mut i = 0usize;
            while i < 4 && i < len {
                s += node_cost[nodes[i]];
                i += 1;
            }
            out[0] = s;
        })
        .expect("small 4-class diamond must solve within budget");

        let c_ds = (d1 as u64) + (u2 as u64) + (sh as u64);
        let c_sd = (u1 as u64) + (d2 as u64) + (sh as u64);
        let c_ss = (u1 as u64) + (u2 as u64) + (sh as u64);
        let gt_min = c_dd.min(c_ds).min(c_sd).min(c_ss);
        assert_eq!(best_vals[0], gt_min);
        let node_costs_1: [[u64; 1]; 6] = [
            [node_cost[0]],
            [node_cost[1]],
            [node_cost[2]],
            [node_cost[3]],
            [node_cost[4]],
            [node_cost[5]],
        ];
        assert_valid_dag_choice_and_cost(&csr, 0, &best_choices, &node_costs_1, [gt_min]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_d1_d2() {
        prove_branching_diamond_csr([1, 2], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_d1_u2() {
        prove_branching_diamond_csr([1, 2], [4, 3]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_u1_d2() {
        prove_branching_diamond_csr([2, 1], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_u1_u2() {
        prove_branching_diamond_csr([2, 1], [4, 3]);
    }

    /// Proves the monotonicity invariant required by `extract_exact_dag`'s branch-and-bound
    /// pruning: adding any non-negative node cost never reduces `Level::valued` or `MultiLevelCost`.
    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_cost_monotonicity() {
        let a0: u8 = kani::any();
        let a1: u8 = kani::any();
        let ap: u8 = kani::any();
        let aa: u8 = kani::any();
        let b0: u8 = kani::any();
        let b1: u8 = kani::any();
        let bp: u8 = kani::any();
        let ba: u8 = kani::any();

        let ca = MultiLevelCost {
            levels: vec![Level::new(vec![a0 as f64, a1 as f64], ap as f64, aa as f64)],
        };
        let cb = MultiLevelCost {
            levels: vec![Level::new(vec![b0 as f64, b1 as f64], bp as f64, ba as f64)],
        };
        let csum = ca.add_cost(&cb);
        assert!(csum.levels[0].valued() >= ca.levels[0].valued());
        assert!(csum.levels[0].valued() >= cb.levels[0].valued());
        assert!(csum.cmp_exact(&ca) != Ordering::Less);
        assert!(csum.cmp_exact(&cb) != Ordering::Less);
    }

    /// Proves that `is_dearer_than` strictly implies `cmp_exact == Ordering::Greater` across
    /// 2-level lexicographic costs INCLUDING sub-`1e-6` fractional perturbations (e.g. `1 +/- 2^-25`)
    /// and rate-derived prices.
    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_dearer_implies_greater() {
        // Test fractional perturbations down to 2^-25 around base scale `1.0`, plus `+inf`.
        let base_a: u8 = kani::any();
        let base_b: u8 = kani::any();
        let frac_a: i8 = kani::any();
        let frac_b: i8 = kani::any();
        let a1: u8 = kani::any();
        let b1: u8 = kani::any();
        let a0_inf: bool = kani::any();
        let b0_inf: bool = kani::any();
        kani::assume(base_a <= 4 && base_b <= 4);
        kani::assume(frac_a >= -4 && frac_a <= 4 && frac_b >= -4 && frac_b <= 4);

        const STEP_2M25: f64 = f64::from_bits((1023u64 - 25) << 52); // 2.98e-8 << FEASIBLE_SLACK (1e-6)!
        let step = STEP_2M25;
        let va0 = if a0_inf {
            f64::INFINITY
        } else {
            ((base_a as f64) + (frac_a as f64) * step).max(0.0)
        };
        let vb0 = if b0_inf {
            f64::INFINITY
        } else {
            ((base_b as f64) + (frac_b as f64) * step).max(0.0)
        };
        let ca = MultiLevelCost {
            levels: vec![
                Level::new(vec![va0], 0.0, 0.0),
                Level::new(vec![a1 as f64], 0.0, 0.0),
            ],
        };
        let cb = MultiLevelCost {
            levels: vec![
                Level::new(vec![vb0], 0.0, 0.0),
                Level::new(vec![b1 as f64], 0.0, 0.0),
            ],
        };
        if ca.is_dearer_than(&cb) {
            assert_eq!(ca.cmp_exact(&cb), Ordering::Greater);
        }
    }

    /// Proves directly on the SINGLE production slice predicate `strictly_worse_vals_slice` that
    /// across arbitrary 3-level symbolic `f64` costs (including `+inf` and sub-`1e-12` `2^-45`
    /// perturbations), whenever `partial[i] <= full[i]` at every level,
    /// `strictly_worse_vals_slice(&partial, &best, 3)` strictly implies `full > best` under an
    /// independent 3-level lexicographic tuple comparison.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_multilevel_lower_bound_pruning_soundness() {
        let p0: f64 = kani::any();
        let p1: f64 = kani::any();
        let p2: f64 = kani::any();
        let f0: f64 = kani::any();
        let f1: f64 = kani::any();
        let f2: f64 = kani::any();
        let b0: f64 = kani::any();
        let b1: f64 = kani::any();
        let b2: f64 = kani::any();
        kani::assume(!p0.is_nan() && !p1.is_nan() && !p2.is_nan());
        kani::assume(!f0.is_nan() && !f1.is_nan() && !f2.is_nan());
        kani::assume(!b0.is_nan() && !b1.is_nan() && !b2.is_nan());
        kani::assume(p0 >= 0.0 && p1 >= 0.0 && p2 >= 0.0);
        kani::assume(b0 >= 0.0 && b1 >= 0.0 && b2 >= 0.0);
        kani::assume(f0 >= p0 && f1 >= p1 && f2 >= p2);

        let partial = [p0, p1, p2];
        let best = [b0, b1, b2];
        if strictly_worse_vals_slice(&partial, &best, 3) {
            let full_gt_best = (f0 > b0)
                || (f0 == b0 && f1 > b1)
                || (f0 == b0 && f1 == b1 && f2 > b2);
            assert!(full_gt_best);
        }
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on the 2-level 4-class shared-diamond e-graph with exact `2^-45`-scaled level-0 gaps
    /// (`2^45 - k`, `k in 0..=3`) and arbitrary `u16` level-1 tiebreaks across any candidate order,
    /// checked against an independent native lex-tuple oracle AND `assert_valid_dag_choice_and_cost`.
    fn prove_two_level_diamond_csr(c1: [usize; 2], c2: [usize; 2]) {
        const SCALE: u64 = 1u64 << 45;
        let d1_eps: u8 = kani::any();
        let u1_eps: u8 = kani::any();
        let d2_eps: u8 = kani::any();
        let u2_eps: u8 = kani::any();
        let sh_eps: u8 = kani::any();
        let d1_l1: u16 = kani::any();
        let u1_l1: u16 = kani::any();
        let d2_l1: u16 = kani::any();
        let u2_l1: u16 = kani::any();
        let sh_l1: u16 = kani::any();
        kani::assume(d1_eps <= 3 && u1_eps <= 3 && d2_eps <= 3 && u2_eps <= 3 && sh_eps <= 3);

        let v_d1 = SCALE - (d1_eps as u64);
        let v_u1 = SCALE - (u1_eps as u64);
        let v_d2 = SCALE - (d2_eps as u64);
        let v_u2 = SCALE - (u2_eps as u64);
        let v_sh = sh_eps as u64;

        let class_offsets = [0usize, 1, 3, 5, 6];
        let sorted_nodes = [0usize, c1[0], c1[1], c2[0], c2[1], 5];
        let node_child_offsets = [0usize, 2, 2, 3, 3, 4, 4];
        let node_children = [1usize, 2, 3, 3];
        let csr = DenseBnbCsr {
            num_classes: 4,
            max_arity: 2,
            strictly_ordered_dag: true,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_vals: [[u64; 2]; 6] = [
            [0, 0],
            [v_d1, d1_l1 as u64],
            [v_u1, u1_l1 as u64],
            [v_d2, d2_l1 as u64],
            [v_u2, u2_l1 as u64],
            [v_sh, sh_l1 as u64],
        ];
        let mut chosen = [UNCHOSEN; 4];
        let mut chosen_buf = [0usize; 4];
        let mut needed_buf = [0usize; 4];
        let mut in_needed = [false; 4];
        let mut visited = [0u32; 4];
        let mut acyc_stack = [0usize; 4];
        let mut frame_cls = [0usize; 4];
        let mut frame_next_cand = [0usize; 4];
        let mut frame_active = [false; 4];
        let mut frame_prev_needed = [0usize; 4];
        let mut cur_vals = [0u64; 2];
        let mut best_choices = [0usize, 1, 3, UNCHOSEN];
        let mut best_vals = [v_d1 + v_d2, (d1_l1 as u64) + (d2_l1 as u64)];
        let mut scratch = DenseBnbScratch {
            chosen: &mut chosen,
            chosen_buf: &mut chosen_buf,
            needed_buf: &mut needed_buf,
            in_needed: &mut in_needed,
            visited: &mut visited,
            acyc_stack: &mut acyc_stack,
            frame_cls: &mut frame_cls,
            frame_next_cand: &mut frame_next_cand,
            frame_active: &mut frame_active,
            frame_prev_needed: &mut frame_prev_needed,
            cur_vals: &mut cur_vals,
            best_choices: &mut best_choices,
            best_vals: &mut best_vals,
        };
        search_exact_dag_csr(&csr, true, 0, 128, &mut scratch, |_chosen, nodes, len, out| {
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            let mut i = 0usize;
            while i < 4 && i < len {
                let nv = node_vals[nodes[i]];
                s0 += nv[0];
                s1 += nv[1];
                i += 1;
            }
            out[0] = s0;
            out[1] = s1;
        })
        .expect("2-level 4-class diamond must solve within budget");

        // Independent native lex-tuple oracle (never reuses `cmp_vals_slice`).
        let dags: [(u64, u64); 4] = [
            (v_d1 + v_d2, (d1_l1 as u64) + (d2_l1 as u64)),
            (
                v_d1 + v_u2 + v_sh,
                (d1_l1 as u64) + (u2_l1 as u64) + (sh_l1 as u64),
            ),
            (
                v_u1 + v_d2 + v_sh,
                (u1_l1 as u64) + (d2_l1 as u64) + (sh_l1 as u64),
            ),
            (
                v_u1 + v_u2 + v_sh,
                (u1_l1 as u64) + (u2_l1 as u64) + (sh_l1 as u64),
            ),
        ];
        let mut gt_best = dags[0];
        let mut di = 1usize;
        while di < 4 {
            if dags[di] < gt_best {
                gt_best = dags[di];
            }
            di += 1;
        }
        assert_eq!((best_vals[0], best_vals[1]), gt_best);
        assert_valid_dag_choice_and_cost(
            &csr,
            0,
            &best_choices,
            &node_vals,
            [gt_best.0, gt_best.1],
        );
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_d1_d2() {
        prove_two_level_diamond_csr([1, 2], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_d1_u2() {
        prove_two_level_diamond_csr([1, 2], [4, 3]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_u1_d2() {
        prove_two_level_diamond_csr([2, 1], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_u1_u2() {
        prove_two_level_diamond_csr([2, 1], [4, 3]);
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on a cyclic 3-class e-graph (`0 <-> 1` and `0 -> 1 -> 2 -> 0`, forcing
    /// `strictly_ordered_dag == false` and exercising `is_partial_acyclic_dense`) over ALL `u16`
    /// node costs and ALL 24 candidate permutations (`2! * 3! * 2!`, partitioned across 4 harnesses
    /// via symbolic `(p1_off in 0..3, swap2 in {false, true})`), verifying BOTH optimal cost AND
    /// valid rooted acyclic DAG witness in `best_choices`.
    fn prove_cyclic_egraph_csr(c0: [usize; 2], perm1_base: usize) {
        const P1: [[usize; 3]; 6] = [
            [2, 3, 4],
            [2, 4, 3],
            [3, 2, 4],
            [3, 4, 2],
            [4, 2, 3],
            [4, 3, 2],
        ];
        let p1_off: usize = kani::any();
        let swap2: bool = kani::any();
        kani::assume(p1_off < 3);
        let c1 = P1[perm1_base + p1_off];
        let c2 = if swap2 { [6, 5] } else { [5, 6] };

        let c0_leaf: u16 = kani::any();
        let c0_1: u16 = kani::any();
        let c1_0: u16 = kani::any();
        let c1_leaf: u16 = kani::any();
        let c1_2: u16 = kani::any();
        let c2_0: u16 = kani::any();
        let c2_leaf: u16 = kani::any();

        // Node 0(cls0): [], Node 1(cls0): [1], Node 2(cls1): [0] (cycle), Node 3(cls1): [],
        // Node 4(cls1): [2], Node 5(cls2): [0] (cycle), Node 6(cls2): [].
        let class_offsets = [0usize, 2, 5, 7];
        let sorted_nodes = [c0[0], c0[1], c1[0], c1[1], c1[2], c2[0], c2[1]];
        let node_child_offsets = [0usize, 0, 1, 2, 2, 3, 4, 4];
        let node_children = [1usize, 0, 2, 0];
        let csr = DenseBnbCsr {
            num_classes: 3,
            max_arity: 1,
            strictly_ordered_dag: false,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_cost = [
            c0_leaf as u64,
            c0_1 as u64,
            c1_0 as u64,
            c1_leaf as u64,
            c1_2 as u64,
            c2_0 as u64,
            c2_leaf as u64,
        ];
        let mut chosen = [UNCHOSEN; 3];
        let mut chosen_buf = [0usize; 3];
        let mut needed_buf = [0usize; 3];
        let mut in_needed = [false; 3];
        let mut visited = [0u32; 3];
        let mut acyc_stack = [0usize; 3];
        let mut frame_cls = [0usize; 3];
        let mut frame_next_cand = [0usize; 3];
        let mut frame_active = [false; 3];
        let mut frame_prev_needed = [0usize; 3];
        let mut cur_vals = [0u64; 1];
        let mut best_choices = [0usize, UNCHOSEN, UNCHOSEN];
        let mut best_vals = [c0_leaf as u64];
        let mut scratch = DenseBnbScratch {
            chosen: &mut chosen,
            chosen_buf: &mut chosen_buf,
            needed_buf: &mut needed_buf,
            in_needed: &mut in_needed,
            visited: &mut visited,
            acyc_stack: &mut acyc_stack,
            frame_cls: &mut frame_cls,
            frame_next_cand: &mut frame_next_cand,
            frame_active: &mut frame_active,
            frame_prev_needed: &mut frame_prev_needed,
            cur_vals: &mut cur_vals,
            best_choices: &mut best_choices,
            best_vals: &mut best_vals,
        };
        search_exact_dag_csr(&csr, true, 0, 128, &mut scratch, |_chosen, nodes, len, out| {
            let mut s = 0u64;
            let mut i = 0usize;
            while i < 3 && i < len {
                s += node_cost[nodes[i]];
                i += 1;
            }
            out[0] = s;
        })
        .expect("3-class cyclic graph must solve within budget");

        let dag0 = c0_leaf as u64;
        let dag1 = (c0_1 as u64) + (c1_leaf as u64);
        let dag2 = (c0_1 as u64) + (c1_2 as u64) + (c2_leaf as u64);
        let gt_min = dag0.min(dag1).min(dag2);
        assert_eq!(best_vals[0], gt_min);
        let node_costs_1: [[u64; 1]; 7] = [
            [node_cost[0]],
            [node_cost[1]],
            [node_cost[2]],
            [node_cost[3]],
            [node_cost[4]],
            [node_cost[5]],
            [node_cost[6]],
        ];
        assert_valid_dag_choice_and_cost(&csr, 0, &best_choices, &node_costs_1, [gt_min]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0l_p1_lo() {
        prove_cyclic_egraph_csr([0, 1], 0);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0l_p1_hi() {
        prove_cyclic_egraph_csr([0, 1], 3);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0e_p1_lo() {
        prove_cyclic_egraph_csr([1, 0], 0);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0e_p1_hi() {
        prove_cyclic_egraph_csr([1, 0], 3);
    }
}
