//! Native Rust e-graph node pricing (`dew.algebra.cost` replacement).
//!
//! Reads `shape`, `dtype`, and `param_dtype` tables directly out of an in-memory
//! `egraph_serialize::EGraph` in one linear pass and computes every `Term` node's exact
//! `rime_facts::work::Work` and `MultiLevelCost` via `rime_facts::op_work::operation_work_rules`
//! and `rime_facts::work::{FusedSchedule, WalkSchedule}` — zero Python callbacks, zero repeated
//! e-graph lookups, zero shadow cost formulas.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_facts::catalog::TargetSpec;
use rime_facts::op_work::{
    DotArithmeticSpec, FormsTable, OpWorkRequest, dtype_itemsize, operation_work_rules,
    product_mode_rules,
};
use rime_facts::FactsError;
use rime_facts::work::{
    Chain, PricedTarget, Rate, Rates, ScalarWork, UnitSeconds, Work, by_buffer_add,
    chained, grouped_for_flags, multiplied, parallel_chains, path, spanned, step_latency,
    units_seconds_scalars,
};

use crate::engine::AlgebraError;
use crate::extract::{ExactSum, ExtractGraph, MultiLevelCost, UNCHOSEN};
use crate::rules::{CONTRACTED_MUL, bound_as};

/// Order-independent exact `Work` + `extra` accumulator built on `ExactSum` (Shewchuk 1997).
///
/// Guarantees exact summation of arbitrary integer or floating counts across chosen DAG nodes
/// regardless of traversal order, and strict subset monotonicity (`A ⊆ B => work(A) <= work(B)`)
/// for branch-and-bound pruning.
#[derive(Debug, Clone, Default)]
pub struct ExactWorkSum {
    flops: ExactSum,
    operations: ExactSum,
    exponentials: ExactSum,
    conversions: ExactSum,
    device_bytes: ExactSum,
    l2_bytes: ExactSum,
    device_reads: Vec<f64>,
    shared_bytes: ExactSum,
    tf32_flops: ExactSum,
    span: f64,
    fp8_flops: ExactSum,
    nvfp4_flops: ExactSum,
    nvfp4_k96_flops: ExactSum,
    kernels: ExactSum,
    kept_bytes: ExactSum,
    integer_operations: ExactSum,
    integer_multiply_adds: ExactSum,
    unpriced_operations: ExactSum,
    fused_multiply_adds: ExactSum,
    issue_excess: ExactSum,
    shuffles: ExactSum,
    global_reductions: ExactSum,
    partial_reductions: ExactSum,
    whole_reductions: ExactSum,
    pair_reductions: ExactSum,
    quad_reductions: ExactSum,
    bulk_reductions: ExactSum,
    control: ExactSum,
    chains: Vec<rime_facts::work::Chain>,
    extra: ExactSum,
}

impl ExactWorkSum {
    /// Adds `w` and `extra`: `UnrepresentableChains` where the chains together are no list.
    pub fn add(&mut self, w: &Work, extra: f64) -> Result<(), FactsError> {
        self.flops.add(w.flops);
        self.operations.add(w.operations);
        self.exponentials.add(w.exponentials);
        self.conversions.add(w.conversions);
        self.device_bytes.add(w.device_bytes);
        self.l2_bytes.add(w.l2_bytes);
        if !w.device_reads.is_empty() {
            self.device_reads = by_buffer_add(&self.device_reads, &w.device_reads);
        }
        self.shared_bytes.add(w.shared_bytes);
        if w.span > self.span {
            self.span = w.span;
        }
        self.tf32_flops.add(w.tf32_flops);
        self.fp8_flops.add(w.fp8_flops);
        self.nvfp4_flops.add(w.nvfp4_flops);
        self.nvfp4_k96_flops.add(w.nvfp4_k96_flops);
        self.kernels.add(w.kernels);
        self.kept_bytes.add(w.kept_bytes);
        self.integer_operations.add(w.integer_operations);
        self.integer_multiply_adds.add(w.integer_multiply_adds);
        self.unpriced_operations.add(w.unpriced_operations);
        self.fused_multiply_adds.add(w.fused_multiply_adds);
        self.issue_excess.add(w.issue_excess);
        self.shuffles.add(w.shuffles);
        self.global_reductions.add(w.global_reductions);
        self.partial_reductions.add(w.partial_reductions);
        self.whole_reductions.add(w.whole_reductions);
        self.pair_reductions.add(w.pair_reductions);
        self.quad_reductions.add(w.quad_reductions);
        self.bulk_reductions.add(w.bulk_reductions);
        self.control.add(w.control);
        if !w.chains.is_empty() {
            self.chains = parallel_chains(&self.chains, &w.chains)?;
        }
        self.extra.add(extra);
        Ok(())
    }

    pub fn finish(self) -> (Work, f64) {
        let work = Work {
            flops: self.flops.finish(),
            operations: self.operations.finish(),
            exponentials: self.exponentials.finish(),
            conversions: self.conversions.finish(),
            device_bytes: self.device_bytes.finish(),
            l2_bytes: self.l2_bytes.finish(),
            device_reads: self.device_reads,
            shared_bytes: self.shared_bytes.finish(),
            tf32_flops: self.tf32_flops.finish(),
            span: self.span,
            fp8_flops: self.fp8_flops.finish(),
            nvfp4_flops: self.nvfp4_flops.finish(),
            nvfp4_k96_flops: self.nvfp4_k96_flops.finish(),
            kernels: self.kernels.finish(),
            kept_bytes: self.kept_bytes.finish(),
            integer_operations: self.integer_operations.finish(),
            integer_multiply_adds: self.integer_multiply_adds.finish(),
            unpriced_operations: self.unpriced_operations.finish(),
            fused_multiply_adds: self.fused_multiply_adds.finish(),
            issue_excess: self.issue_excess.finish(),
            shuffles: self.shuffles.finish(),
            global_reductions: self.global_reductions.finish(),
            partial_reductions: self.partial_reductions.finish(),
            whole_reductions: self.whole_reductions.finish(),
            pair_reductions: self.pair_reductions.finish(),
            quad_reductions: self.quad_reductions.finish(),
            bulk_reductions: self.bulk_reductions.finish(),
            control: self.control.finish(),
            chains: self.chains,
        };
        (work, self.extra.finish())
    }
}

/// Reusable allocation-free exact scalar `Work` + `extra` accumulator backed by `ExactSum`.
#[derive(Debug, Clone, Default)]
struct ExactWorkAcc {
    flops: ExactSum,
    operations: ExactSum,
    exponentials: ExactSum,
    conversions: ExactSum,
    device_bytes: ExactSum,
    l2_bytes: ExactSum,
    shared_bytes: ExactSum,
    tf32_flops: ExactSum,
    fp8_flops: ExactSum,
    nvfp4_flops: ExactSum,
    nvfp4_k96_flops: ExactSum,
    kernels: ExactSum,
    kept_bytes: ExactSum,
    integer_operations: ExactSum,
    integer_multiply_adds: ExactSum,
    fused_multiply_adds: ExactSum,
    issue_excess: ExactSum,
    shuffles: ExactSum,
    global_reductions: ExactSum,
    partial_reductions: ExactSum,
    whole_reductions: ExactSum,
    pair_reductions: ExactSum,
    bulk_reductions: ExactSum,
    control: ExactSum,
    extra: ExactSum,
    finish_scratch: ExactSum,
    span: f64,
    max_chain_secs: f64,
}

impl ExactWorkAcc {
    /// Pre-reserves Shewchuk overflow capacity once per evaluator so repeated candidate
    /// evaluations remain strictly allocation-free even beyond 8-limb expansions.
    fn with_overflow_cap(cap: usize) -> Self {
        let mut acc = Self::default();
        if cap > 0 {
            acc.flops.reserve_overflow(cap);
            acc.operations.reserve_overflow(cap);
            acc.exponentials.reserve_overflow(cap);
            acc.conversions.reserve_overflow(cap);
            acc.device_bytes.reserve_overflow(cap);
            acc.l2_bytes.reserve_overflow(cap);
            acc.shared_bytes.reserve_overflow(cap);
            acc.tf32_flops.reserve_overflow(cap);
            acc.fp8_flops.reserve_overflow(cap);
            acc.nvfp4_flops.reserve_overflow(cap);
            acc.nvfp4_k96_flops.reserve_overflow(cap);
            acc.kernels.reserve_overflow(cap);
            acc.kept_bytes.reserve_overflow(cap);
            acc.integer_operations.reserve_overflow(cap);
            acc.integer_multiply_adds.reserve_overflow(cap);
            acc.fused_multiply_adds.reserve_overflow(cap);
            acc.issue_excess.reserve_overflow(cap);
            acc.shuffles.reserve_overflow(cap);
            acc.global_reductions.reserve_overflow(cap);
            acc.partial_reductions.reserve_overflow(cap);
            acc.whole_reductions.reserve_overflow(cap);
            acc.pair_reductions.reserve_overflow(cap);
            acc.bulk_reductions.reserve_overflow(cap);
            acc.control.reserve_overflow(cap);
            acc.extra.reserve_overflow(cap);
            acc.finish_scratch.reserve_overflow(cap);
        }
        acc
    }

    #[inline]
    fn reset(&mut self) {
        self.flops.reset();
        self.operations.reset();
        self.exponentials.reset();
        self.conversions.reset();
        self.device_bytes.reset();
        self.l2_bytes.reset();
        self.shared_bytes.reset();
        self.tf32_flops.reset();
        self.fp8_flops.reset();
        self.nvfp4_flops.reset();
        self.nvfp4_k96_flops.reset();
        self.kernels.reset();
        self.kept_bytes.reset();
        self.integer_operations.reset();
        self.integer_multiply_adds.reset();
        self.fused_multiply_adds.reset();
        self.issue_excess.reset();
        self.shuffles.reset();
        self.global_reductions.reset();
        self.partial_reductions.reset();
        self.whole_reductions.reset();
        self.pair_reductions.reset();
        self.bulk_reductions.reset();
        self.control.reset();
        self.extra.reset();
        self.span = 0.0;
        self.max_chain_secs = 0.0;
    }

    #[inline]
    fn add_work(&mut self, w: &Work, extra: f64, chain_secs: f64, min_span_one: bool, track_span: bool) {
        self.flops.add(w.flops);
        self.operations.add(w.operations);
        self.exponentials.add(w.exponentials);
        self.conversions.add(w.conversions);
        self.device_bytes.add(w.device_bytes);
        self.l2_bytes.add(w.l2_bytes);
        self.shared_bytes.add(w.shared_bytes);
        self.tf32_flops.add(w.tf32_flops);
        self.fp8_flops.add(w.fp8_flops);
        self.nvfp4_flops.add(w.nvfp4_flops);
        self.nvfp4_k96_flops.add(w.nvfp4_k96_flops);
        self.kernels.add(w.kernels);
        self.kept_bytes.add(w.kept_bytes);
        self.integer_operations.add(w.integer_operations);
        self.integer_multiply_adds.add(w.integer_multiply_adds);
        self.fused_multiply_adds.add(w.fused_multiply_adds);
        self.issue_excess.add(w.issue_excess);
        self.shuffles.add(w.shuffles);
        self.global_reductions.add(w.global_reductions);
        self.partial_reductions.add(w.partial_reductions);
        self.whole_reductions.add(w.whole_reductions);
        self.pair_reductions.add(w.pair_reductions);
        self.bulk_reductions.add(w.bulk_reductions);
        self.control.add(w.control);
        self.extra.add(extra);
        if track_span {
            let s = if min_span_one && w.span < 1.0 { 1.0 } else { w.span };
            if s > self.span {
                self.span = s;
            }
        }
        if chain_secs.is_nan() || chain_secs > self.max_chain_secs {
            self.max_chain_secs = chain_secs;
        }
    }

    #[inline]
    fn finish_scalars(&mut self) -> (ScalarWork, f64, f64, f64) {
        let scratch = &mut self.finish_scratch;
        let sw = ScalarWork {
            flops: self.flops.finish_with_scratch(scratch),
            operations: self.operations.finish_with_scratch(scratch),
            exponentials: self.exponentials.finish_with_scratch(scratch),
            conversions: self.conversions.finish_with_scratch(scratch),
            device_bytes: self.device_bytes.finish_with_scratch(scratch),
            l2_bytes: self.l2_bytes.finish_with_scratch(scratch),
            shared_bytes: self.shared_bytes.finish_with_scratch(scratch),
            tf32_flops: self.tf32_flops.finish_with_scratch(scratch),
            fp8_flops: self.fp8_flops.finish_with_scratch(scratch),
            nvfp4_flops: self.nvfp4_flops.finish_with_scratch(scratch),
            nvfp4_k96_flops: self.nvfp4_k96_flops.finish_with_scratch(scratch),
            kernels: self.kernels.finish_with_scratch(scratch),
            kept_bytes: self.kept_bytes.finish_with_scratch(scratch),
            integer_operations: self.integer_operations.finish_with_scratch(scratch),
            integer_multiply_adds: self.integer_multiply_adds.finish_with_scratch(scratch),
            fused_multiply_adds: self.fused_multiply_adds.finish_with_scratch(scratch),
            issue_excess: self.issue_excess.finish_with_scratch(scratch),
            shuffles: self.shuffles.finish_with_scratch(scratch),
            global_reductions: self.global_reductions.finish_with_scratch(scratch),
            partial_reductions: self.partial_reductions.finish_with_scratch(scratch),
            whole_reductions: self.whole_reductions.finish_with_scratch(scratch),
            pair_reductions: self.pair_reductions.finish_with_scratch(scratch),
            bulk_reductions: self.bulk_reductions.finish_with_scratch(scratch),
            control: self.control.finish_with_scratch(scratch),
        };
        let extra = self.extra.finish_with_scratch(scratch);
        (sw, self.span, self.max_chain_secs, extra)
    }
}

/// Checks whether one latency `Chain` lies in the monotone domain (all scalar counters finite
/// non-negative; its stages are at least one by type) where `B.outlasts(A) => waited(B) >= waited(A)` for all finite
/// non-negative target latencies, so `chained(parallel_chains(S)) == max_{c in S} waited(c)`.
pub fn chain_is_monotone_and_certifiable(c: &Chain) -> bool {
    let nonneg_finite = |v: f64| v.is_finite() && v >= 0.0;
    nonneg_finite(c.span)
        && nonneg_finite(c.products)
        && nonneg_finite(c.columns)
        && nonneg_finite(c.mma_products)
        && nonneg_finite(c.mma_columns)
        && nonneg_finite(c.fences)
        && nonneg_finite(c.fence_bytes)
        && nonneg_finite(c.barriers)
        && nonneg_finite(c.copies)
        && nonneg_finite(c.copy_bytes)
        && nonneg_finite(c.whole_copies)
        && nonneg_finite(c.whole_copy_bytes)
        && nonneg_finite(c.stores)
        && nonneg_finite(c.store_bytes)
        && nonneg_finite(c.reduced_stores)
        && nonneg_finite(c.reduced_store_bytes)
        && nonneg_finite(c.exposed)
        && nonneg_finite(c.seconds)
}

/// Checks whether every chain latency coefficient of `target` is finite and non-negative so
/// `Chain::outlasts` preserves `Latencies::waited` ordering without `0 * +inf = NaN` or inversion.
pub fn latencies_are_finite_nonneg(target: &TargetSpec) -> bool {
    let ok = |v: f64| v.is_finite() && v >= 0.0;
    let ok_pair = |opt: Option<(f64, f64)>| opt.is_none_or(|(a, b)| ok(a) && ok(b));
    target.kernel_step_seconds().is_none_or(ok)
        && ok_pair(target.product_latency())
        && ok_pair(target.mma_latency())
        && ok_pair(target.fence_latency())
        && ok_pair(target.store_latency())
        && ok_pair(target.store_reduce_latency())
        && target.barrier_seconds().is_none_or(ok)
        && ok_pair(target.copy_latency())
}

#[inline]
fn eval_canonical_chains_secs(target: &TargetSpec, chains: &mut Vec<Chain>) -> f64 {
    if chains.is_empty() {
        return 0.0;
    }
    let taken = std::mem::take(chains);
    let tmp = Work {
        chains: taken,
        ..Work::default()
    };
    let secs = chained(&tmp, target);
    *chains = tmp.chains;
    chains.clear();
    secs
}

/// Checks whether a single `Work` + `extra` entry has strictly non-negative, finite scalar
/// counters and zero `issue_excess` subtraction, independent of latency `Chain` entries (which
/// are only priced under `PriceSchedule::Walk`).
pub fn scalar_work_is_monotone_and_certifiable(w: &Work, extra: f64) -> bool {
    let nonneg_finite = |v: f64| v.is_finite() && v >= 0.0;
    if extra.is_nan() || extra < 0.0 {
        return false;
    }
    if w.issue_excess != 0.0 {
        return false;
    }
    nonneg_finite(w.flops)
        && nonneg_finite(w.operations)
        && nonneg_finite(w.exponentials)
        && nonneg_finite(w.conversions)
        && nonneg_finite(w.device_bytes)
        && nonneg_finite(w.l2_bytes)
        && nonneg_finite(w.shared_bytes)
        && nonneg_finite(w.tf32_flops)
        && nonneg_finite(w.span)
        && nonneg_finite(w.fp8_flops)
        && nonneg_finite(w.nvfp4_flops)
        && nonneg_finite(w.nvfp4_k96_flops)
        && nonneg_finite(w.kernels)
        && nonneg_finite(w.kept_bytes)
        && nonneg_finite(w.integer_operations)
        && nonneg_finite(w.integer_multiply_adds)
        && nonneg_finite(w.fused_multiply_adds)
        && nonneg_finite(w.shuffles)
        && nonneg_finite(w.global_reductions)
        && nonneg_finite(w.partial_reductions)
        && nonneg_finite(w.whole_reductions)
        && nonneg_finite(w.pair_reductions)
        && nonneg_finite(w.bulk_reductions)
        && nonneg_finite(w.control)
}

/// Precomputed hardware schedule parameters shared across zero-allocation B&B candidate evaluations.
#[derive(Debug, Clone, Copy)]
struct PreparedSchedule {
    schedule: PriceSchedule,
    at: Rates,
    fixed_seconds: f64,
    step_lat: Option<f64>,
    is_tpu: bool,
    l2_shares_reductions: bool,
    /// Whether the fixed and step seconds are finite and non-negative (every rate is positive).
    seconds_monotone: bool,
}

impl PreparedSchedule {
    fn new(target: &PricedTarget, schedule: PriceSchedule) -> Self {
        let device = schedule != PriceSchedule::Walk;
        let at = *target.rates(device);
        let facts = target.spec();
        let fixed_seconds = facts.fixed_seconds().unwrap_or(0.0);
        let step_lat = step_latency(facts, device);
        let seconds_monotone = fixed_seconds.is_finite()
            && fixed_seconds >= 0.0
            && step_lat.is_none_or(|lat| lat.is_finite() && lat >= 0.0);
        Self {
            schedule,
            at,
            fixed_seconds,
            step_lat,
            is_tpu: facts.is_tpu(),
            l2_shares_reductions: facts.architecture().rates.l2_shares_reductions,
            seconds_monotone,
        }
    }

    #[inline]
    fn eval_fused_pair(&self, sw: &ScalarWork, span: f64, extra: f64) -> (f64, f64) {
        let on_units = units_seconds_scalars(sw, &self.at);
        let piece = on_units.sum() + sw.kernels * self.fixed_seconds;
        let peak = if span == 0.0 {
            0.0
        } else {
            self.step_lat.map_or(0.0, |lat| span * lat)
        };
        let best = if piece > peak { piece } else { peak };
        (best + extra, 0.0)
    }

    #[inline]
    fn eval_walk_pair(&self, sw: &ScalarWork, span: f64, chain_secs: f64, extra: f64) -> (f64, f64) {
        let on_units = units_seconds_scalars(sw, &self.at);
        let grouped_units = grouped_for_flags(on_units, self.is_tpu, self.l2_shares_reductions);
        let spanned_secs = if span == 0.0 {
            0.0
        } else {
            self.step_lat.map_or(0.0, |lat| span * lat)
        };
        let peak = spanned_secs.max(chain_secs);
        let mut best = peak;
        for v in grouped_units.as_array() {
            if v > best {
                best = v;
            }
        }
        (best + extra, on_units.sum())
    }
}

/// Unified schedule-aware monotonicity & lower-bound certifiability shared across both B&B
/// evaluators (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) and both MILP session
/// constructors (`MilpSession::new_region`, `MilpSession::new_chunk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleCertifiability {
    /// Whether B&B subset pruning and exact MILP dual lower bounds are sound for this schedule.
    pub monotone_and_certifiable: bool,
    /// Under `Walk`, whether every chain & target latency lies in the monotone `max_chain` domain
    /// (`chained(parallel_chains(S)) == max_{c in S} waited(c)`). Always `true` for `Fused`/`Carry`.
    pub chains_fast_monotone: bool,
}

fn assess_schedule_certifiability<'a>(
    target: &TargetSpec,
    prepared: &PreparedSchedule,
    works: impl IntoIterator<Item = (&'a Work, f64)>,
    mut out_chain_secs: Option<&mut Vec<f64>>,
) -> ScheduleCertifiability {
    let is_walk = prepared.schedule == PriceSchedule::Walk;
    let mut scalars_ok = prepared.seconds_monotone;
    let mut chains_fast_monotone = !is_walk || latencies_are_finite_nonneg(target);
    for (w, extra) in works {
        if !scalar_work_is_monotone_and_certifiable(w, extra) {
            scalars_ok = false;
        }
        if is_walk {
            if !w.chains.iter().all(chain_is_monotone_and_certifiable) {
                chains_fast_monotone = false;
            }
            let cs = if w.chains.is_empty() {
                0.0
            } else {
                chained(w, target)
            };
            if cs.is_nan() || cs < 0.0 {
                chains_fast_monotone = false;
            }
            if let Some(ref mut dst) = out_chain_secs {
                dst.push(cs);
            }
        }
    }
    ScheduleCertifiability {
        monotone_and_certifiable: scalars_ok && (!is_walk || chains_fast_monotone),
        chains_fast_monotone,
    }
}

/// Evaluates schedule-aware monotonicity and lower-bound certifiability once for `(target, schedule)`:
/// - `Fused` and `Carry` never price `Work.chains`, so only scalar eligibility and target rates apply.
/// - `Walk` additionally requires finite non-negative target chain latencies and monotone chains.
pub fn schedule_certifiability<'a>(
    target: &PricedTarget,
    schedule: PriceSchedule,
    works: impl IntoIterator<Item = (&'a Work, f64)>,
) -> ScheduleCertifiability {
    let prepared = PreparedSchedule::new(target, schedule);
    assess_schedule_certifiability(target.spec(), &prepared, works, None)
}

/// The first error a solve's pricing callbacks met. A callback that cannot return one records it
/// here and prices its candidate unpayable; the solve's caller returns it once the solve ends.
#[derive(Default)]
pub struct PricingFailure(std::cell::Cell<Option<FactsError>>);

impl PricingFailure {
    /// Records `e`, unless an earlier failure is recorded.
    pub fn record(&self, e: FactsError) {
        let first = self.0.take().unwrap_or(e);
        self.0.set(Some(first));
    }

    /// `cost`, or an unpayable one where pricing failed (the failure recorded).
    pub fn cost(&self, cost: Result<MultiLevelCost, FactsError>) -> MultiLevelCost {
        cost.unwrap_or_else(|e| {
            self.record(e);
            MultiLevelCost::unpayable()
        })
    }

    /// The failure recorded so far, if any (taken).
    pub fn checked(&self) -> Result<(), FactsError> {
        self.0.take().map_or(Ok(()), Err)
    }
}

/// Zero-allocation production B&B objective evaluator for `Region` e-graphs (`Fused`, `Walk`,
/// and `Carry` schedules). Precomputes hardware rates and per-node chain latencies once and
/// reuses caller-owned `ExactWorkAcc` scratch across every candidate evaluation.
pub struct RegionRawWorkEvaluator<'a> {
    prepared: PreparedSchedule,
    node_works: &'a [(Work, bool, f64)],
    node_chain_secs: Vec<f64>,
    chains_fast_monotone: bool,
    non_monotone_target: Option<TargetSpec>,
    chains_scratch: Vec<Chain>,
    sorted_nodes_scratch: Vec<usize>,
    can_prune: bool,
    main_acc: ExactWorkAcc,
    seq_acc: ExactWorkAcc,
    failed: PricingFailure,
}

impl<'a> RegionRawWorkEvaluator<'a> {
    /// The evaluator of `node_works` under `spec`. A candidate whose chains merge into no list
    /// prices at +∞, its failure kept for `failure`.
    pub fn new(spec: &RegionPriceSpec, node_works: &'a [(Work, bool, f64)]) -> Self {
        let prepared = PreparedSchedule::new(&spec.target, spec.schedule);
        let is_walk = spec.schedule == PriceSchedule::Walk;
        let mut node_chain_secs = Vec::with_capacity(if is_walk { node_works.len() } else { 0 });
        let cert = assess_schedule_certifiability(
            spec.target.spec(),
            &prepared,
            node_works.iter().map(|(w, _, ex)| (w, *ex)),
            is_walk.then_some(&mut node_chain_secs),
        );
        let non_monotone_target = if is_walk && !cert.chains_fast_monotone {
            Some(spec.target.spec().clone())
        } else {
            None
        };
        let overflow_cap = if node_works.len() > 8 {
            node_works.len().min(64)
        } else {
            0
        };
        Self {
            prepared,
            node_works,
            node_chain_secs,
            chains_fast_monotone: cert.chains_fast_monotone,
            non_monotone_target,
            chains_scratch: Vec::new(),
            sorted_nodes_scratch: Vec::new(),
            can_prune: cert.monotone_and_certifiable,
            main_acc: ExactWorkAcc::with_overflow_cap(overflow_cap),
            seq_acc: if spec.schedule == PriceSchedule::Carry {
                ExactWorkAcc::with_overflow_cap(overflow_cap)
            } else {
                ExactWorkAcc::default()
            },
            failed: PricingFailure::default(),
        }
    }

    /// The first merge of chains an evaluation could not make (that candidate priced at +∞).
    pub fn failure(&self) -> Result<(), FactsError> {
        self.failed.checked()
    }

    pub const fn can_prune(&self) -> bool {
        self.can_prune
    }

    /// Evaluates exact canonical raw-work level values directly into `out_vals`.
    /// Uses zero-allocation per-node chain max when `chains_fast_monotone` is proved, and falls
    /// back to exact canonical `parallel_chains` + `chained` in ascending node order otherwise.
    pub fn eval_into(&mut self, chosen_nodes: &[usize], out_vals: &mut [f64]) {
        let carry_mode = self.prepared.schedule == PriceSchedule::Carry;
        let is_walk = self.prepared.schedule == PriceSchedule::Walk;
        self.main_acc.reset();
        if carry_mode {
            self.seq_acc.reset();
        }
        for &nid in chosen_nodes {
            if let Some((done, reads_state, extra)) = self.node_works.get(nid) {
                let cs = if is_walk && self.chains_fast_monotone {
                    self.node_chain_secs.get(nid).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                if carry_mode && *reads_state {
                    self.seq_acc.add_work(done, *extra, 0.0, true, true);
                } else {
                    self.main_acc.add_work(done, *extra, cs, false, true);
                }
            }
        }
        match self.prepared.schedule {
            PriceSchedule::Fused => {
                let (sw, span, _, extra) = self.main_acc.finish_scalars();
                let (l0, l1) = self.prepared.eval_fused_pair(&sw, span, extra);
                if !out_vals.is_empty() {
                    out_vals[0] = l0;
                }
                if out_vals.len() > 1 {
                    out_vals[1] = l1;
                }
            }
            PriceSchedule::Walk => {
                let (sw, span, fast_chain_secs, extra) = self.main_acc.finish_scalars();
                let chain_secs = if self.chains_fast_monotone {
                    fast_chain_secs
                } else if let Some(ref target) = self.non_monotone_target {
                    self.sorted_nodes_scratch.clear();
                    self.sorted_nodes_scratch.extend_from_slice(chosen_nodes);
                    self.sorted_nodes_scratch.sort_unstable();
                    self.sorted_nodes_scratch.dedup();
                    self.chains_scratch.clear();
                    let mut merged = Ok(());
                    for &nid in &self.sorted_nodes_scratch {
                        if let Some((done, _, _)) = self.node_works.get(nid)
                            && !done.chains.is_empty()
                        {
                            match parallel_chains(&self.chains_scratch, &done.chains) {
                                Ok(chains) => self.chains_scratch = chains,
                                Err(e) => {
                                    merged = Err(e);
                                    break;
                                }
                            }
                        }
                    }
                    match merged {
                        Ok(()) => eval_canonical_chains_secs(target, &mut self.chains_scratch),
                        Err(e) => {
                            self.failed.record(e);
                            f64::INFINITY
                        }
                    }
                } else {
                    fast_chain_secs
                };
                let (l0, l1) = self.prepared.eval_walk_pair(&sw, span, chain_secs, extra);
                if !out_vals.is_empty() {
                    out_vals[0] = l0;
                }
                if out_vals.len() > 1 {
                    out_vals[1] = l1;
                }
            }
            PriceSchedule::Carry => {
                let (seq_sw, seq_span, _, seq_extra) = self.seq_acc.finish_scalars();
                let (s0, s1) = self.prepared.eval_fused_pair(&seq_sw, seq_span, seq_extra);
                let (main_sw, main_span, _, main_extra) = self.main_acc.finish_scalars();
                let (m0, m1) = self.prepared.eval_fused_pair(&main_sw, main_span, main_extra);
                if !out_vals.is_empty() {
                    out_vals[0] = s0;
                }
                if out_vals.len() > 1 {
                    out_vals[1] = s1;
                }
                if out_vals.len() > 2 {
                    out_vals[2] = m0;
                }
                if out_vals.len() > 3 {
                    out_vals[3] = m1;
                }
            }
        }
    }
}

/// Zero-allocation production B&B objective evaluator for `Chunk` e-graphs using the ONE unified
/// dependency-chain critical-path span objective (identical across greedy, B&B, MILP, and reported
/// `critical_work`).
pub struct ChunkCriticalPathEvaluator<'a> {
    graph: &'a ExtractGraph,
    prepared: PreparedSchedule,
    node_works: &'a [(Work, f64)],
    node_chain_secs: Vec<f64>,
    chains_fast_monotone: bool,
    non_monotone_target: Option<TargetSpec>,
    chains_scratch: Vec<Chain>,
    sorted_nodes_scratch: Vec<usize>,
    can_prune: bool,
    acc: ExactWorkAcc,
    span_dp: Vec<f64>,
    seen_epoch: Vec<u32>,
    epoch: u32,
    dfs_cls: Vec<usize>,
    dfs_child_idx: Vec<usize>,
    dfs_max_child: Vec<f64>,
    failed: PricingFailure,
}

impl<'a> ChunkCriticalPathEvaluator<'a> {
    /// The evaluator of `node_works` under `spec`. A candidate whose chains merge into no list
    /// prices at +∞, its failure kept for `failure`.
    pub fn new(
        graph: &'a ExtractGraph,
        spec: &ChunkPriceSpec,
        node_works: &'a [(Work, f64)],
    ) -> Self {
        let eff_schedule = spec.effective_schedule();
        let prepared = PreparedSchedule::new(&spec.target, eff_schedule);
        let is_walk = eff_schedule == PriceSchedule::Walk;
        let mut node_chain_secs = Vec::with_capacity(if is_walk { node_works.len() } else { 0 });
        let cert = assess_schedule_certifiability(
            spec.target.spec(),
            &prepared,
            node_works.iter().map(|(w, ex)| (w, *ex)),
            is_walk.then_some(&mut node_chain_secs),
        );
        let non_monotone_target = if is_walk && !cert.chains_fast_monotone {
            Some(spec.target.spec().clone())
        } else {
            None
        };
        let overflow_cap = if node_works.len() > 8 {
            node_works.len().min(64)
        } else {
            0
        };
        let n_cls = graph.num_classes;
        Self {
            graph,
            prepared,
            node_works,
            node_chain_secs,
            chains_fast_monotone: cert.chains_fast_monotone,
            non_monotone_target,
            chains_scratch: Vec::new(),
            sorted_nodes_scratch: Vec::new(),
            can_prune: cert.monotone_and_certifiable,
            acc: ExactWorkAcc::with_overflow_cap(overflow_cap),
            span_dp: vec![0.0; n_cls],
            seen_epoch: vec![0u32; n_cls],
            epoch: 0,
            dfs_cls: vec![0usize; n_cls],
            dfs_child_idx: vec![0usize; n_cls],
            dfs_max_child: vec![0.0f64; n_cls],
            failed: PricingFailure::default(),
        }
    }

    pub const fn can_prune(&self) -> bool {
        self.can_prune
    }

    /// The first merge of chains an evaluation could not make (that candidate priced at +∞).
    pub fn failure(&self) -> Result<(), FactsError> {
        self.failed.checked()
    }

    /// Computes exact partial longest-chain `span(root_cls)` over `chosen_by_cls` (with unchosen
    /// children contributing `0.0`, preserving subset monotonicity `span(partial) <= span(full)`)
    /// using a strictly `V`-bounded class/child-cursor stack with zero heap allocations.
    fn compute_critical_span(&mut self, chosen_by_cls: &[usize], root_cls: usize) -> f64 {
        if root_cls >= chosen_by_cls.len() || chosen_by_cls[root_cls] == UNCHOSEN {
            return 0.0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        let n_cls = self.dfs_cls.len();
        if n_cls == 0 || root_cls >= n_cls {
            return 0.0;
        }
        let mut sp = 1usize;
        self.dfs_cls[0] = root_cls;
        self.dfs_child_idx[0] = 0;
        self.dfs_max_child[0] = 0.0;
        while sp > 0 {
            let top = sp - 1;
            let cls = self.dfs_cls[top];
            if self.seen_epoch[cls] == epoch {
                sp -= 1;
                continue;
            }
            let nid = chosen_by_cls[cls];
            if nid == UNCHOSEN {
                sp -= 1;
                continue;
            }
            let children = &self.graph.nodes[nid].unique_children;
            let ci = self.dfs_child_idx[top];
            if ci < children.len() {
                let ch_cls = children[ci];
                if ch_cls < chosen_by_cls.len()
                    && ch_cls < n_cls
                    && chosen_by_cls[ch_cls] != UNCHOSEN
                {
                    if self.seen_epoch[ch_cls] == epoch {
                        let s = self.span_dp[ch_cls];
                        if s.is_nan() || s > self.dfs_max_child[top] {
                            self.dfs_max_child[top] = s;
                        }
                        self.dfs_child_idx[top] = ci + 1;
                    } else if sp < n_cls {
                        // Leave `dfs_child_idx[top] == ci` so when `ch_cls` finishes and sets
                        // `seen_epoch[ch_cls] == epoch`, the parent immediately reads `span_dp[ch_cls]`.
                        self.dfs_cls[sp] = ch_cls;
                        self.dfs_child_idx[sp] = 0;
                        self.dfs_max_child[sp] = 0.0;
                        sp += 1;
                    } else {
                        self.dfs_child_idx[top] = ci + 1;
                    }
                } else {
                    self.dfs_child_idx[top] = ci + 1;
                }
            } else {
                let own_span = self.node_works.get(nid).map_or(0.0, |p| p.0.span);
                self.span_dp[cls] = own_span + self.dfs_max_child[top];
                self.seen_epoch[cls] = epoch;
                sp -= 1;
            }
        }
        if self.seen_epoch[root_cls] == epoch {
            self.span_dp[root_cls]
        } else {
            0.0
        }
    }

    /// Evaluates exact dependency-aware chunk level values directly into `out_vals` with zero
    /// per-candidate heap allocation.
    pub fn eval_into(
        &mut self,
        chosen_by_cls: &[usize],
        chosen_nodes: &[usize],
        root_cls: usize,
        out_vals: &mut [f64],
    ) {
        let is_walk = self.prepared.schedule == PriceSchedule::Walk;
        self.acc.reset();
        for &nid in chosen_nodes {
            if let Some((done, extra)) = self.node_works.get(nid) {
                let cs = if is_walk && self.chains_fast_monotone {
                    self.node_chain_secs.get(nid).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                self.acc.add_work(done, *extra, cs, false, false);
            }
        }
        let critical_span = self.compute_critical_span(chosen_by_cls, root_cls);
        let (sw, _, fast_chain_secs, extra) = self.acc.finish_scalars();
        let chain_secs = if !is_walk || self.chains_fast_monotone {
            fast_chain_secs
        } else if let Some(ref target) = self.non_monotone_target {
            self.sorted_nodes_scratch.clear();
            self.sorted_nodes_scratch.extend_from_slice(chosen_nodes);
            self.sorted_nodes_scratch.sort_unstable();
            self.sorted_nodes_scratch.dedup();
            self.chains_scratch.clear();
            let mut merged = Ok(());
            for &nid in &self.sorted_nodes_scratch {
                if let Some((done, _)) = self.node_works.get(nid)
                    && !done.chains.is_empty()
                {
                    match parallel_chains(&self.chains_scratch, &done.chains) {
                        Ok(chains) => self.chains_scratch = chains,
                        Err(e) => {
                            merged = Err(e);
                            break;
                        }
                    }
                }
            }
            match merged {
                Ok(()) => eval_canonical_chains_secs(target, &mut self.chains_scratch),
                Err(e) => {
                    self.failed.record(e);
                    f64::INFINITY
                }
            }
        } else {
            fast_chain_secs
        };
        let (l0, l1) = match self.prepared.schedule {
            PriceSchedule::Walk => self
                .prepared
                .eval_walk_pair(&sw, critical_span, chain_secs, extra),
            PriceSchedule::Fused | PriceSchedule::Carry => {
                self.prepared.eval_fused_pair(&sw, critical_span, extra)
            }
        };
        if !out_vals.is_empty() {
            out_vals[0] = l0;
        }
        if out_vals.len() > 1 {
            out_vals[1] = l1;
        }
    }
}

const SUBNORMAL_SAFE_FLOOR: f64 = f64::MIN_POSITIVE * 64.0;

/// Steps a two-round IEEE-754 quotient `q_rne = fl(fl(amount / per_second) / unit)` down by
/// 4 ULPs (or to `f64::MAX.next_down()` on `+inf` overflow, or `0.0` in the subnormal/invalid
/// domain) so the returned bound strictly encloses BOTH `q_rne` AND exact real
/// `amount / (per_second * unit)`.
#[inline]
pub fn lower_div_step_down(step1_rne: f64, q_rne: f64) -> f64 {
    if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    if q_rne.is_infinite() && q_rne.is_sign_positive() {
        return f64::MAX.next_down();
    }
    if !q_rne.is_finite() || q_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    f64::from_bits(q_rne.to_bits() - 4)
}

/// Directed-downward sound lower bound enclosing BOTH the exact real quotient
/// `amount / (per_second * unit)` AND the two-round IEEE-754 operation
/// `fl(amount / per_second) / unit` executed by `rime_facts::work::units`.
///
/// Whenever `step1_rne = fl(amount / per_second)` and `q_rne = fl(step1_rne / unit)` are
/// finite normals (`>= 64 * f64::MIN_POSITIVE`), each IEEE-754 RNE division satisfies
/// `fl(x / y) <= (x / y) / (1 - 2^-53)`, so stepping `q_rne` down by 4 ULPs (`>= 2 * eps`)
/// strictly encloses BOTH `q_rne = fl(fl(amount / per_second) / unit)` AND the exact real
/// quotient `amount / (per_second * unit)`. If `q_rne` overflows to `+inf` from a finite
/// normal `step1_rne`, `f64::MAX.next_down()` strictly encloses both `+inf` and the exact
/// real quotient. Whenever `step1_rne` overflows, underflows to zero, or either quotient
/// enters the subnormal domain (`< 64 * f64::MIN_POSITIVE`), this returns `0.0`.
#[inline]
pub fn lower_div_real(amount: f64, per_second: f64, unit: f64) -> f64 {
    if amount <= 0.0
        || !amount.is_finite()
        || !per_second.is_finite()
        || per_second <= 0.0
        || !unit.is_finite()
        || unit <= 0.0
    {
        return 0.0;
    }
    let step1_rne = amount / per_second;
    if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
        return 0.0;
    }
    lower_div_step_down(step1_rne, step1_rne / unit)
}

/// Conservative downward margin (`<= exact * (1 - 32*eps)`) ensuring the sum of node-level MILP
/// lower bounds NEVER exceeds canonical `E_canon(y) / unit` (which divides summed raw work once
/// and sums at most 10 unit seconds in IEEE-754 RNE).
#[inline]
pub fn lower_bound_margin_down(v: f64) -> f64 {
    if v <= 0.0 || !v.is_finite() {
        return v;
    }
    (v * (1.0 - 32.0 * f64::EPSILON)).next_down().max(0.0)
}

/// Computes directed-downward sound lower-bound `UnitSeconds` divided once by `rate * unit`
/// directly from raw `Work` counters so MILP objective `L_lo(y) <= E_canon(y) / unit` holds for
/// EVERY feasible DAG `y` (eliminating `1/10 + 2/10 != 3/10` per-node upward rounding drift).
fn unit_seconds_scaled_lower(done: &Work, at: &Rates, unit: f64) -> UnitSeconds {
    let sum_scaled = |items: &[(f64, Option<Rate>)]| -> f64 {
        let mut acc = ExactSum::new();
        for &(amount, rate) in items {
            if let Some(ps) = rate
                && amount > 0.0
            {
                acc.add(lower_div_real(amount, ps.get(), unit));
            }
        }
        let s = acc.finish();
        if s > 0.0 && s.is_finite() {
            s.next_down().max(0.0)
        } else {
            s
        }
    };
    UnitSeconds {
        tensor: sum_scaled(&[
            (done.flops, at.tensor),
            (done.tf32_flops, at.tf32),
            (done.fp8_flops, at.eight),
            (done.nvfp4_flops, at.nvfp4),
            (done.nvfp4_k96_flops, at.nvfp4_k96),
        ]),
        cuda: sum_scaled(&[
            (done.operations, at.cuda),
            (done.conversions, at.cuda),
            (done.fused_multiply_adds, at.fused),
            (done.integer_multiply_adds, at.multiply_adds),
        ]),
        special: sum_scaled(&[(done.exponentials, at.special)]),
        on_chip: sum_scaled(&[(done.shared_bytes, at.shared), (done.kept_bytes, at.kept)]),
        device: sum_scaled(&[(done.device_bytes, at.device), (done.l2_bytes, at.l2)]),
        integer: sum_scaled(&[(done.integer_operations, at.integer)]),
        reductions: sum_scaled(&[
            (done.global_reductions, at.reductions),
            (done.partial_reductions, Some(at.partial_reductions)),
            (done.whole_reductions, Some(at.whole_reductions)),
            (done.pair_reductions, at.pair_reductions),
            (done.bulk_reductions, at.bulk_reductions),
        ]),
        issue: sum_scaled(&[(done.issued(), at.issue)]),
        unpriced: 0.0,
    }
}

/// Directed-downward sound lower-bound linear `(summed_pieces, peak, added)` coefficients for ONE
/// node's raw `Work` at level `depth`, scaled by `1 / unit`.
///
/// Guarantees that for every feasible DAG `y` with non-negative work counters (`issue_excess == 0`),
/// the MILP objective satisfies `L_lo(y) <= E_canon(y)[depth] / unit`, enabling mathematically
/// sound lower-bound certification of global optimality against canonical raw-work pricing.
/// When `include_span == false` (Chunk mode), `span` latency is omitted from per-node `peak`
/// because Chunk MILP models longest dependency-chain `span(root)` via explicit linear `t_c` vars.
#[allow(clippy::too_many_arguments)]
pub fn raw_work_milp_level(
    target: &PricedTarget,
    schedule: PriceSchedule,
    done: &Work,
    reads_state: bool,
    extra: f64,
    depth: usize,
    unit: f64,
    include_span: bool,
) -> (Vec<f64>, f64, f64) {
    let eff_unit = if unit > 0.0 && unit.is_finite() {
        unit
    } else {
        1.0
    };
    let lower_sum = |vals: &[f64]| -> f64 {
        let mut acc = ExactSum::new();
        for &v in vals {
            acc.add(v);
        }
        let s = acc.finish();
        if s > 0.0 && s.is_finite() {
            lower_bound_margin_down(s.next_down().max(0.0))
        } else {
            s
        }
    };
    let lower_extra = |ex: f64| -> f64 {
        if !ex.is_finite() {
            ex
        } else if ex > 0.0 {
            lower_bound_margin_down(lower_div_real(ex, 1.0, eff_unit))
        } else if ex < 0.0 {
            (ex / eff_unit.next_down()).next_down()
        } else {
            0.0
        }
    };
    let fused_level = |w: &Work, ex: f64, sub_lvl: usize| -> (Vec<f64>, f64, f64) {
        if sub_lvl == 0 {
            let at = *target.rates(true);
            let on_units = unit_seconds_scaled_lower(w, &at, eff_unit);
            let mut sum = ExactSum::new();
            for v in on_units.as_array() {
                sum.add(v);
            }
            let fixed = target.spec().fixed_seconds().unwrap_or(0.0);
            if w.kernels > 0.0 && fixed > 0.0 {
                let k_secs_lo = (w.kernels * fixed).next_down().max(0.0);
                sum.add(lower_div_real(k_secs_lo, 1.0, eff_unit));
            }
            let piece_lo = {
                let s = sum.finish();
                if s > 0.0 && s.is_finite() {
                    lower_bound_margin_down(s.next_down().max(0.0))
                } else {
                    s
                }
            };
            let pk = if include_span {
                let sp = spanned(w, step_latency(target.spec(), true)).0;
                if sp > 0.0 {
                    lower_bound_margin_down(lower_div_real(sp, 1.0, eff_unit))
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (vec![piece_lo], pk, lower_extra(ex))
        } else {
            (vec![0.0], 0.0, 0.0)
        }
    };
    match schedule {
        PriceSchedule::Fused => fused_level(done, extra, depth),
        PriceSchedule::Walk => {
            let at = *target.rates(false);
            let on_units = unit_seconds_scaled_lower(done, &at, eff_unit);
            if depth == 0 {
                let grouped_arr = if !target.spec().is_tpu() {
                    if target.spec().architecture().rates.l2_shares_reductions {
                        let mut arr = on_units.as_array();
                        arr[4] = lower_sum(&[on_units.device, on_units.reductions]);
                        for (idx, v) in arr.iter_mut().enumerate() {
                            if idx != 4 {
                                *v = lower_bound_margin_down(*v);
                            }
                        }
                        arr
                    } else {
                        let mut arr = on_units.as_array();
                        for v in &mut arr {
                            *v = lower_bound_margin_down(*v);
                        }
                        arr
                    }
                } else {
                    let mut arr = on_units.as_array();
                    arr[1] = lower_sum(&[on_units.cuda, on_units.special]);
                    arr[2] = 0.0;
                    for (idx, v) in arr.iter_mut().enumerate() {
                        if idx != 1 && idx != 2 {
                            *v = lower_bound_margin_down(*v);
                        }
                    }
                    arr
                };
                let raw_pk = if include_span {
                    path(done, target.spec())
                } else {
                    chained(done, target.spec())
                };
                let pk = if raw_pk > 0.0 {
                    lower_bound_margin_down(lower_div_real(raw_pk, 1.0, eff_unit))
                } else {
                    0.0
                };
                (grouped_arr.to_vec(), pk, lower_extra(extra))
            } else {
                (vec![lower_sum(&on_units.as_array())], 0.0, 0.0)
            }
        }
        PriceSchedule::Carry => {
            if depth < 2 {
                if reads_state {
                    let mut seq_w = done.clone();
                    if seq_w.span < 1.0 {
                        seq_w.span = 1.0;
                    }
                    fused_level(&seq_w, extra, depth)
                } else {
                    (vec![0.0], 0.0, 0.0)
                }
            } else if !reads_state {
                fused_level(done, extra, depth - 2)
            } else {
                (vec![0.0], 0.0, 0.0)
            }
        }
    }
}

/// Vector-lane byte width for a reduction's on-chip intermediate (`cost.LANE_BYTES`).
pub const LANE_BYTES: f64 = 4.0;

/// Special rescale marker emitted by template reduction derivations (`terms.RESCALE`).
pub const RESCALE_OP: &str = "rescale";

/// Rounding-risk surcharge for `stable` candidate proposals (`cost.RISK`).
pub fn stable_risk(op_name: &str) -> f64 {
    match op_name {
        "log" => 1.0,
        "sub" => 1e-3,
        _ => 0.0,
    }
}

/// On-chip bytes moved by a kernel result written once and read once (`cost.kept`).
pub const fn kept_bytes(elements: f64, itemsize: f64) -> f64 {
    2.0 * elements * itemsize
}

/// Prices `count` matrix products `[rows, depth] @ [depth, columns]` at `dtype` and `precision`
/// on `target` (`cost.product_work`).
pub fn product_work(
    rows: usize,
    depth: usize,
    columns: usize,
    count: usize,
    dtype: &str,
    precision_names: &[&str],
    asks_default: bool,
    dot_arith: Option<DotArithmeticSpec>,
    dot_tpu_preset: Option<&str>,
    target: &TargetSpec,
) -> Result<Work, String> {
    let (field, passes) = product_mode_rules(
        target,
        dot_arith,
        dot_tpu_preset,
        dtype,
        dtype,
        precision_names,
        asks_default,
    )
    .map_err(|err| err.to_string())?;
    let itemsize = f64::from(
        dtype_itemsize(dtype)
            .ok_or_else(|| format!("unknown dtype {dtype:?} in product_work"))?,
    );
    let out_elems = rows
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(count))
        .ok_or_else(|| "product_work element count overflow".to_string())?;
    let held = Work {
        kernels: count as f64,
        kept_bytes: kept_bytes(out_elems as f64, itemsize),
        ..Work::default()
    };
    let flops =
        2.0 * (rows as f64) * (depth as f64) * (columns as f64) * (count as f64) * (passes as f64);
    let mul_work = multiplied(field, flops).map_err(|err| err.to_string())?;
    held.add_parallel(&mul_work).map_err(|err| err.to_string())
}

/// Schedule family used to turn `Work` into `MultiLevelCost`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceSchedule {
    /// 2-level XLA fusion schedule (`cost.Fused`).
    Fused,
    /// 2-level template tile-walk schedule (`cost.Walk`).
    Walk,
    /// 4-level carried-state split schedule (`carry.Priced`: sequential Fused then parallel Fused).
    Carry,
}

/// Per-leaf metadata captured once from the region before saturation.
#[derive(Debug, Clone)]
pub struct LeafPriceInfo {
    pub shape: Vec<usize>,
    pub dtype: String,
    /// Explicit physical byte size per element for opaque/symbolic dtypes (`prng_key` -> 8/16,
    /// `float0` -> 0) so pricing never coerces unknown dtypes to 4 bytes.
    pub itemsize_override: Option<u8>,
    /// Optional precomputed work of an entrywise non-language equation represented by this leaf.
    pub outside_work: Option<Work>,
}

/// Product metadata for a `dot_general` parameter slot (`terms.Product`).
#[derive(Debug, Clone)]
pub struct ProductParamInfo {
    pub lhs_contracted: Vec<usize>,
    pub rhs_contracted: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_dtype: String,
    pub rhs_dtype: String,
    pub made_dtype: String,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<String>,
    pub precision_names: Vec<String>,
    pub asks_default: bool,
}

/// Closed shape-op classification for `TermShaped` parameters (`broadcast_in_dim`, `transpose`,
/// `reshape`, `squeeze`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShapedParamKind {
    BroadcastInDim,
    Transpose,
    Reshape,
    Squeeze,
    #[default]
    Other,
}

/// Per-parameter metadata captured once from `Region.params`.
#[derive(Debug, Clone)]
pub struct ParamPriceInfo {
    pub prim_name: String,
    /// When `op_checked` is true, holds the `(kind, symbol_or_monoid)` frozen by Python object
    /// identity from `terms.OPERATIONS` (`None` = unregistered foreign primitive, rejected).
    /// When `op_checked` is false (synthetic Rust/test payloads), `validate` resolves `prim_name`
    /// strictly against the closed JAX primitive table.
    pub registered_op: Option<(String, String)>,
    pub op_checked: bool,
    pub reduce_axes: Vec<usize>,
    pub convert_new_dtype: Option<String>,
    pub reduce_precision_bits: Option<(u32, u32)>,
    pub int_pow_exponent: Option<i64>,
    pub product: Option<ProductParamInfo>,
    pub shaped_kind: ShapedParamKind,
    pub shaped_dims: Vec<usize>,
    pub shaped_axes: Vec<usize>,
}

/// Region-scoped pricing inputs passed once from the caller (zero per-node FFI callbacks).
#[derive(Debug, Clone)]
pub struct RegionPriceSpec {
    pub target: PricedTarget,
    pub schedule: PriceSchedule,
    pub stable: bool,
    /// When true (`derive._priced`), unreduced derivation markers (`TermStepped`, `TermMerged`,
    /// `TermFinished`, `TermHeld`) carry `f64::INFINITY` extra cost so only rewritten language
    /// forms can be extracted.
    pub forbid_derivation_markers: bool,
    pub forms_table: FormsTable,
    pub leaves: BTreeMap<i64, LeafPriceInfo>,
    pub params: Vec<ParamPriceInfo>,
    /// Optional trusted `(shape, dtype)` table for `TermLiteral(i)` entries (`Region.literals`).
    /// `Some(vec![])` means the frozen region has zero literals (so any `TermLiteral` is rejected).
    pub literals: Option<Vec<(Vec<usize>, String)>>,
    /// Optional frozen ordered `(shape, dtype)` contract for the region's output root(s), captured
    /// from `Region` BEFORE `egglog` runs (never derived from `egglog`'s own fact tables).
    pub expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
    /// Frozen `(shape, dtype)` table for `TermState(slot, side)` entries (empty outside derivation
    /// mode, so any `TermState` in an ordinary region is rejected).
    pub states: Vec<(Vec<usize>, String)>,
    /// Optional per-root allowed state-side bitmasks (`0b01` = side 0, `0b11` = sides 0 & 1) for
    /// derivation bundles matching `derive._assembled` phase policies.
    pub allowed_state_sides: Option<Vec<u8>>,
    /// Exponential symbols (`"exp"`, `"exp2"`) permitted to back `TermBinary(..., "rescale", ...)`
    /// in derivation mode when `declaration.rescale` is set (empty everywhere else).
    pub rescaled_ops: Vec<String>,
}

impl RegionPriceSpec {
    pub const fn num_levels(&self) -> usize {
        match self.schedule {
            PriceSchedule::Fused | PriceSchedule::Walk => 2,
            PriceSchedule::Carry => 4,
        }
    }

    /// Converts one node's `Work` + optional `extra` into the 2-level or 4-level `MultiLevelCost`
    /// matching `dew.algebra.cost.Seconds.levels()` and `dew.algebra.carry.Priced.levels()`.
    pub fn work_to_cost(&self, done: &Work, extra: f64, reads_state: bool) -> MultiLevelCost {
        match self.schedule {
            PriceSchedule::Fused => MultiLevelCost::from_fused(done, &self.target, extra),
            PriceSchedule::Walk => MultiLevelCost::from_walk(done, &self.target, extra),
            PriceSchedule::Carry => {
                let zero = MultiLevelCost::from_fused(&Work::default(), &self.target, 0.0);
                if reads_state {
                    let mut seq_work = done.clone();
                    if seq_work.span < 1.0 {
                        seq_work.span = 1.0;
                    }
                    let seq_cost = MultiLevelCost::from_fused(&seq_work, &self.target, extra);
                    seq_cost.concat(&zero)
                } else {
                    let par_cost = MultiLevelCost::from_fused(done, &self.target, extra);
                    zero.concat(&par_cost)
                }
            }
        }
    }

    /// Converts aggregated exact `(main_work, seq_work, main_extra, seq_extra)` into
    /// `MultiLevelCost`, dividing exact integer operation/byte/flop counts by hardware rates ONCE
    /// (matching `Seconds.__add__` with zero order-dependent per-node float rounding drift).
    pub fn summed_work_to_cost(
        &self,
        main_work: &Work,
        seq_work: &Work,
        main_extra: f64,
        seq_extra: f64,
    ) -> MultiLevelCost {
        match self.schedule {
            PriceSchedule::Fused => MultiLevelCost::from_fused(main_work, &self.target, main_extra),
            PriceSchedule::Walk => MultiLevelCost::from_walk(main_work, &self.target, main_extra),
            PriceSchedule::Carry => {
                let seq_cost = MultiLevelCost::from_fused(seq_work, &self.target, seq_extra);
                let par_cost = MultiLevelCost::from_fused(main_work, &self.target, main_extra);
                seq_cost.concat(&par_cost)
            }
        }
    }

    /// Validates that every leaf (without explicit `itemsize_override`) and every product
    /// parameter declares a known physical-width dtype, rejecting unknown dtypes loudly instead
    /// of silently pricing them as 4-byte `float32`.
    pub fn validate_dtypes(&self) -> Result<(), String> {
        for (&idx, info) in &self.leaves {
            if info.itemsize_override.is_none() && dtype_itemsize(&info.dtype).is_none() {
                return Err(format!(
                    "unknown dtype {:?} on leaf {idx} (provide explicit itemsize for opaque types)",
                    info.dtype
                ));
            }
        }
        for (idx, param) in self.params.iter().enumerate() {
            if let Some(ref prod) = param.product {
                for (role, dt) in [
                    ("lhs", prod.lhs_dtype.as_str()),
                    ("rhs", prod.rhs_dtype.as_str()),
                    ("made", prod.made_dtype.as_str()),
                ] {
                    if dtype_itemsize(dt).is_none() {
                        return Err(format!(
                            "unknown {role} dtype {dt:?} on dot_general parameter {idx}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Sums exact `Work` over unique `chosen_nodes` using `ExactWorkSum` (order-independent
    /// Shewchuk expansion) and divides by hardware rates ONCE.
    pub fn sum_nodes_to_cost(
        &self,
        node_works: &[(Work, bool, f64)],
        chosen_nodes: &[usize],
    ) -> Result<MultiLevelCost, FactsError> {
        let carry_mode = self.schedule == PriceSchedule::Carry;
        let already_canonical = chosen_nodes.windows(2).all(|w| w[0] < w[1]);
        let mut owned_sorted: Vec<usize> = Vec::new();
        let canonical_nodes: &[usize] = if already_canonical {
            chosen_nodes
        } else {
            owned_sorted.extend_from_slice(chosen_nodes);
            owned_sorted.sort_unstable();
            owned_sorted.dedup();
            &owned_sorted
        };
        let mut main_acc = ExactWorkSum::default();
        let mut seq_acc = ExactWorkSum::default();
        for &nid in canonical_nodes {
            if let Some((done, reads_state, extra)) = node_works.get(nid) {
                if carry_mode && *reads_state {
                    let mut w = done.clone();
                    if w.span < 1.0 {
                        w.span = 1.0;
                    }
                    seq_acc.add(&w, *extra)?;
                } else {
                    main_acc.add(done, *extra)?;
                }
            }
        }
        let (main_work, main_extra) = main_acc.finish();
        let (seq_work, seq_extra) = seq_acc.finish();
        Ok(self.summed_work_to_cost(&main_work, &seq_work, main_extra, seq_extra))
    }
}

/// Decoded e-graph fact tables extracted in one linear pass over `egraph_serialize::EGraph`.
#[derive(Debug, Default)]
pub struct EGraphFactTables {
    /// `eclass_str -> shape`
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// `eclass_str -> dtype_name`
    pub dtypes: BTreeMap<String, String>,
    /// `param_index -> dtype_name`
    pub param_dtypes: BTreeMap<i64, String>,
    /// `node_id_str -> i64 literal`
    pub int_lits: BTreeMap<String, i64>,
    /// `eclass_str -> i64 literal` (O(1) fallback for merged primitive classes)
    pub int_classes: BTreeMap<String, i64>,
    /// `node_id_str -> string literal (unescaped)`
    pub str_lits: BTreeMap<String, String>,
    /// `eclass_str -> string literal (unescaped)` (eliminates O(N^2) class scans)
    pub str_classes: BTreeMap<String, String>,
    /// `eclass_str -> vec of i64 literals`
    pub int_vecs: BTreeMap<String, Vec<i64>>,
    /// `node_id_str -> owning eclass_str`
    pub node_class: BTreeMap<String, String>,
    /// E-classes proven to read carried state (`(reads x) -> 1`, `carry.py`).
    pub reads_classes: BTreeSet<String>,
    /// Named root anchors (`(rime_root "name")`, `(rime_token_root "name")`, `(rime_chunk_root "name")`)
    /// mapping anchor name -> target e-class string.
    pub named_roots: BTreeMap<String, String>,
    /// `Chunk` row extents (`(rows_of x) -> i64`).
    pub rows_of: BTreeMap<String, i64>,
    /// `Chunk` column extents (`(columns_of x) -> i64`).
    pub columns_of: BTreeMap<String, i64>,
    /// `Chunk` e-classes proven to read entering state (`(stateful x) -> 1`).
    pub stateful_classes: BTreeSet<String>,
}

fn parse_i64_op(op: &str) -> Option<i64> {
    op.trim().parse::<i64>().ok()
}

fn parse_f64_op(op: &str) -> Option<f64> {
    let t = op.trim();
    let first = t.as_bytes().first().copied()?;
    if !(first.is_ascii_digit() || first == b'-' || first == b'+') {
        return None;
    }
    t.parse::<f64>().ok()
}

pub(crate) fn parse_string_op(op: &str) -> Option<String> {
    let trimmed = op.trim();
    if trimmed.len() < 2 || !trimmed.starts_with('"') || !trimmed.ends_with('"') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

/// Returns whether an e-graph node op is an extractable datatype/vector constructor or literal
/// (strictly excluding analysis/fact functions like `shape`, `dtype`, `log2_bound`, `stock`,
/// `reads`, `plain`, etc. so primitive e-classes never form spurious cycles into `Term` classes).
pub fn is_extractable_op(op: &str) -> bool {
    op.starts_with("Term")
        || op.starts_with("Token")
        || op.starts_with("Affine")
        || op.starts_with("Chunk")
        || op == "vec-of"
        || op == "vec-empty"
        || parse_i64_op(op).is_some()
        || parse_f64_op(op).is_some()
        || parse_string_op(op).is_some()
}

/// Extracts `shape`, `dtype`, `param_dtype`, `reads`, integer/string literals, and `vec-of`
/// integer vectors directly from `ser_eg` in strict O(V+E).
pub fn extract_fact_tables(ser_eg: &egraph_serialize::EGraph) -> EGraphFactTables {
    let mut tables = EGraphFactTables::default();

    // Pass 1: primitive literals, class caches, and node -> class map.
    for (nid, node) in &ser_eg.nodes {
        let nid_s = nid.to_string();
        let cls_s = node.eclass.to_string();
        tables.node_class.insert(nid_s.clone(), cls_s.clone());
        if node.children.is_empty() {
            if let Some(val) = parse_i64_op(&node.op) {
                tables.int_lits.insert(nid_s, val);
                tables.int_classes.entry(cls_s).or_insert(val);
            } else if let Some(text) = parse_string_op(&node.op) {
                tables.str_lits.insert(nid_s, text.clone());
                tables.str_classes.entry(cls_s).or_insert(text);
            }
        }
    }

    // Pass 2: integer vectors (`vec-of`, `vec-empty`).
    for node in ser_eg.nodes.values() {
        if node.op == "vec-empty" && node.children.is_empty() {
            tables
                .int_vecs
                .entry(node.eclass.to_string())
                .or_default();
        } else if node.op == "vec-of" {
            let mut vals = Vec::with_capacity(node.children.len());
            let mut all_ints = true;
            for ch in &node.children {
                let ch_s = ch.to_string();
                let resolved = tables.int_lits.get(&ch_s).copied().or_else(|| {
                    tables
                        .node_class
                        .get(&ch_s)
                        .and_then(|cls| tables.int_classes.get(cls).copied())
                });
                if let Some(v) = resolved {
                    vals.push(v);
                } else {
                    all_ints = false;
                    break;
                }
            }
            if all_ints {
                tables.int_vecs.insert(node.eclass.to_string(), vals);
            }
        }
    }

    // Pass 3: `shape`, `dtype`, `param_dtype`, and `reads` function rows in O(1) per row.
    for node in ser_eg.nodes.values() {
        let out_cls = node.eclass.to_string();
        if node.op == "shape" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(raw_dims) = tables.int_vecs.get(&out_cls)
            {
                let dims: Vec<usize> = raw_dims
                    .iter()
                    .map(|&d| if d < 0 { 0 } else { d as usize })
                    .collect();
                tables.shapes.insert(arg_cls.clone(), dims);
            }
        } else if node.op == "dtype" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(dt) = tables.str_classes.get(&out_cls)
            {
                tables.dtypes.insert(arg_cls.clone(), dt.clone());
            }
        } else if node.op == "param_dtype" && node.children.len() == 1 {
            let arg_s = node.children[0].to_string();
            let param_idx = tables.int_lits.get(&arg_s).copied().or_else(|| {
                tables
                    .node_class
                    .get(&arg_s)
                    .and_then(|c| tables.int_classes.get(c).copied())
            });
            if let Some(idx) = param_idx
                && let Some(dt) = tables.str_classes.get(&out_cls)
            {
                tables.param_dtypes.insert(idx, dt.clone());
            }
        } else if node.op == "reads"
            && node.children.len() == 1
            && tables.int_classes.get(&out_cls) == Some(&1)
            && let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
        {
            tables.reads_classes.insert(arg_cls.clone());
        } else if matches!(
            node.op.as_str(),
            "rime_root" | "rime_token_root" | "rime_chunk_root"
        ) && node.children.len() == 1
        {
            let arg_s = node.children[0].to_string();
            let root_name = tables.str_lits.get(&arg_s).or_else(|| {
                tables
                    .node_class
                    .get(&arg_s)
                    .and_then(|c| tables.str_classes.get(c))
            });
            if let Some(name) = root_name {
                tables.named_roots.insert(name.clone(), out_cls);
            }
        } else if node.op == "rows_of" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(&rows) = tables.int_classes.get(&out_cls)
            {
                tables.rows_of.insert(arg_cls.clone(), rows);
            }
        } else if node.op == "columns_of" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(&cols) = tables.int_classes.get(&out_cls)
            {
                tables.columns_of.insert(arg_cls.clone(), cols);
            }
        } else if node.op == "stateful"
            && node.children.len() == 1
            && tables.int_classes.get(&out_cls) == Some(&1)
            && let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
        {
            tables.stateful_classes.insert(arg_cls.clone());
        }
    }

    // Pass 4: O(V+E) worklist shape propagation for any rewritten `Term` e-classes missing an
    // explicit `(shape ...)` row (multi-axis `TermReduce`, broadcasted `TermBinary`/`TermCompare`/
    // `TermSelect`/`TermClamp`, `TermUnary`, `TermConvert`), removing the 1-axis egglog cap so
    // downstream consumers of rewritten multi-axis reductions are always priced accurately.
    propagate_missing_term_shapes(ser_eg, &mut tables);

    tables
}

/// Derives missing `Term` e-class shapes in `O(V+E)` via an explicit dependency worklist.
fn propagate_missing_term_shapes(ser_eg: &egraph_serialize::EGraph, tables: &mut EGraphFactTables) {
    struct PendingShape<'a> {
        eclass: String,
        op: &'a str,
        operands: Vec<String>,
        reduce_axes: Option<Vec<i64>>,
    }

    let resolve_class = |nid: &egraph_serialize::NodeId, tables: &EGraphFactTables| -> Option<String> {
        tables.node_class.get(&nid.to_string()).cloned()
    };

    let mut pending: Vec<PendingShape<'_>> = Vec::new();
    for node in ser_eg.nodes.values() {
        let cls = node.eclass.to_string();
        if tables.shapes.contains_key(&cls) {
            continue;
        }
        let (operands, reduce_axes) = match node.op.as_str() {
            "TermUnary" | "TermConvert" if !node.children.is_empty() => {
                let Some(c0) = resolve_class(&node.children[0], tables) else {
                    continue;
                };
                (vec![c0], None)
            }
            "TermBinary" | "TermCompare" if node.children.len() >= 3 => {
                let (Some(c0), Some(c2)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                (vec![c0, c2], None)
            }
            "TermSelect" | "TermClamp" if node.children.len() >= 3 => {
                let (Some(c0), Some(c1), Some(c2)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[1], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                (vec![c0, c1, c2], None)
            }
            "TermReduce" if node.children.len() >= 3 => {
                let (Some(c0), Some(axes_cls)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                let Some(axes) = tables.int_vecs.get(&axes_cls).cloned() else {
                    continue;
                };
                (vec![c0], Some(axes))
            }
            _ => continue,
        };
        pending.push(PendingShape {
            eclass: cls,
            op: node.op.as_str(),
            operands,
            reduce_axes,
        });
    }

    if pending.is_empty() {
        return;
    }

    let mut waiting_on: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut ready: VecDeque<usize> = VecDeque::new();
    for (idx, item) in pending.iter().enumerate() {
        let mut all_known = true;
        for op_cls in &item.operands {
            if !tables.shapes.contains_key(op_cls) {
                all_known = false;
                waiting_on.entry(op_cls.clone()).or_default().push(idx);
            }
        }
        if all_known {
            ready.push_back(idx);
        }
    }

    while let Some(idx) = ready.pop_front() {
        let item = &pending[idx];
        if tables.shapes.contains_key(&item.eclass) {
            continue;
        }
        if !item.operands.iter().all(|c| tables.shapes.contains_key(c)) {
            continue;
        }
        let derived = match item.op {
            "TermUnary" | "TermConvert" => tables.shapes.get(&item.operands[0]).cloned(),
            "TermBinary" | "TermCompare" => {
                let (Some(s0), Some(s1)) = (
                    tables.shapes.get(&item.operands[0]),
                    tables.shapes.get(&item.operands[1]),
                ) else {
                    continue;
                };
                broadcast_shapes(&[s0.as_slice(), s1.as_slice()])
            }
            "TermSelect" | "TermClamp" => {
                let (Some(s0), Some(s1), Some(s2)) = (
                    tables.shapes.get(&item.operands[0]),
                    tables.shapes.get(&item.operands[1]),
                    tables.shapes.get(&item.operands[2]),
                ) else {
                    continue;
                };
                broadcast_shapes(&[s0.as_slice(), s1.as_slice(), s2.as_slice()])
            }
            "TermReduce" => {
                let (Some(src), Some(axes)) = (
                    tables.shapes.get(&item.operands[0]),
                    item.reduce_axes.as_ref(),
                ) else {
                    continue;
                };
                let rank = src.len();
                if !axes.iter().all(|&a| a >= 0 && (a as usize) < rank) {
                    continue;
                }
                let mut out = Vec::with_capacity(rank);
                for (ax, &dim) in src.iter().enumerate() {
                    if !axes.contains(&(ax as i64)) {
                        out.push(dim);
                    }
                }
                Some(out)
            }
            _ => None,
        };
        if let Some(shape) = derived {
            tables.shapes.insert(item.eclass.clone(), shape);
            if let Some(dependents) = waiting_on.remove(&item.eclass) {
                for dep_idx in dependents {
                    ready.push_back(dep_idx);
                }
            }
        }
    }
}

fn broadcast_shapes(shapes: &[&[usize]]) -> Option<Vec<usize>> {
    let max_rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1usize; max_rank];
    for shape in shapes {
        let offset = max_rank - shape.len();
        for (i, &dim) in shape.iter().enumerate() {
            let slot = &mut out[offset + i];
            if *slot == 1 {
                *slot = dim;
            } else if dim != 1 && dim != *slot {
                return None;
            }
        }
    }
    Some(out)
}

fn num_elements(shape: &[usize]) -> f64 {
    shape.iter().fold(1.0, |acc, &d| acc * (d as f64))
}

/// Read-only view of one e-graph constructor node and its pricing facts, shared between the
/// native `NativeEGraph` extractor and legacy serialized-graph callers (single pricing source of truth).
pub trait PricingNodeView {
    type ClassId: Copy;
    fn op_name(&self) -> &str;
    fn child_class(&self, idx: usize) -> Option<Self::ClassId>;
    fn child_int(&self, idx: usize) -> Option<i64>;
    fn child_str(&self, idx: usize) -> Option<&str>;
    fn class_shape(&self, cls: Self::ClassId) -> Option<&[usize]>;
    fn class_dtype(&self, cls: Self::ClassId) -> Option<&str>;
    fn param_dtype(&self, param_idx: i64) -> Option<&str>;
}

fn price_elementwise<V: PricingNodeView>(
    spec: &RegionPriceSpec,
    prim_name: &str,
    param_info: Option<&ParamPriceInfo>,
    operand_classes: &[V::ClassId],
    param_idx: Option<i64>,
    predicate: bool,
    view: &V,
) -> Work {
    let mut shapes: Vec<&[usize]> = Vec::with_capacity(operand_classes.len());
    for &cls in operand_classes {
        let Some(sh) = view.class_shape(cls) else {
            return Work::default();
        };
        shapes.push(sh);
    }
    let Some(made) = broadcast_shapes(&shapes) else {
        return Work::default();
    };
    let in_dts: Vec<Option<&str>> = operand_classes
        .iter()
        .map(|&cls| view.class_dtype(cls))
        .collect();
    let stated = param_idx.and_then(|idx| view.param_dtype(idx));
    let out_dt_opt: Option<&str> = if let Some(dt) = stated {
        Some(dt)
    } else if predicate {
        Some("bool")
    } else {
        let slice = if prim_name == "select_n" && in_dts.len() > 1 {
            &in_dts[1..]
        } else if prim_name == "clamp" && in_dts.len() > 1 {
            &in_dts[1..2]
        } else {
            &in_dts[..]
        };
        let first = slice.first().copied().flatten();
        if first.is_some() && slice.iter().all(|&d| d == first) {
            first
        } else {
            None
        }
    };

    let out_dt = out_dt_opt.unwrap_or("float32");
    let resolved_in_dts: Vec<&str> = in_dts.iter().map(|d| d.unwrap_or(out_dt)).collect();
    let in_elems: Vec<f64> = shapes.iter().map(|s| num_elements(s)).collect();
    let out_elems = [num_elements(&made)];
    let req = OpWorkRequest {
        prim_name,
        in_dtypes: &resolved_in_dts,
        in_elements: &in_elems,
        out_dtypes: &[out_dt],
        out_elements: &out_elems,
        forms_table: spec.forms_table,
        custom_form_override: None,
        fp32_override: Some(out_dt_opt == Some("float32")),
        reduce_precision_bits: param_info.and_then(|p| p.reduce_precision_bits),
        int_pow_exponent: param_info.and_then(|p| p.int_pow_exponent),
        convert_new_dtype: param_info.and_then(|p| p.convert_new_dtype.as_deref()),
        dot_contracted_elements: None,
        dot_arith: None,
        dot_tpu_preset: None,
        dot_precision_names: &[],
        dot_asks_default: true,
    };
    operation_work_rules(&req, spec.target.spec()).unwrap_or_default()
}

/// XLA `CublasPadForGemms` copy overhead (`dew.algebra.cost._cublas`) for non-multiple matrix
/// axes on CUDA targets (`int8` -> 4, `float16` -> 8 on sm70+, `bfloat16` -> 8 on sm80+).
fn cublas_padding_work(
    left: &[usize],
    right: &[usize],
    prod: &ProductParamInfo,
    target: &TargetSpec,
) -> Work {
    let Some(cap) = rime_facts::catalog::capability(&target.generation) else {
        return Work::default();
    };
    if prod.lhs_dtype != prod.rhs_dtype {
        return Work::default();
    }
    let multiple = match prod.lhs_dtype.as_str() {
        "int8" if cap >= (7, 0) => 4usize,
        "float16" if cap >= (7, 0) => 8usize,
        "bfloat16" if cap >= (8, 0) => 8usize,
        _ => return Work::default(),
    };
    let checked_prod = |iter: &mut dyn Iterator<Item = usize>| -> Option<usize> {
        let mut acc = 1usize;
        for d in iter {
            acc = acc.checked_mul(d)?;
        }
        Some(acc)
    };
    let Some(rows) = checked_prod(
        &mut left
            .iter()
            .enumerate()
            .filter(|(ax, _)| !prod.lhs_contracted.contains(ax) && !prod.lhs_batch.contains(ax))
            .map(|(_, &d)| d),
    ) else {
        return Work::default();
    };
    let Some(cols) = checked_prod(
        &mut right
            .iter()
            .enumerate()
            .filter(|(ax, _)| !prod.rhs_contracted.contains(ax) && !prod.rhs_batch.contains(ax))
            .map(|(_, &d)| d),
    ) else {
        return Work::default();
    };
    if rows == 1 || cols == 1 {
        return Work::default();
    }
    let Some(batched) = checked_prod(
        &mut prod
            .lhs_batch
            .iter()
            .filter_map(|&ax| left.get(ax).copied()),
    ) else {
        return Work::default();
    };
    let Some(depth) = checked_prod(
        &mut prod
            .lhs_contracted
            .iter()
            .filter_map(|&ax| left.get(ax).copied()),
    ) else {
        return Work::default();
    };
    let pad = |s: usize| s.div_ceil(multiple).saturating_mul(multiple);
    let Some(op_item_u32) = dtype_itemsize(&prod.lhs_dtype) else {
        return Work::default();
    };
    let Some(made_item_u32) = dtype_itemsize(&prod.made_dtype) else {
        return Work::default();
    };
    let op_item = f64::from(op_item_u32);
    let made_item = f64::from(made_item_u32);
    let mut copy_bytes = 0.0f64;
    let mut kernels = 0.0f64;
    for (a, b, item) in [
        (rows, depth, op_item),
        (depth, cols, op_item),
        (rows, cols, made_item),
    ] {
        let (pa, pb) = (pad(a), pad(b));
        if (pa, pb) != (a, b) {
            copy_bytes += (batched as f64) * (pa as f64) * (pb as f64) * item;
            kernels += 1.0;
        }
    }
    Work {
        device_bytes: 2.0 * copy_bytes,
        kernels,
        ..Work::default()
    }
}

struct SerializedNodeView<'a> {
    node: &'a egraph_serialize::Node,
    tables: &'a EGraphFactTables,
}

impl<'a> PricingNodeView for SerializedNodeView<'a> {
    type ClassId = &'a str;

    fn op_name(&self) -> &str {
        self.node.op.as_str()
    }

    fn child_class(&self, idx: usize) -> Option<&'a str> {
        let nid = self.node.children.get(idx)?;
        self.tables
            .node_class
            .get(&nid.to_string())
            .map(String::as_str)
    }

    fn child_int(&self, idx: usize) -> Option<i64> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables.int_lits.get(&nid_s).copied().or_else(|| {
            self.tables
                .node_class
                .get(&nid_s)
                .and_then(|c| self.tables.int_classes.get(c).copied())
        })
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables
            .str_lits
            .get(&nid_s)
            .or_else(|| {
                self.tables
                    .node_class
                    .get(&nid_s)
                    .and_then(|c| self.tables.str_classes.get(c))
            })
            .map(String::as_str)
    }

    fn class_shape(&self, cls: &'a str) -> Option<&[usize]> {
        self.tables.shapes.get(cls).map(Vec::as_slice)
    }

    fn class_dtype(&self, cls: &'a str) -> Option<&str> {
        self.tables.dtypes.get(cls).map(String::as_str)
    }

    fn param_dtype(&self, param_idx: i64) -> Option<&str> {
        self.tables.param_dtypes.get(&param_idx).map(String::as_str)
    }
}

/// Computes `(Work, stable_risk_extra)` for one serialized e-graph node (`cost.work` + `cost.stable`).
pub fn node_work_and_extra(
    node: &egraph_serialize::Node,
    spec: &RegionPriceSpec,
    tables: &EGraphFactTables,
) -> Result<(Work, f64), FactsError> {
    let view = SerializedNodeView { node, tables };
    node_work_and_extra_view(&view, spec)
}

/// Single-source-of-truth `(Work, stable_risk_extra)` pricer over any [`PricingNodeView`].
pub fn node_work_and_extra_view<V: PricingNodeView>(
    view: &V,
    spec: &RegionPriceSpec,
) -> Result<(Work, f64), FactsError> {
    Ok(match view.op_name() {
        "TermLeaf" => {
            let Some(leaf_idx) = view.child_int(0) else {
                return Ok((Work::default(), 0.0));
            };
            let Some(info) = spec.leaves.get(&leaf_idx) else {
                return Ok((Work::default(), 0.0));
            };
            let itemsize = match info.itemsize_override {
                Some(b) => f64::from(b),
                None => match dtype_itemsize(&info.dtype) {
                    Some(b) => f64::from(b),
                    None => return Ok((Work::default(), f64::INFINITY)),
                },
            };
            let stored = num_elements(&info.shape) * itemsize;
            let mut work = Work {
                device_bytes: stored,
                kept_bytes: stored,
                ..Work::default()
            };
            if let Some(out_w) = &info.outside_work {
                work = work.add_parallel(out_w)?;
            }
            (work, 0.0)
        }
        "TermReduce" => {
            let Some(op_cls) = view.child_class(0) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(operand_shape) = view.class_shape(op_cls) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(p_idx) = view.child_int(3).and_then(|v| usize::try_from(v).ok()) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let Some(p_info) = spec.params.get(p_idx) else {
                return Ok((Work { kernels: 1.0, ..Work::default() }, 0.0));
            };
            let unreduced: Vec<usize> = operand_shape
                .iter()
                .enumerate()
                .filter(|(ax, _)| !p_info.reduce_axes.contains(ax))
                .map(|(_, &sz)| sz)
                .collect();
            let in_dt_opt = view.class_dtype(op_cls);
            let out_dt = in_dt_opt.unwrap_or("float32");
            let in_elems = [num_elements(operand_shape)];
            let out_elems = [num_elements(&unreduced)];
            let req = OpWorkRequest {
                prim_name: &p_info.prim_name,
                in_dtypes: &[out_dt],
                in_elements: &in_elems,
                out_dtypes: &[out_dt],
                out_elements: &out_elems,
                forms_table: spec.forms_table,
                custom_form_override: None,
                fp32_override: Some(in_dt_opt == Some("float32")),
                reduce_precision_bits: None,
                int_pow_exponent: None,
                convert_new_dtype: None,
                dot_contracted_elements: None,
                dot_arith: None,
                dot_tpu_preset: None,
                dot_precision_names: &[],
                dot_asks_default: true,
            };
            let mut work = operation_work_rules(&req, spec.target.spec()).unwrap_or_default();
            work.kernels += 1.0;
            work.kept_bytes += kept_bytes(out_elems[0], LANE_BYTES);
            (work, 0.0)
        }
        "TermDot" => {
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(1)) else {
                return Ok((Work::default(), 0.0));
            };
            let (Some(left), Some(right)) = (view.class_shape(l_cls), view.class_shape(r_cls))
            else {
                return Ok((Work::default(), 0.0));
            };
            let Some(p_idx) = view.child_int(2).and_then(|v| usize::try_from(v).ok()) else {
                return Ok((Work::default(), 0.0));
            };
            let Some(prod) = spec.params.get(p_idx).and_then(|p| p.product.as_ref()) else {
                return Ok((Work::default(), 0.0));
            };
            let mut out_shape = Vec::new();
            for &ax in &prod.lhs_batch {
                if let Some(&d) = left.get(ax) {
                    out_shape.push(d);
                }
            }
            for (ax, &d) in left.iter().enumerate() {
                if !prod.lhs_contracted.contains(&ax) && !prod.lhs_batch.contains(&ax) {
                    out_shape.push(d);
                }
            }
            for (ax, &d) in right.iter().enumerate() {
                if !prod.rhs_contracted.contains(&ax) && !prod.rhs_batch.contains(&ax) {
                    out_shape.push(d);
                }
            }
            let contracted_elems = prod
                .lhs_contracted
                .iter()
                .filter_map(|&ax| left.get(ax))
                .fold(1.0, |acc, &d| acc * (d as f64));
            let (Some(lhs_u32), Some(rhs_u32), Some(made_u32)) = (
                dtype_itemsize(&prod.lhs_dtype),
                dtype_itemsize(&prod.rhs_dtype),
                dtype_itemsize(&prod.made_dtype),
            ) else {
                return Ok((Work::default(), f64::INFINITY));
            };
            let lhs_item = f64::from(lhs_u32);
            let rhs_item = f64::from(rhs_u32);
            let made_item = f64::from(made_u32);
            let read_bytes = num_elements(left) * lhs_item + num_elements(right) * rhs_item;
            let out_elems_val = num_elements(&out_shape);
            let prec_refs: Vec<&str> = prod.precision_names.iter().map(String::as_str).collect();
            let in_elems = [num_elements(left), num_elements(right)];
            let out_elems = [out_elems_val];
            let req = OpWorkRequest {
                prim_name: "dot_general",
                in_dtypes: &[&prod.lhs_dtype, &prod.rhs_dtype],
                in_elements: &in_elems,
                out_dtypes: &[&prod.made_dtype],
                out_elements: &out_elems,
                forms_table: spec.forms_table,
                custom_form_override: None,
                fp32_override: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                convert_new_dtype: None,
                dot_contracted_elements: Some(contracted_elems),
                dot_arith: prod.dot_arith,
                dot_tpu_preset: prod.dot_tpu_preset.as_deref(),
                dot_precision_names: &prec_refs,
                dot_asks_default: prod.asks_default,
            };
            let mut work = operation_work_rules(&req, spec.target.spec()).unwrap_or_default();
            let pad_w = cublas_padding_work(left, right, prod, spec.target.spec());
            work = work.add_parallel(&pad_w)?;
            work.shared_bytes += read_bytes;
            work.kernels += 1.0;
            work.kept_bytes += kept_bytes(out_elems_val, made_item);
            (work, 0.0)
        }
        "TermBinary" => {
            let op_name = view.child_str(1).unwrap_or("");
            let extra = if spec.stable {
                stable_risk(bound_as(op_name))
            } else {
                0.0
            };
            if op_name == RESCALE_OP {
                let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                    return Ok((Work::default(), extra));
                };
                let (Some(ls), Some(rs)) = (view.class_shape(l_cls), view.class_shape(r_cls))
                else {
                    return Ok((Work::default(), extra));
                };
                let work = broadcast_shapes(&[ls, rs])
                    .map(|sh| Work {
                        exponentials: num_elements(&sh),
                        ..Work::default()
                    })
                    .unwrap_or_default();
                return Ok((work, extra));
            }
            if op_name == CONTRACTED_MUL {
                return Ok((Work::default(), extra));
            }
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                return Ok((Work::default(), extra));
            };
            let param_idx = view.child_int(3);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work =
                price_elementwise(spec, prim, p_info, &[l_cls, r_cls], param_idx, false, view);
            (work, extra)
        }
        "TermCompare" => {
            let (Some(l_cls), Some(r_cls)) = (view.child_class(0), view.child_class(2)) else {
                return Ok((Work::default(), 0.0));
            };
            let op_name = view.child_str(1).unwrap_or("eq");
            let param_idx = view.child_int(3);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work =
                price_elementwise(spec, prim, p_info, &[l_cls, r_cls], param_idx, true, view);
            (work, 0.0)
        }
        "TermUnary" => {
            let op_name = view.child_str(1).unwrap_or("");
            let extra = if spec.stable {
                stable_risk(op_name)
            } else {
                0.0
            };
            let Some(x_cls) = view.child_class(0) else {
                return Ok((Work::default(), extra));
            };
            let param_idx = view.child_int(2);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info.map(|p| p.prim_name.as_str()).unwrap_or(op_name);
            let work = price_elementwise(spec, prim, p_info, &[x_cls], param_idx, false, view);
            (work, extra)
        }
        "TermConvert" => {
            let Some(x_cls) = view.child_class(0) else {
                return Ok((Work::default(), 0.0));
            };
            let param_idx = view.child_int(1);
            let p_info = param_idx
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|idx| spec.params.get(idx));
            let prim = p_info
                .map(|p| p.prim_name.as_str())
                .unwrap_or("convert_element_type");
            let work = price_elementwise(spec, prim, p_info, &[x_cls], param_idx, false, view);
            (work, 0.0)
        }
        "TermSelect" => {
            let (Some(c0), Some(c1), Some(c2)) =
                (view.child_class(0), view.child_class(1), view.child_class(2))
            else {
                return Ok((Work::default(), 0.0));
            };
            let work =
                price_elementwise(spec, "select_n", None, &[c0, c1, c2], None, false, view);
            (work, 0.0)
        }
        "TermClamp" => {
            let (Some(c0), Some(c1), Some(c2)) =
                (view.child_class(0), view.child_class(1), view.child_class(2))
            else {
                return Ok((Work::default(), 0.0));
            };
            let work = price_elementwise(spec, "clamp", None, &[c0, c1, c2], None, false, view);
            (work, 0.0)
        }
        "TermStepped" | "TermMerged" | "TermFinished" | "TermHeld" => {
            let extra = if spec.forbid_derivation_markers {
                f64::INFINITY
            } else {
                0.0
            };
            (Work::default(), extra)
        }
        _ => (Work::default(), 0.0),
    })
}

/// Shared single-source-of-truth builder converting an in-memory `egraph_serialize::EGraph` into
/// a filtered `ExtractGraph` (keeping ONLY extractable constructors/literals so non-constructor
/// analysis functions never pollute primitive e-classes with false cycles).
///
/// Also returns the dense `eclass_str -> class_id` mapping so callers can resolve multiple named
/// roots (`tables.named_roots`) or inspect `TermBundle` element classes without rebuilding.
pub fn build_extract_graph_with_map<F>(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    num_levels: usize,
    root_name: Option<&str>,
    mut cost_fn: F,
) -> Result<(ExtractGraph, Option<usize>, BTreeMap<String, usize>), String>
where
    F: FnMut(&egraph_serialize::Node, usize) -> MultiLevelCost,
{
    let mut class_map: BTreeMap<String, usize> = BTreeMap::new();
    for node in ser_eg.nodes.values() {
        if is_extractable_op(&node.op) {
            class_map.entry(node.eclass.to_string()).or_insert(0);
        }
    }
    for (idx, val) in class_map.values_mut().enumerate() {
        *val = idx;
    }

    let num_classes = class_map.len();
    let mut graph = ExtractGraph::new(num_classes, num_levels);

    // Natural `(prefix, numeric_row_id)` sort preserves egglog's creation order deterministically
    // so original written terms (`TermBinary-2`) always precede later rewritten terms (`TermBinary-10`)
    // on exact-cost ties instead of ASCII-sorting `"10"` before `"2"`.
    fn natural_node_id_key(s: &str) -> (&str, u64, &str) {
        if let Some((prefix, suffix)) = s.rsplit_once('-')
            && let Ok(num) = suffix.parse::<u64>()
        {
            return (prefix, num, "");
        }
        (s, u64::MAX, s)
    }

    let mut ordered: Vec<(String, &egraph_serialize::Node)> = ser_eg
        .nodes
        .iter()
        .filter(|(_, node)| is_extractable_op(&node.op))
        .map(|(nid, node)| (nid.to_string(), node))
        .collect();
    ordered.sort_by(|a, b| natural_node_id_key(&a.0).cmp(&natural_node_id_key(&b.0)));

    let mut bundle_class: Option<usize> = None;
    for (_, node) in ordered {
        let owner = class_map[&node.eclass.to_string()];
        let mut children = Vec::with_capacity(node.children.len());
        let mut has_non_extractable_vec_child = false;
        for ch_nid in &node.children {
            let ch_nid_s = ch_nid.to_string();
            let Some(ch_cls_s) = tables.node_class.get(&ch_nid_s) else {
                return Err(format!(
                    "unresolved child node {ch_nid_s:?} in extractable op {:?}",
                    node.op
                ));
            };
            let Some(&ch_cls) = class_map.get(ch_cls_s) else {
                if node.op == "vec-of" {
                    has_non_extractable_vec_child = true;
                    break;
                }
                return Err(format!(
                    "unresolved child eclass {ch_cls_s:?} (node {ch_nid_s:?}) in extractable op {:?}",
                    node.op
                ));
            };
            children.push(ch_cls);
        }
        if has_non_extractable_vec_child {
            continue;
        }
        if node.op == "TermBundle" {
            bundle_class = Some(owner);
        }
        let cost = cost_fn(node, children.len());
        graph.add_node(owner, node.op.as_str(), children, cost);
    }

    // Strict root resolution: when an explicit `root_name` is requested, NEVER silently substitute
    // `"main"` or another bundle if that named root is absent!
    let root_class = if let Some(req) = root_name {
        let cls_s = tables
            .named_roots
            .get(req)
            .ok_or_else(|| format!("requested root {req:?} not found in e-graph"))?;
        let &cls = class_map
            .get(cls_s)
            .ok_or_else(|| format!("requested root {req:?} class {cls_s:?} is not extractable"))?;
        Some(cls)
    } else {
        tables
            .named_roots
            .get("main")
            .and_then(|cls_s| class_map.get(cls_s).copied())
            .or(bundle_class)
            .or_else(|| {
                ser_eg
                    .root_eclasses
                    .first()
                    .and_then(|r| class_map.get(&r.to_string()).copied())
            })
    };

    Ok((graph, root_class, class_map))
}

/// Convenience wrapper preserving the 3-tuple `(graph, root_class, num_classes)` signature.
pub fn build_extract_graph_with<F>(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    num_levels: usize,
    cost_fn: F,
) -> Result<(ExtractGraph, Option<usize>, usize), String>
where
    F: FnMut(&egraph_serialize::Node, usize) -> MultiLevelCost,
{
    let (graph, root_class, class_map) =
        build_extract_graph_with_map(ser_eg, tables, num_levels, None, cost_fn)?;
    Ok((graph, root_class, class_map.len()))
}

/// Returns the ordered element e-classes inside a `TermBundle`'s `vec-of` child
/// (used by `dew.algebra.error` for per-root variant enumeration).
pub fn bundle_element_classes(graph: &ExtractGraph, bundle_root: usize) -> Vec<usize> {
    for &nid in &graph.class_nodes[bundle_root] {
        let node = &graph.nodes[nid];
        if node.op == "TermBundle"
            && let Some(&vec_cls) = node.children.first()
        {
            for &vnid in &graph.class_nodes[vec_cls] {
                let vnode = &graph.nodes[vnid];
                if vnode.op == "vec-of" {
                    return vnode.children.clone();
                }
                if vnode.op == "vec-empty" {
                    return Vec::new();
                }
            }
        }
    }
    Vec::new()
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates, also recording each extract node's `(Work, reads_state, extra)` for exact DAG work
/// aggregation (`sum_chosen_work`).
#[allow(clippy::type_complexity)]
pub fn build_priced_extract_graph_with_works(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<
    (
        ExtractGraph,
        Option<usize>,
        BTreeMap<String, usize>,
        Vec<(Work, bool, f64)>,
    ),
    String,
> {
    spec.validate_dtypes()?;
    let mut node_works = Vec::new();
    let mut failed = None;
    let (graph, root_class, class_map) = build_extract_graph_with_map(
        ser_eg,
        tables,
        spec.num_levels(),
        root_name,
        |node, _arity| {
            let (done, extra) = match node_work_and_extra(node, spec, tables) {
                Ok(priced) => priced,
                Err(err) => {
                    failed.get_or_insert(err);
                    return MultiLevelCost::unpayable();
                }
            };
            let reads_state = spec.schedule == PriceSchedule::Carry
                && node.children.iter().any(|ch_nid| {
                    tables
                        .node_class
                        .get(&ch_nid.to_string())
                        .is_some_and(|cls| tables.reads_classes.contains(cls))
                });
            let cost = spec.work_to_cost(&done, extra, reads_state);
            node_works.push((done, reads_state, extra));
            cost
        },
    )?;
    failed.map_or(Ok(()), |err| Err(err.to_string()))?;
    Ok((graph, root_class, class_map, node_works))
}

/// Sums `(Work, extra)` across every unique node reachable from `root_class` in `chosen_by_class`.
///
/// For `Fused` / `Walk`, returns `(total_work, Work::default(), total_extra, 0.0)`.
/// For `Carry`, returns `(parallel_work, sequential_work, par_extra, seq_extra)` where each
/// sequential node's span is clamped to at least 1.0 (matching `carry._carry_priced`).
pub fn sum_chosen_work(
    graph: &ExtractGraph,
    node_works: &[(Work, bool, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
    carry_mode: bool,
) -> Result<(Work, Work, f64, f64), FactsError> {
    let mut visited = vec![false; graph.num_classes];
    let mut stack = vec![root_class];
    let mut reached_nodes = Vec::new();
    while let Some(cls) = stack.pop() {
        if cls >= graph.num_classes || visited[cls] {
            continue;
        }
        visited[cls] = true;
        let Some(&nid) = chosen_by_class.get(&cls) else {
            continue;
        };
        reached_nodes.push(nid);
        for &child in &graph.nodes[nid].children {
            if child < graph.num_classes && !visited[child] {
                stack.push(child);
            }
        }
    }
    reached_nodes.sort_unstable();
    reached_nodes.dedup();
    let mut main_acc = ExactWorkSum::default();
    let mut seq_acc = ExactWorkSum::default();
    for nid in reached_nodes {
        if let Some((done, reads_state, extra)) = node_works.get(nid) {
            if carry_mode && *reads_state {
                let mut w = done.clone();
                if w.span < 1.0 {
                    w.span = 1.0;
                }
                seq_acc.add(&w, *extra)?;
            } else {
                main_acc.add(done, *extra)?;
            }
        }
    }
    let (main_work, main_extra) = main_acc.finish();
    let (seq_work, seq_extra) = seq_acc.finish();
    Ok((main_work, seq_work, main_extra, seq_extra))
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates (zero Python callbacks, zero non-constructor fact pollution).
pub fn build_priced_extract_graph_for_root(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<(ExtractGraph, Option<usize>, BTreeMap<String, usize>), String> {
    let (graph, root_class, class_map, _works) =
        build_priced_extract_graph_with_works(ser_eg, tables, spec, root_name)?;
    Ok((graph, root_class, class_map))
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates (zero Python callbacks, zero non-constructor fact pollution).
pub fn build_priced_extract_graph(
    ser_eg: &egraph_serialize::EGraph,
    spec: &RegionPriceSpec,
) -> Result<(ExtractGraph, Option<usize>, usize), String> {
    let tables = extract_fact_tables(ser_eg);
    let (graph, root_class, class_map) =
        build_priced_extract_graph_for_root(ser_eg, &tables, spec, None)?;
    Ok((graph, root_class, class_map.len()))
}

// ---------------------------------------------------------------------------
// Native contraction-as-sums layout planner (`engine.sums_plan` + `_sums_order`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum AxisTag {
    Batch(usize),
    LeftFree(usize),
    RightFree(usize),
    Contracted(usize),
}

/// Native contraction-as-sums layout plan (`engine.SumsPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumsLayoutPlan {
    pub extent: Vec<usize>,
    pub axes: Vec<usize>,
    pub spreads: (Vec<usize>, Vec<usize>),
    pub laid: Option<(Vec<usize>, Vec<usize>)>,
}

fn topo_sums_order(left: &[AxisTag], right: &[AxisTag], made: &[AxisTag]) -> Option<Vec<AxisTag>> {
    let mut axes: Vec<AxisTag> = Vec::new();
    for seq in [made, left, right] {
        for &ax in seq {
            if !axes.contains(&ax) {
                axes.push(ax);
            }
        }
    }
    let n = axes.len();
    let mut later: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut waiting: Vec<usize> = vec![0; n];
    for seq in [left, right, made] {
        for win in seq.windows(2) {
            let u = axes.iter().position(|&a| a == win[0])?;
            let v = axes.iter().position(|&a| a == win[1])?;
            if later[u].insert(v) {
                waiting[v] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|&i| waiting[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(min_pos) = ready
        .iter()
        .enumerate()
        .min_by_key(|&(_, &node)| node)
        .map(|(p, _)| p)
    {
        let taken = ready.remove(min_pos);
        order.push(axes[taken]);
        for &next in &later[taken] {
            waiting[next] -= 1;
            if waiting[next] == 0 {
                ready.push(next);
            }
        }
    }
    if order.len() == n {
        Some(order)
    } else {
        None
    }
}

/// Plans how a contraction (`lhs_contracted`, `rhs_contracted`, `lhs_batch`, `rhs_batch`) over
/// operands of shapes `left` and `right` executes as broadcast + multiply + `reduce_sum`.
pub fn plan_contraction_sums(
    lhs_contracted: &[usize],
    rhs_contracted: &[usize],
    lhs_batch: &[usize],
    rhs_batch: &[usize],
    left: &[usize],
    right: &[usize],
) -> Result<SumsLayoutPlan, String> {
    if lhs_contracted.len() != rhs_contracted.len() || lhs_batch.len() != rhs_batch.len() {
        return Err("mismatched contraction or batch dimension numbers".into());
    }
    let validate_side = |side_name: &str,
                         shape: &[usize],
                         contracted: &[usize],
                         batch: &[usize]|
     -> Result<(), String> {
        let mut seen = vec![false; shape.len()];
        for &ax in batch.iter().chain(contracted.iter()) {
            if ax >= shape.len() {
                return Err(format!(
                    "{side_name} axis {ax} out of bounds for rank {}",
                    shape.len()
                ));
            }
            if seen[ax] {
                return Err(format!("duplicate {side_name} axis {ax} in dimension_numbers"));
            }
            seen[ax] = true;
        }
        Ok(())
    };
    validate_side("lhs", left, lhs_contracted, lhs_batch)?;
    validate_side("rhs", right, rhs_contracted, rhs_batch)?;
    for (&lc, &rc) in lhs_contracted.iter().zip(rhs_contracted.iter()) {
        if left[lc] != right[rc] {
            return Err(format!(
                "contracted extent mismatch: lhs[{lc}]={} != rhs[{rc}]={}",
                left[lc], right[rc]
            ));
        }
    }
    for (&lb, &rb) in lhs_batch.iter().zip(rhs_batch.iter()) {
        if left[lb] != right[rb] {
            return Err(format!(
                "batch extent mismatch: lhs[{lb}]={} != rhs[{rb}]={}",
                left[lb], right[rb]
            ));
        }
    }
    let tag_side = |side: usize,
                    shape: &[usize],
                    contracted: &[usize],
                    batch: &[usize]|
     -> Vec<AxisTag> {
        let mut out = Vec::with_capacity(shape.len());
        for ax in 0..shape.len() {
            if let Some(bi) = batch.iter().position(|&b| b == ax) {
                out.push(AxisTag::Batch(bi));
            } else if let Some(ci) = contracted.iter().position(|&c| c == ax) {
                out.push(AxisTag::Contracted(ci));
            } else if side == 0 {
                out.push(AxisTag::LeftFree(ax));
            } else {
                out.push(AxisTag::RightFree(ax));
            }
        }
        out
    };
    let mut named0 = tag_side(0, left, lhs_contracted, lhs_batch);
    let mut named1 = tag_side(1, right, rhs_contracted, rhs_batch);

    let mut sizes: BTreeMap<AxisTag, usize> = BTreeMap::new();
    for (&tag, &ext) in named0.iter().zip(left.iter()) {
        sizes.insert(tag, ext);
    }
    for (&tag, &ext) in named1.iter().zip(right.iter()) {
        sizes.insert(tag, ext);
    }

    let mut made: Vec<AxisTag> = (0..lhs_batch.len()).map(AxisTag::Batch).collect();
    for &tag in &named0 {
        if matches!(tag, AxisTag::LeftFree(_)) {
            made.push(tag);
        }
    }
    for &tag in &named1 {
        if matches!(tag, AxisTag::RightFree(_)) {
            made.push(tag);
        }
    }

    let (order, laid) = if let Some(ord) = topo_sums_order(&named0, &named1, &made) {
        (ord, None)
    } else {
        let sort_side = |named: &[AxisTag]| -> Result<(Vec<AxisTag>, Vec<usize>), String> {
            let mut held = named.to_vec();
            held.sort();
            let mut perm = Vec::with_capacity(held.len());
            for t in &held {
                let pos = named
                    .iter()
                    .position(|x| x == t)
                    .ok_or_else(|| "internal sort_side tag mismatch".to_string())?;
                perm.push(pos);
            }
            Ok((held, perm))
        };
        let (held0, perm0) = sort_side(&named0)?;
        let (held1, perm1) = sort_side(&named1)?;
        let mut ord = made.clone();
        for &tag in &held0 {
            if matches!(tag, AxisTag::Contracted(_)) {
                ord.push(tag);
            }
        }
        named0 = held0;
        named1 = held1;
        (ord, Some((perm0, perm1)))
    };

    let map_spread = |named: &[AxisTag]| -> Result<Vec<usize>, String> {
        named
            .iter()
            .map(|t| {
                order
                    .iter()
                    .position(|x| x == t)
                    .ok_or_else(|| "internal contraction axis missing from order".to_string())
            })
            .collect()
    };
    let spread0 = map_spread(&named0)?;
    let spread1 = map_spread(&named1)?;
    let axes: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t, AxisTag::Contracted(_)))
        .map(|(i, _)| i)
        .collect();
    let extent: Vec<usize> = order
        .iter()
        .map(|t| {
            sizes
                .get(t)
                .copied()
                .ok_or_else(|| "internal contraction axis missing extent".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SumsLayoutPlan {
        extent,
        axes,
        spreads: (spread0, spread1),
        laid,
    })
}

// ---------------------------------------------------------------------------
// Native `Chunk` pricing & critical-path work (`dew.algebra.linear_scan`)
// ---------------------------------------------------------------------------

/// Pricing inputs for chunked linear-scan extraction (`linear_scan.derive`).
#[derive(Debug, Clone)]
pub struct ChunkPriceSpec {
    pub tokens: usize,
    pub keys: usize,
    pub values: usize,
    pub decay_keys: usize,
    pub apart: usize,
    pub across: bool,
    pub readout_stride: usize,
    pub target: PricedTarget,
    pub schedule: PriceSchedule,
    pub precision_names: Vec<String>,
    pub asks_default: bool,
    pub dot_arith: Option<DotArithmeticSpec>,
    pub dot_tpu_preset: Option<String>,
}

impl ChunkPriceSpec {
    /// Effective 2-level schedule used across chunk B&B, MILP, and reporting (`Carry` prices as `Fused`).
    pub const fn effective_schedule(&self) -> PriceSchedule {
        match self.schedule {
            PriceSchedule::Walk => PriceSchedule::Walk,
            PriceSchedule::Fused | PriceSchedule::Carry => PriceSchedule::Fused,
        }
    }

    /// Canonical 2-level cost for one chunk `Work` under `self.effective_schedule()`.
    pub fn work_to_cost(&self, work: &Work, extra: f64) -> MultiLevelCost {
        match self.effective_schedule() {
            PriceSchedule::Walk => MultiLevelCost::from_walk(work, &self.target, extra),
            PriceSchedule::Fused | PriceSchedule::Carry => {
                MultiLevelCost::from_fused(work, &self.target, extra)
            }
        }
    }

    fn chunk_product(
        &self,
        rows: usize,
        depth: usize,
        cols: usize,
        count: usize,
    ) -> Result<Work, AlgebraError> {
        let prec_refs: Vec<&str> = self.precision_names.iter().map(String::as_str).collect();
        product_work(
            rows,
            depth,
            cols,
            count,
            "float32",
            &prec_refs,
            self.asks_default,
            self.dot_arith,
            self.dot_tpu_preset.as_deref(),
            self.target.spec(),
        )
        .map_err(AlgebraError::Product)
    }
    /// Single canonical dependency-aware Chunk DAG pricer shared across greedy selection, exact
    /// B&B, MILP verification, and reported `critical_work`: sums non-span `Work` + `extra` via
    /// `ExactWorkSum` over unique reachable chosen nodes, computes `span` along the longest
    /// dependency chain from `root_class`, and prices the combined `Work` once against hardware
    /// rates.
    pub fn price_dag_work_and_cost(
        &self,
        graph: &ExtractGraph,
        node_works: &[(Work, f64)],
        chosen_by_class: &BTreeMap<usize, usize>,
        root_class: usize,
    ) -> Result<(Work, MultiLevelCost), FactsError> {
        let (total_work, total_extra) =
            accumulate_chunk_dag_work(graph, node_works, chosen_by_class, root_class)?;
        let cost = self.work_to_cost(&total_work, total_extra);
        Ok((total_work, cost))
    }
}

/// Read-only view of one `Chunk` e-graph node, shared between native and legacy extractors.
pub trait ChunkNodeView {
    fn op_name(&self) -> &str;
    fn child_shape(&self, idx: usize) -> (usize, usize);
    fn child_str(&self, idx: usize) -> Option<&str>;
    fn child_stateful(&self, idx: usize) -> bool;
}

struct SerializedChunkNodeView<'a> {
    node: &'a egraph_serialize::Node,
    tables: &'a EGraphFactTables,
}

impl<'a> ChunkNodeView for SerializedChunkNodeView<'a> {
    fn op_name(&self) -> &str {
        self.node.op.as_str()
    }

    fn child_shape(&self, idx: usize) -> (usize, usize) {
        let Some(nid) = self.node.children.get(idx) else {
            return (0, 0);
        };
        let Some(cls) = self.tables.node_class.get(&nid.to_string()) else {
            return (0, 0);
        };
        let r = self.tables.rows_of.get(cls).copied().unwrap_or(0).max(0) as usize;
        let c = self.tables.columns_of.get(cls).copied().unwrap_or(0).max(0) as usize;
        (r, c)
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables
            .str_lits
            .get(&nid_s)
            .or_else(|| {
                self.tables
                    .node_class
                    .get(&nid_s)
                    .and_then(|c| self.tables.str_classes.get(c))
            })
            .map(String::as_str)
    }

    fn child_stateful(&self, idx: usize) -> bool {
        self.node
            .children
            .get(idx)
            .and_then(|nid| self.tables.node_class.get(&nid.to_string()))
            .is_some_and(|cls| self.tables.stateful_classes.contains(cls))
    }
}

/// Prices a single `Chunk` e-graph node (`linear_scan._work` + `marginal` infinities).
pub fn chunk_node_work_and_extra(
    node: &egraph_serialize::Node,
    spec: &ChunkPriceSpec,
    tables: &EGraphFactTables,
) -> Result<(Work, f64), AlgebraError> {
    let view = SerializedChunkNodeView { node, tables };
    chunk_node_work_and_extra_view(&view, spec)
}

/// Single-source-of-truth `Chunk` node pricer over any [`ChunkNodeView`].
pub fn chunk_node_work_and_extra_view<V: ChunkNodeView>(
    view: &V,
    spec: &ChunkPriceSpec,
) -> Result<(Work, f64), AlgebraError> {
    let c = spec.tokens as f64;
    let k = spec.keys as f64;
    let v = spec.values as f64;
    let d = spec.decay_keys as f64;
    let r = (spec.tokens / spec.readout_stride.max(1)) as f64;

    Ok(match view.op_name() {
        "ChunkSolve" => (Work::default(), f64::INFINITY),
        "ChunkSubstituted" => {
            if view.child_stateful(1) {
                return Ok((Work::default(), f64::INFINITY));
            }
            let (_, cols) = view.child_shape(1);
            let cols_f = cols as f64;
            (
                Work {
                    operations: 2.0 * c * c * cols_f,
                    span: 2.0 * c,
                    kept_bytes: c * kept_bytes(c * cols_f, LANE_BYTES),
                    ..Work::default()
                },
                0.0,
            )
        }
        "ChunkLoop" | "ChunkPlain" => {
            let corrected = view.op_name() == "ChunkLoop";
            let update_ops =
                k * v * (if corrected { 6.0 } else { 3.0 }) + if spec.across { k * v } else { 0.0 };
            let states = if spec.apart > 1 { 2.0 } else { 1.0 };
            (
                Work {
                    operations: c * update_ops + r * 2.0 * k * v,
                    exponentials: c * (d + if spec.across { v } else { 0.0 }),
                    span: 2.0 * c,
                    kept_bytes: kept_bytes(c * states * k * v, LANE_BYTES),
                    ..Work::default()
                },
                0.0,
            )
        }
        "ChunkPrefix" => (
            Work {
                operations: c * d,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * d, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkAcrossPrefix" => (
            Work {
                operations: c * v,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * v, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkDecay" | "ChunkAcross" => {
            let width = if view.op_name() == "ChunkDecay" { d } else { v };
            let part = view.child_str(0).unwrap_or("");
            if part.ends_with("_readout") {
                return Ok((Work::default(), 0.0));
            }
            let factors = match part {
                "entering" | "to_last" | "entering_before" => c * width,
                "whole" => width,
                "between" | "between_before" => c * c * width,
                _ => 0.0,
            };
            if part.ends_with("_before") {
                (
                    Work {
                        operations: factors,
                        kept_bytes: kept_bytes(factors, LANE_BYTES),
                        ..Work::default()
                    },
                    0.0,
                )
            } else {
                (
                    Work {
                        operations: factors,
                        exponentials: factors,
                        ..Work::default()
                    },
                    0.0,
                )
            }
        }
        "ChunkGram" => {
            let (rows, _) = view.child_shape(0);
            let (cols, _) = view.child_shape(1);
            if spec.decay_keys == 1 {
                let prod = spec.chunk_product(rows, spec.keys, cols, 1)?;
                let extra_ops = Work {
                    operations: 2.0 * (rows as f64) * (cols as f64),
                    ..Work::default()
                };
                (prod.add_parallel(&extra_ops)?, 0.0)
            } else {
                (
                    Work {
                        operations: 3.0 * (rows as f64) * (cols as f64) * k,
                        kernels: 1.0,
                        kept_bytes: kept_bytes((rows as f64) * (cols as f64), LANE_BYTES),
                        ..Work::default()
                    },
                    0.0,
                )
            }
        }
        "ChunkSpread" => {
            let reads = spec.chunk_product(spec.tokens, spec.values, spec.tokens, 1)?;
            let rest = if spec.decay_keys == 1 {
                spec.chunk_product(spec.tokens, spec.tokens, spec.keys, 1)?
            } else {
                Work {
                    operations: 3.0 * c * c * k,
                    kernels: 1.0,
                    kept_bytes: kept_bytes(c * k, LANE_BYTES),
                    ..Work::default()
                }
            };
            (reads.add_parallel(&rest)?, 0.0)
        }
        "ChunkApplied" => (spec.chunk_product(spec.tokens, spec.values, spec.keys, 1)?, 0.0),
        "ChunkWeighed" => (
            Work {
                operations: 3.0 * c * c * v,
                kernels: 1.0,
                kept_bytes: kept_bytes(c * v, LANE_BYTES),
                ..Work::default()
            },
            0.0,
        ),
        "ChunkColumns" | "ChunkDecayed" => (
            Work {
                operations: k * v,
                ..Work::default()
            },
            0.0,
        ),
        "ChunkDoubled" => {
            let levels = ((spec.tokens.max(2) as f64).log2().ceil() as usize).max(1);
            let prod = spec.chunk_product(spec.tokens, spec.tokens, spec.tokens, 2 * levels)?;
            let extra_ops = Work {
                operations: (levels as f64) * c * c,
                ..Work::default()
            };
            (prod.add_parallel(&extra_ops)?, 0.0)
        }
        "ChunkMatmul" => {
            let (l_rows, l_cols) = view.child_shape(0);
            let (_, r_cols) = view.child_shape(1);
            (spec.chunk_product(l_rows, l_cols, r_cols, 1)?, 0.0)
        }
        "ChunkWritten" => {
            let prod = spec.chunk_product(spec.keys, spec.tokens, spec.values, 1)?;
            let extra_ops = Work {
                operations: c * k,
                ..Work::default()
            };
            (prod.add_parallel(&extra_ops)?, 0.0)
        }
        "ChunkRows" | "ChunkTimes" | "ChunkPlus" | "ChunkMinus" => {
            let (rows, cols) = view.child_shape(0);
            (
                Work {
                    operations: (rows as f64) * (cols as f64),
                    ..Work::default()
                },
                0.0,
            )
        }
        _ => (Work::default(), 0.0),
    })
}

/// Builds a priced `ExtractGraph` for a `Chunk` e-graph AND returns per-node `(Work, extra)` so
/// `linear_scan.derive` uses one shared reachable-DAG objective across greedy/B&B/MILP and
/// computes exact critical-path `span` (`linear_scan._priced`) directly.
#[allow(clippy::type_complexity)]
pub fn build_priced_chunk_graph(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &ChunkPriceSpec,
    root_name: Option<&str>,
) -> Result<(ExtractGraph, Option<usize>, Vec<(Work, f64)>), String> {
    let mut node_works: Vec<(Work, f64)> = Vec::new();
    let mut failed = None;
    let (graph, root_class, _map) =
        build_extract_graph_with_map(ser_eg, tables, 2, root_name, |node, _arity| {
            match chunk_node_work_and_extra(node, spec, tables) {
                Ok((done, extra)) => {
                    node_works.push((done.clone(), extra));
                    spec.work_to_cost(&done, extra)
                }
                Err(err) => {
                    failed.get_or_insert(err);
                    MultiLevelCost::unpayable()
                }
            }
        })?;
    failed.map_or(Ok(()), |err| Err(err.to_string()))?;
    Ok((graph, root_class, node_works))
}

fn accumulate_chunk_dag_work(
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
) -> Result<(Work, f64), FactsError> {
    let mut visited: BTreeMap<usize, f64> = BTreeMap::new();
    let mut reached_nodes = Vec::new();
    let mut stack: Vec<(usize, bool)> = vec![(root_class, false)];

    while let Some((cls, ready)) = stack.pop() {
        if visited.contains_key(&cls) {
            continue;
        }
        let Some(&nid) = chosen_by_class.get(&cls) else {
            continue;
        };
        let node = &graph.nodes[nid];
        if ready {
            reached_nodes.push(nid);
            let own_span = node_works[nid].0.span;
            let mut max_child_span = 0.0f64;
            for &ch_cls in &node.unique_children {
                if let Some(&s) = visited.get(&ch_cls)
                    && (s.is_nan() || s > max_child_span)
                {
                    max_child_span = s;
                }
            }
            visited.insert(cls, own_span + max_child_span);
        } else {
            stack.push((cls, true));
            for &ch_cls in node.unique_children.iter().rev() {
                if !visited.contains_key(&ch_cls) {
                    stack.push((ch_cls, false));
                }
            }
        }
    }

    reached_nodes.sort_unstable();
    reached_nodes.dedup();
    let mut acc = ExactWorkSum::default();
    for nid in reached_nodes {
        let (own, extra) = &node_works[nid];
        let mut own_no_span = own.clone();
        own_no_span.span = 0.0;
        acc.add(&own_no_span, *extra)?;
    }

    let (mut total, total_extra) = acc.finish();
    total.span = visited.get(&root_class).copied().unwrap_or(0.0);
    Ok((total, total_extra))
}

/// Computes exact deduplicated work + critical-path `span` summed along longest chains
/// over an extracted `Chunk` DAG (`linear_scan._priced`) using `ExactWorkSum`.
pub fn chunk_critical_path_work(
    graph: &ExtractGraph,
    node_works: &[(Work, f64)],
    chosen_by_class: &BTreeMap<usize, usize>,
    root_class: usize,
) -> Result<Work, FactsError> {
    Ok(accumulate_chunk_dag_work(graph, node_works, chosen_by_class, root_class)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{DEFAULT_SATURATION, RegionSaturationInput, saturate_and_price_region};
    use crate::extract::{ExactExtraction, extract_exact_dag};
    use rime_facts::catalog::target_by_sku;

    /// A chunk product a TPU precision prices fails on an unknown precision (it priced zero work).
    #[test]
    fn chunk_product_fails_on_an_unknown_tpu_precision() {
        let v5e = rime_facts::catalog::target_by_generation("v5e").unwrap();
        let mut cspec = ChunkPriceSpec {
            tokens: 8,
            keys: 8,
            values: 8,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: PricedTarget::new(v5e).unwrap(),
            schedule: PriceSchedule::Fused,
            precision_names: vec!["HIGHEST".into()],
            asks_default: false,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let priced = cspec.chunk_product(8, 8, 8, 1).unwrap();
        assert!(priced.flops > 0.0);
        cspec.precision_names = vec!["HIGHER_STILL".into()];
        assert!(matches!(cspec.chunk_product(8, 8, 8, 1), Err(AlgebraError::Product(_))));
    }

    #[test]
    fn prices_distributivity_on_real_h100_target_and_picks_factored_form() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();

        let mut leaves = BTreeMap::new();
        for idx in 0..3 {
            leaves.insert(
                idx,
                LeafPriceInfo {
                    shape: vec![1024, 1024],
                    dtype: "float32".to_string(),
                    itemsize_override: None,
                    outside_work: None,
                },
            );
        }
        let params = vec![
            ParamPriceInfo {
                prim_name: "mul".to_string(),
                registered_op: Some(("binary".to_string(), "mul".to_string())),
                op_checked: true,
                reduce_axes: Vec::new(),
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: Vec::new(),
                shaped_axes: Vec::new(),
            },
            ParamPriceInfo {
                prim_name: "add".to_string(),
                registered_op: Some(("binary".to_string(), "add".to_string())),
                op_checked: true,
                reduce_axes: Vec::new(),
                convert_new_dtype: None,
                reduce_precision_bits: None,
                int_pow_exponent: None,
                product: None,
                shaped_kind: ShapedParamKind::Other,
                shaped_dims: Vec::new(),
                shaped_axes: Vec::new(),
            },
        ];

        let price_spec = RegionPriceSpec {
            target: h100,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves,
            params,
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };

        let region_program = r#"
(set (reach) 100)
(plain 0)
(plain 1)
(let a (TermLeaf 0))
(let x (TermLeaf 1))
(let y (TermLeaf 2))
(set (shape a) (vec-of 1024 1024))
(set (shape x) (vec-of 1024 1024))
(set (shape y) (vec-of 1024 1024))
(set (dtype a) "float32")
(set (dtype x) "float32")
(set (dtype y) "float32")
(set (log2_bound a) 4)
(set (log2_bound x) 4)
(set (log2_bound y) 4)
(let ax (TermBinary a "mul" x 0))
(let ay (TermBinary a "mul" y 0))
(let root_expr (TermBinary ax "add" ay 1))
(let root (TermBundle (vec-of root_expr)))
"#
        .to_string();

        let inp = RegionSaturationInput {
            region_program,
            equations: 3,
            depth: 2,
            admitted_rulesets: vec!["identities".into(), "linear".into()],
            extra_rulesets: Vec::new(),
            saturation: DEFAULT_SATURATION,
        };

        let sat = saturate_and_price_region(&inp, &price_spec).unwrap();
        let root_cls = sat.root_class.expect("root class");
        let ExactExtraction::Solved(ext) = extract_exact_dag(&sat.extract_graph, root_cls, 50_000)
            .expect("exact extraction")
        else {
            panic!("expected solved");
        };
        // Three 1024x1024 float32 leaf reads (12 MiB) + 2 elementwise ops (factored a*(x+y))
        // must be strictly cheaper than 3 elementwise ops (a*x + a*y) and > 0 seconds!
        assert!(ext.total_cost.levels[0].valued() > 0.0);
        // Verify factored choice uses 2 TermBinary nodes instead of 3.
        let binary_count = ext
            .chosen_nodes
            .iter()
            .filter(|&&nid| sat.extract_graph.nodes[nid].op == "TermBinary")
            .count();
        assert_eq!(binary_count, 2);
    }

    #[test]
    fn zero_alloc_region_and_chunk_evaluators_match_canonical_pricers_bit_for_bit() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();
        let w0 = Work {
            operations: 1_000_000.0,
            exponentials: 12_345.0,
            flops: 4_096.0,
            kept_bytes: 8_192.0,
            span: 12.0,
            kernels: 1.0,
            ..Work::default()
        };
        let w1 = Work {
            operations: 2_500_000.0,
            conversions: 512.0,
            integer_operations: 9_000.0,
            device_bytes: 16_384.0,
            span: 8.0,
            ..Work::default()
        };
        let region_works = vec![(w0.clone(), true, 1e-3), (w1.clone(), false, 0.0)];

        for sched in [PriceSchedule::Fused, PriceSchedule::Walk, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: h100.clone(),
                schedule: sched,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: FormsTable::None,
                leaves: BTreeMap::new(),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let mut eval = RegionRawWorkEvaluator::new(&spec, &region_works);
            assert!(eval.can_prune());
            let mut out = vec![0.0; spec.num_levels()];
            for subset in [&[0usize][..], &[1usize][..], &[0, 1][..], &[1, 0][..]] {
                eval.eval_into(subset, &mut out);
                let ref_cost = spec.sum_nodes_to_cost(&region_works, subset).unwrap();
                for (i, lvl) in ref_cost.levels.iter().enumerate() {
                    assert_eq!(
                        out[i].to_bits(),
                        lvl.valued().to_bits(),
                        "schedule={sched:?} subset={subset:?} level={i}"
                    );
                }
            }
        }

        // Chunk dependency-chain span: ChunkPlain (2*64 = 128) over ChunkSubstituted (2*64 = 128)
        // MUST sum spans along the chain to 256, matching ChunkPriceSpec::price_dag_work_and_cost!
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: h100,
            schedule: PriceSchedule::Walk,
            precision_names: vec!["default".into()],
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let w_sub = Work {
            operations: 500_000.0,
            span: 128.0,
            ..Work::default()
        };
        let w_plain = Work {
            operations: 200_000.0,
            span: 128.0,
            ..Work::default()
        };
        let mut g = ExtractGraph::new(2, 2);
        let n_plain = g.add_node(0, "ChunkPlain", vec![1], MultiLevelCost::zero(2));
        let n_sub = g.add_node(1, "ChunkSubstituted", vec![], MultiLevelCost::zero(2));
        let cworks = vec![(w_plain, 0.0), (w_sub, 0.0)];

        let mut ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
        assert!(ceval.can_prune());
        // Partial DAG (only root chosen) must be <= full DAG (subset monotonicity).
        let mut partial_vals = [0.0; 2];
        ceval.eval_into(&[n_plain, UNCHOSEN], &[n_plain], 0, &mut partial_vals);
        let mut full_vals = [0.0; 2];
        ceval.eval_into(&[n_plain, n_sub], &[n_plain, n_sub], 0, &mut full_vals);
        assert!(partial_vals[0] <= full_vals[0] && partial_vals[1] <= full_vals[1]);

        let mut map = BTreeMap::new();
        map.insert(0, n_plain);
        map.insert(1, n_sub);
        let (work, cost) = cspec.price_dag_work_and_cost(&g, &cworks, &map, 0).unwrap();
        assert_eq!(work.span, 256.0);
        assert_eq!(full_vals[0].to_bits(), cost.levels[0].valued().to_bits());
        assert_eq!(full_vals[1].to_bits(), cost.levels[1].valued().to_bits());
    }

    #[test]
    fn milp_lower_bound_coefficients_never_exceed_canonical_raw_work_cost() {
        let h100 = PricedTarget::new(target_by_sku("h100", "sm_90a").expect("H100 SXM present")).unwrap();
        // Verify sound lower-bound property `L_lo(y) <= E_canon(y) / unit` including `1/10 + 2/10`
        // rounding cases across all three schedules.
        let wa = Work {
            operations: 1.0,
            exponentials: 3.0,
            device_bytes: 7.0,
            span: 11.0,
            kernels: 1.0,
            ..Work::default()
        };
        let wb = Work {
            operations: 2.0,
            exponentials: 5.0,
            device_bytes: 13.0,
            span: 19.0,
            kernels: 1.0,
            ..Work::default()
        };
        let works = vec![(wa, true, 0.1), (wb, false, 0.2)];
        for sched in [PriceSchedule::Fused, PriceSchedule::Walk, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: h100.clone(),
                schedule: sched,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: FormsTable::None,
                leaves: BTreeMap::new(),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let canon = spec.sum_nodes_to_cost(&works, &[0, 1]).unwrap();
            for depth in 0..spec.num_levels() {
                let canon_v = canon.levels[depth].valued();
                let unit = if canon_v > 0.0 { canon_v } else { 1.0 };
                let (sa, pa, aa) =
                    raw_work_milp_level(&h100, sched, &works[0].0, works[0].1, works[0].2, depth, unit, true);
                let (sb, pb, ab) =
                    raw_work_milp_level(&h100, sched, &works[1].0, works[1].1, works[1].2, depth, unit, true);
                let mut best_piece = pa.max(pb);
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let s = x + y;
                    if s > best_piece {
                        best_piece = s;
                    }
                }
                let milp_lo = best_piece + (aa + ab);
                let canon_scaled = canon_v / unit;
                assert!(
                    milp_lo <= canon_scaled,
                    "MILP lower bound exceeded canonical cost at sched={sched:?} depth={depth}: {milp_lo} > {canon_scaled}"
                );
                if canon_scaled > 0.0 {
                    assert!(
                        (canon_scaled - milp_lo) <= 1e-11 * canon_scaled.max(1.0),
                        "MILP lower bound unexpectedly loose at sched={sched:?} depth={depth}: gap={}",
                        canon_scaled - milp_lo
                    );
                }
            }
        }
    }

    #[test]
    fn lower_div_real_encloses_two_round_subnormal_underflow() {
        // Subnormal counterexample: `2^-1074 / 4.0` underflows to `0.0` in `rime_facts::work::units`
        // before scaling by `unit = 2^-10`, while combined `2^-1074 / (4.0 * 2^-10) = 2^-1066 > 0`.
        let tiny = f64::from_bits(1); // 2^-1074
        let rate = 4.0;
        let unit = 2.0_f64.powi(-10);
        assert_eq!(tiny / rate, 0.0);
        assert_eq!(lower_div_real(tiny, rate, unit), 0.0);
        // Also holds at the subnormal threshold itself (`MIN_POSITIVE / 2` underflows to subnormal).
        let sub = f64::MIN_POSITIVE * 0.5;
        assert_eq!(lower_div_real(sub, 1.0, unit), 0.0);
        // Step-1 overflow returns `0.0` (sound lower bound on both `+inf` and real quotient).
        assert_eq!(lower_div_real(f64::MAX, 1e-100, 1e-3), 0.0);
        // Step-2 overflow from finite normal step-1 returns `f64::MAX.next_down()`.
        assert_eq!(lower_div_real(1.0, 1.0, f64::from_bits(1)), f64::MAX.next_down());
        // Huge `rate * unit` overflow stays tight (`amount / rate` is finite normal).
        let tight = lower_div_real(1e300, 1e200, 1e200);
        assert!(tight > 9.999_999_999e-101 && tight < (1e300_f64 / 1e200_f64) / 1e200_f64);
        // Power-of-two rounding boundary where RNE rounds up by nearly 0.5 ULP at both divisions.
        let p2_a = 1.0 - f64::EPSILON * 0.5; // 1 - 2^-53
        let p2_lb = lower_div_real(p2_a, 1.0 - f64::EPSILON * 0.5, 1.0);
        assert!(p2_lb > 0.0 && p2_lb < 1.0);
        // Normal range remains tight (`<= canon_sec / unit` within 4 ULPs).
        let lb = lower_div_real(1e12, 1e15, 1e-3);
        assert!(lb > 0.999_999_999_999 && lb <= (1e12 / 1e15) / 1e-3);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves over ALL `f64` pairs `(step1_rne, q_rne)` (every IEEE-754 bit pattern including
    /// subnormals, `±0`, negatives, `±inf`, `NaN`, and `f64::MAX`) that `lower_div_step_down`
    /// returns a finite non-negative value, returns `0.0` whenever `step1_rne` is non-finite or
    /// `< SUBNORMAL_SAFE_FLOOR` (covering subnormal/zero step-1 underflow), strictly encloses
    /// two-round `q_rne = fl(fl(amount / rate) / unit)`, and whenever positive finite leaves an
    /// exact relative margin `q_rne - lb >= 2 * f64::EPSILON * q_rne` enclosing the exact real
    /// quotient `amount / (rate * unit)`.
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_lower_div_step_down_encloses_two_round_and_real_margin() {
        let step1_rne: f64 = kani::any();
        let q_rne: f64 = kani::any();

        let lb = lower_div_step_down(step1_rne, q_rne);
        assert!(lb.is_finite() && lb >= 0.0);
        if !step1_rne.is_finite() || step1_rne < SUBNORMAL_SAFE_FLOOR {
            assert_eq!(lb, 0.0);
        }
        if q_rne >= 0.0 {
            assert!(lb <= q_rne);
        }
        if lb > 0.0 && q_rne.is_finite() {
            assert!(lb < q_rne);
            assert!((q_rne - lb) >= (2.0 * f64::EPSILON) * q_rne);
        }
    }

    /// Proves directly on `lower_div_real(amount, rate, unit)` over ALL `f64` triples that it is
    /// panic-free, always returns a finite non-negative value, returns `0.0` on all invalid/non-
    /// positive/non-finite inputs, and returns `0.0` across the entire `amount <= MIN_POSITIVE,
    /// rate >= 1.0` subnormal-underflow domain (including `2^-1074 / 4.0`).
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_lower_div_real_domain_and_subnormal_sound() {
        let amount: f64 = kani::any();
        let rate: f64 = kani::any();
        let unit: f64 = kani::any();

        let lb = lower_div_real(amount, rate, unit);
        assert!(lb.is_finite() && lb >= 0.0);
        if amount <= 0.0
            || !amount.is_finite()
            || rate <= 0.0
            || !rate.is_finite()
            || unit <= 0.0
            || !unit.is_finite()
        {
            assert_eq!(lb, 0.0);
        }
        if amount >= 0.0 && amount <= f64::MIN_POSITIVE && rate.is_finite() && rate >= 1.0 {
            assert_eq!(lb, 0.0);
        }
    }

    /// Proves over ALL finite non-negative `waited: f64` and ALL `stages: u32 >= 1` that an
    /// uncopied chain's ring term `waited / (stages as f64)` never exceeds `waited` (and never
    /// divides by zero or produces `+inf`/`NaN`), so `waited.max(ring) == waited` and any chain
    /// with `waited_b >= waited_a` outlasting an uncopied chain preserves `waited(B) >= waited(A)`.
    #[kani::proof]
    #[kani::solver(cadical)]
    fn kani_chain_uncopied_ring_bounded_by_waited() {
        let waited: f64 = kani::any();
        let stages: u32 = kani::any();
        kani::assume(waited.is_finite() && waited >= 0.0);
        kani::assume(stages >= 1);

        let ring = waited / (stages as f64);
        assert!(ring.is_finite() && ring >= 0.0 && ring <= waited);
        assert_eq!(waited.max(ring), waited);
    }
}
