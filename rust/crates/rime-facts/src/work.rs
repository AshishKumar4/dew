//! Unified `Work`, `Chain`, `Rates`, `UnitSeconds`, `Serial`, schedule pricing (`FusedSchedule`,
//! `WalkSchedule`, `cheaper`), `launch_seconds`, `product_mode`, and `operation_work` rules.
//!
//! Single Rust source of truth shared directly by `rime-algebra`, `rime-schedule`, and Python
//! consumers via `dew._rime.facts` (retiring `templates/cost.py`, `operation_work.py`,
//! `product_modes.py`, and `algebra/cost.py` pricing duplication).

use std::num::{NonZeroU32, NonZeroU64};

use crate::FactsError;
use crate::catalog::TargetSpec;

pub const SUMMED_UNITS: &[&str] = &[
    "flops",
    "operations",
    "exponentials",
    "conversions",
    "device_bytes",
    "l2_bytes",
    "shared_bytes",
    "tf32_flops",
    "fp8_flops",
    "nvfp4_flops",
    "nvfp4_k96_flops",
    "kernels",
    "kept_bytes",
    "integer_operations",
    "integer_multiply_adds",
    "unpriced_operations",
    "fused_multiply_adds",
    "issue_excess",
    "shuffles",
    "global_reductions",
    "partial_reductions",
    "whole_reductions",
    "pair_reductions",
    "quad_reductions",
    "bulk_reductions",
    "control",
];

pub const ISSUED_UNITS: &[&str] = &[
    "flops",
    "operations",
    "exponentials",
    "conversions",
    "shared_bytes",
    "tf32_flops",
    "fp8_flops",
    "nvfp4_flops",
    "nvfp4_k96_flops",
    "integer_operations",
    "integer_multiply_adds",
    "unpriced_operations",
    "fused_multiply_adds",
    "issue_excess",
    "shuffles",
    "global_reductions",
    "partial_reductions",
    "whole_reductions",
    "pair_reductions",
    "quad_reductions",
    "bulk_reductions",
    "control",
];

/// One dependent path through a tile walk, counted for latency pricing (`chained`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chain {
    pub span: f64,
    pub products: f64,
    pub columns: f64,
    pub mma_products: f64,
    pub mma_columns: f64,
    pub fences: f64,
    pub fence_bytes: f64,
    pub barriers: f64,
    pub copies: f64,
    pub copy_bytes: f64,
    pub whole_copies: f64,
    pub whole_copy_bytes: f64,
    pub stores: f64,
    pub store_bytes: f64,
    pub reduced_stores: f64,
    pub reduced_store_bytes: f64,
    pub exposed: f64,
    pub seconds: f64,
    pub stages: i64,
}

impl Default for Chain {
    fn default() -> Self {
        Self {
            span: 0.0,
            products: 0.0,
            columns: 0.0,
            mma_products: 0.0,
            mma_columns: 0.0,
            fences: 0.0,
            fence_bytes: 0.0,
            barriers: 0.0,
            copies: 0.0,
            copy_bytes: 0.0,
            whole_copies: 0.0,
            whole_copy_bytes: 0.0,
            stores: 0.0,
            store_bytes: 0.0,
            reduced_stores: 0.0,
            reduced_store_bytes: 0.0,
            exposed: 0.0,
            seconds: 0.0,
            stages: 1,
        }
    }
}

impl Chain {
    pub fn validate(&self) -> Result<(), FactsError> {
        if self.copied() && self.stages < 2 {
            return Err(FactsError::InvalidRingStages {
                stages: self.stages,
            });
        }
        Ok(())
    }

    pub fn copied(&self) -> bool {
        self.copies != 0.0 || self.copy_bytes != 0.0
    }

    pub fn then(&self, other: &Self) -> Self {
        let stages = if self.copied() && other.copied() {
            self.stages.min(other.stages)
        } else if self.copied() {
            self.stages
        } else {
            other.stages
        };
        Self {
            span: self.span + other.span,
            products: self.products + other.products,
            columns: self.columns + other.columns,
            mma_products: self.mma_products + other.mma_products,
            mma_columns: self.mma_columns + other.mma_columns,
            fences: self.fences + other.fences,
            fence_bytes: self.fence_bytes + other.fence_bytes,
            barriers: self.barriers + other.barriers,
            copies: self.copies + other.copies,
            copy_bytes: self.copy_bytes + other.copy_bytes,
            whole_copies: self.whole_copies + other.whole_copies,
            whole_copy_bytes: self.whole_copy_bytes + other.whole_copy_bytes,
            stores: self.stores + other.stores,
            store_bytes: self.store_bytes + other.store_bytes,
            reduced_stores: self.reduced_stores + other.reduced_stores,
            reduced_store_bytes: self.reduced_store_bytes + other.reduced_store_bytes,
            exposed: self.exposed + other.exposed,
            seconds: self.seconds + other.seconds,
            stages,
        }
    }

    pub fn whole(&self) -> Self {
        Self {
            copies: 0.0,
            copy_bytes: 0.0,
            stages: 1,
            whole_copies: self.whole_copies + self.copies,
            whole_copy_bytes: self.whole_copy_bytes + self.copy_bytes,
            ..*self
        }
    }

    pub fn times(&self, count: f64) -> Self {
        Self {
            span: self.span * count,
            products: self.products * count,
            columns: self.columns * count,
            mma_products: self.mma_products * count,
            mma_columns: self.mma_columns * count,
            fences: self.fences * count,
            fence_bytes: self.fence_bytes * count,
            barriers: self.barriers * count,
            copies: self.copies * count,
            copy_bytes: self.copy_bytes * count,
            whole_copies: self.whole_copies * count,
            whole_copy_bytes: self.whole_copy_bytes * count,
            stores: self.stores * count,
            store_bytes: self.store_bytes * count,
            reduced_stores: self.reduced_stores * count,
            reduced_store_bytes: self.reduced_store_bytes * count,
            exposed: self.exposed * count,
            seconds: self.seconds * count,
            stages: self.stages,
        }
    }

    pub fn outlasts(&self, other: &Self) -> bool {
        self.span >= other.span
            && self.products >= other.products
            && self.columns >= other.columns
            && self.mma_products >= other.mma_products
            && self.mma_columns >= other.mma_columns
            && self.fences >= other.fences
            && self.fence_bytes >= other.fence_bytes
            && self.barriers >= other.barriers
            && self.copies >= other.copies
            && self.copy_bytes >= other.copy_bytes
            && self.whole_copies >= other.whole_copies
            && self.whole_copy_bytes >= other.whole_copy_bytes
            && self.stores >= other.stores
            && self.store_bytes >= other.store_bytes
            && self.reduced_stores >= other.reduced_stores
            && self.reduced_store_bytes >= other.reduced_store_bytes
            && self.exposed >= other.exposed
            && self.seconds >= other.seconds
            && (self.stages <= other.stages || !other.copied())
    }
}

/// Whether a chain of `kept` outlasts `chain`.
fn outlasted(kept: &[Chain], chain: &Chain) -> bool {
    let mut found = false;
    let mut i = 0;
    while !found && i < kept.len() {
        found = kept[i].outlasts(chain);
        i += 1;
    }
    found
}

/// The chains no other outlasts, in order: each chain is kept unless one already kept outlasts it,
/// and keeping it drops those it outlasts.
pub fn kept_chains(chains: &[Chain]) -> Vec<Chain> {
    let mut kept: Vec<Chain> = Vec::with_capacity(chains.len());
    let mut c = 0;
    while c < chains.len() {
        let chain = chains[c];
        if !outlasted(&kept, &chain) {
            kept = without_outlasted(kept, &chain);
            kept.push(chain);
        }
        c += 1;
    }
    kept
}

/// `kept` without the chains `chain` outlasts, its survivors moved down in place (`Vec::retain`'s
/// compaction, as a loop).
fn without_outlasted(mut kept: Vec<Chain>, chain: &Chain) -> Vec<Chain> {
    let mut held = 0;
    let mut i = 0;
    while i < kept.len() {
        let survivor = kept[i];
        if !chain.outlasts(&survivor) {
            kept[held] = survivor;
            held += 1;
        }
        i += 1;
    }
    kept.truncate(held);
    kept
}

pub fn parallel_chains(left: &[Chain], right: &[Chain]) -> Vec<Chain> {
    if left.is_empty() {
        return right.to_vec();
    }
    if right.is_empty() {
        return left.to_vec();
    }
    let mut combined = Vec::with_capacity(left.len() + right.len());
    combined.extend_from_slice(left);
    combined.extend_from_slice(right);
    kept_chains(&combined)
}

pub fn followed_chains(first: &[Chain], then: &[Chain]) -> Vec<Chain> {
    if first.is_empty() {
        return then.to_vec();
    }
    if then.is_empty() {
        return first.to_vec();
    }
    let mut product = Vec::with_capacity(first.len() * then.len());
    let mut i = 0;
    while i < first.len() {
        let mut j = 0;
        while j < then.len() {
            product.push(first[i].then(&then[j]));
            j += 1;
        }
        i += 1;
    }
    kept_chains(&product)
}

/// Buffer `i`'s read in `reads`, 0 past its end.
fn read_at(reads: &[f64], i: usize) -> f64 {
    if i < reads.len() { reads[i] } else { 0.0 }
}

pub fn by_buffer_add(left: &[f64], right: &[f64]) -> Vec<f64> {
    if left.is_empty() {
        return right.to_vec();
    }
    if right.is_empty() {
        return left.to_vec();
    }
    let len = left.len().max(right.len());
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        out.push(read_at(left, i) + read_at(right, i));
        i += 1;
    }
    out
}

/// Each buffer's largest device read across `works`, 0 where a work reads fewer buffers.
fn read_maxima(works: &[Work]) -> Vec<f64> {
    let mut len = 0;
    let mut w = 0;
    while w < works.len() {
        len = len.max(works[w].device_reads.len());
        w += 1;
    }
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let mut best = read_at(&works[0].device_reads, i);
        let mut w = 1;
        while w < works.len() {
            let v = read_at(&works[w].device_reads, i);
            if v > best {
                best = v;
            }
            w += 1;
        }
        out.push(best);
        i += 1;
    }
    out
}

fn repeated_reads(reads: &[f64], count: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(reads.len());
    let mut i = 0;
    while i < reads.len() {
        out.push(reads[i] * count);
        i += 1;
    }
    out
}

fn repeated_chains(chains: &[Chain], count: f64) -> Vec<Chain> {
    let mut out = Vec::with_capacity(chains.len());
    let mut i = 0;
    while i < chains.len() {
        out.push(chains[i].times(count));
        i += 1;
    }
    out
}

/// Allocation-free copyable scalar subset of `Work` used by `units_seconds_scalars` and
/// `rime-algebra`'s zero-allocation branch-and-bound evaluators.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScalarWork {
    pub flops: f64,
    pub operations: f64,
    pub exponentials: f64,
    pub conversions: f64,
    pub device_bytes: f64,
    pub l2_bytes: f64,
    pub shared_bytes: f64,
    pub tf32_flops: f64,
    pub fp8_flops: f64,
    pub nvfp4_flops: f64,
    pub nvfp4_k96_flops: f64,
    pub kernels: f64,
    pub kept_bytes: f64,
    pub integer_operations: f64,
    pub integer_multiply_adds: f64,
    pub fused_multiply_adds: f64,
    pub issue_excess: f64,
    pub shuffles: f64,
    pub global_reductions: f64,
    pub partial_reductions: f64,
    pub whole_reductions: f64,
    pub pair_reductions: f64,
    pub bulk_reductions: f64,
    pub control: f64,
}

impl ScalarWork {
    #[inline]
    pub fn issued(&self) -> f64 {
        self.operations
            + self.conversions
            + self.integer_operations
            + self.integer_multiply_adds
            + self.exponentials
            + self.shuffles
            + self.control
            - self.issue_excess
    }
}

/// Unified work vocabulary shared by algebra terms and kernel schedule/emission pricing.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Work {
    pub flops: f64,
    pub operations: f64,
    pub exponentials: f64,
    pub conversions: f64,
    pub device_bytes: f64,
    pub l2_bytes: f64,
    pub device_reads: Vec<f64>,
    pub shared_bytes: f64,
    pub tf32_flops: f64,
    pub span: f64,
    pub fp8_flops: f64,
    pub nvfp4_flops: f64,
    pub nvfp4_k96_flops: f64,
    pub kernels: f64,
    pub kept_bytes: f64,
    pub integer_operations: f64,
    pub integer_multiply_adds: f64,
    pub unpriced_operations: f64,
    pub fused_multiply_adds: f64,
    pub issue_excess: f64,
    pub shuffles: f64,
    pub global_reductions: f64,
    pub partial_reductions: f64,
    pub whole_reductions: f64,
    pub pair_reductions: f64,
    pub quad_reductions: f64,
    pub bulk_reductions: f64,
    pub control: f64,
    pub chains: Vec<Chain>,
}

impl Work {
    fn joined(&self, other: &Self, chains: Vec<Chain>) -> Self {
        Self {
            flops: self.flops + other.flops,
            operations: self.operations + other.operations,
            exponentials: self.exponentials + other.exponentials,
            conversions: self.conversions + other.conversions,
            device_bytes: self.device_bytes + other.device_bytes,
            l2_bytes: self.l2_bytes + other.l2_bytes,
            device_reads: by_buffer_add(&self.device_reads, &other.device_reads),
            shared_bytes: self.shared_bytes + other.shared_bytes,
            tf32_flops: self.tf32_flops + other.tf32_flops,
            span: self.span.max(other.span),
            fp8_flops: self.fp8_flops + other.fp8_flops,
            nvfp4_flops: self.nvfp4_flops + other.nvfp4_flops,
            nvfp4_k96_flops: self.nvfp4_k96_flops + other.nvfp4_k96_flops,
            kernels: self.kernels + other.kernels,
            kept_bytes: self.kept_bytes + other.kept_bytes,
            integer_operations: self.integer_operations + other.integer_operations,
            integer_multiply_adds: self.integer_multiply_adds + other.integer_multiply_adds,
            unpriced_operations: self.unpriced_operations + other.unpriced_operations,
            fused_multiply_adds: self.fused_multiply_adds + other.fused_multiply_adds,
            issue_excess: self.issue_excess + other.issue_excess,
            shuffles: self.shuffles + other.shuffles,
            global_reductions: self.global_reductions + other.global_reductions,
            partial_reductions: self.partial_reductions + other.partial_reductions,
            whole_reductions: self.whole_reductions + other.whole_reductions,
            pair_reductions: self.pair_reductions + other.pair_reductions,
            quad_reductions: self.quad_reductions + other.quad_reductions,
            bulk_reductions: self.bulk_reductions + other.bulk_reductions,
            control: self.control + other.control,
            chains,
        }
    }

    pub fn add_parallel(&self, other: &Self) -> Self {
        self.joined(other, parallel_chains(&self.chains, &other.chains))
    }

    pub fn then(&self, other: &Self) -> Self {
        self.joined(other, followed_chains(&self.chains, &other.chains))
    }

    pub fn repeated(&self, count: f64) -> Self {
        Self {
            flops: self.flops * count,
            operations: self.operations * count,
            exponentials: self.exponentials * count,
            conversions: self.conversions * count,
            device_bytes: self.device_bytes * count,
            l2_bytes: self.l2_bytes * count,
            device_reads: repeated_reads(&self.device_reads, count),
            shared_bytes: self.shared_bytes * count,
            tf32_flops: self.tf32_flops * count,
            span: self.span * count,
            fp8_flops: self.fp8_flops * count,
            nvfp4_flops: self.nvfp4_flops * count,
            nvfp4_k96_flops: self.nvfp4_k96_flops * count,
            kernels: self.kernels,
            kept_bytes: self.kept_bytes * count,
            integer_operations: self.integer_operations * count,
            integer_multiply_adds: self.integer_multiply_adds * count,
            unpriced_operations: self.unpriced_operations * count,
            fused_multiply_adds: self.fused_multiply_adds * count,
            issue_excess: self.issue_excess * count,
            shuffles: self.shuffles * count,
            global_reductions: self.global_reductions * count,
            partial_reductions: self.partial_reductions * count,
            whole_reductions: self.whole_reductions * count,
            pair_reductions: self.pair_reductions * count,
            quad_reductions: self.quad_reductions * count,
            bulk_reductions: self.bulk_reductions * count,
            control: self.control * count,
            chains: repeated_chains(&self.chains, count),
        }
    }

    pub fn issued(&self) -> f64 {
        self.operations
            + self.conversions
            + self.integer_operations
            + self.integer_multiply_adds
            + self.exponentials
            + self.shuffles
            + self.control
            - self.issue_excess
    }

    pub fn with_scalar_field(&self, field: &str, value: f64) -> Result<Self, FactsError> {
        let mut out = self.clone();
        match field {
            "flops" => out.flops = value,
            "operations" => out.operations = value,
            "exponentials" => out.exponentials = value,
            "conversions" => out.conversions = value,
            "device_bytes" => out.device_bytes = value,
            "l2_bytes" => out.l2_bytes = value,
            "shared_bytes" => out.shared_bytes = value,
            "tf32_flops" => out.tf32_flops = value,
            "span" => out.span = value,
            "fp8_flops" => out.fp8_flops = value,
            "nvfp4_flops" => out.nvfp4_flops = value,
            "nvfp4_k96_flops" => out.nvfp4_k96_flops = value,
            "kernels" => out.kernels = value,
            "kept_bytes" => out.kept_bytes = value,
            "integer_operations" => out.integer_operations = value,
            "integer_multiply_adds" => out.integer_multiply_adds = value,
            "unpriced_operations" => out.unpriced_operations = value,
            "fused_multiply_adds" => out.fused_multiply_adds = value,
            "issue_excess" => out.issue_excess = value,
            "shuffles" => out.shuffles = value,
            "global_reductions" => out.global_reductions = value,
            "partial_reductions" => out.partial_reductions = value,
            "whole_reductions" => out.whole_reductions = value,
            "pair_reductions" => out.pair_reductions = value,
            "quad_reductions" => out.quad_reductions = value,
            "bulk_reductions" => out.bulk_reductions = value,
            "control" => out.control = value,
            other => return Err(FactsError::UnknownWorkField(other.to_string())),
        }
        Ok(out)
    }

    pub fn scaled_per_program(&self, count: f64) -> Self {
        Self {
            flops: self.flops / count,
            operations: self.operations / count,
            exponentials: self.exponentials / count,
            conversions: self.conversions / count,
            device_bytes: self.device_bytes / count,
            l2_bytes: self.l2_bytes,
            device_reads: self.device_reads.clone(),
            shared_bytes: self.shared_bytes / count,
            tf32_flops: self.tf32_flops / count,
            span: self.span,
            fp8_flops: self.fp8_flops / count,
            nvfp4_flops: self.nvfp4_flops / count,
            nvfp4_k96_flops: self.nvfp4_k96_flops / count,
            kernels: 0.0,
            kept_bytes: self.kept_bytes,
            integer_operations: self.integer_operations / count,
            integer_multiply_adds: self.integer_multiply_adds / count,
            unpriced_operations: self.unpriced_operations / count,
            fused_multiply_adds: self.fused_multiply_adds / count,
            issue_excess: self.issue_excess / count,
            shuffles: self.shuffles / count,
            global_reductions: self.global_reductions / count,
            partial_reductions: self.partial_reductions / count,
            whole_reductions: self.whole_reductions / count,
            pair_reductions: self.pair_reductions / count,
            quad_reductions: self.quad_reductions / count,
            bulk_reductions: self.bulk_reductions / count,
            control: self.control / count,
            chains: self.chains.clone(),
        }
    }
}

pub fn most_works(works: &[Work]) -> Work {
    if works.is_empty() {
        return Work::default();
    }
    let first = &works[0];
    let mut acc = Work {
        issue_excess: 0.0,
        device_reads: Vec::new(),
        chains: first.chains.clone(),
        ..first.clone()
    };
    let mut max_issued = first.issued();
    let mut next = 1;
    while next < works.len() {
        let w = &works[next];
        next += 1;
        acc.flops = acc.flops.max(w.flops);
        acc.operations = acc.operations.max(w.operations);
        acc.exponentials = acc.exponentials.max(w.exponentials);
        acc.conversions = acc.conversions.max(w.conversions);
        acc.device_bytes = acc.device_bytes.max(w.device_bytes);
        acc.l2_bytes = acc.l2_bytes.max(w.l2_bytes);
        acc.shared_bytes = acc.shared_bytes.max(w.shared_bytes);
        acc.tf32_flops = acc.tf32_flops.max(w.tf32_flops);
        acc.span = acc.span.max(w.span);
        acc.fp8_flops = acc.fp8_flops.max(w.fp8_flops);
        acc.nvfp4_flops = acc.nvfp4_flops.max(w.nvfp4_flops);
        acc.nvfp4_k96_flops = acc.nvfp4_k96_flops.max(w.nvfp4_k96_flops);
        acc.kernels = acc.kernels.max(w.kernels);
        acc.kept_bytes = acc.kept_bytes.max(w.kept_bytes);
        acc.integer_operations = acc.integer_operations.max(w.integer_operations);
        acc.integer_multiply_adds = acc.integer_multiply_adds.max(w.integer_multiply_adds);
        acc.unpriced_operations = acc.unpriced_operations.max(w.unpriced_operations);
        acc.fused_multiply_adds = acc.fused_multiply_adds.max(w.fused_multiply_adds);
        acc.shuffles = acc.shuffles.max(w.shuffles);
        acc.global_reductions = acc.global_reductions.max(w.global_reductions);
        acc.partial_reductions = acc.partial_reductions.max(w.partial_reductions);
        acc.whole_reductions = acc.whole_reductions.max(w.whole_reductions);
        acc.pair_reductions = acc.pair_reductions.max(w.pair_reductions);
        acc.quad_reductions = acc.quad_reductions.max(w.quad_reductions);
        acc.bulk_reductions = acc.bulk_reductions.max(w.bulk_reductions);
        acc.control = acc.control.max(w.control);
        acc.chains = parallel_chains(&acc.chains, &w.chains);
        max_issued = max_issued.max(w.issued());
    }
    acc.device_reads = read_maxima(works);
    let excess = acc.issued() - max_issued;
    acc.issue_excess = excess.max(0.0);
    acc
}

pub fn multiplied(field: &str, flops: f64) -> Result<Work, FactsError> {
    if field == "operations" {
        return Ok(Work {
            operations: flops / 2.0,
            fused_multiply_adds: flops / 2.0,
            ..Work::default()
        });
    }
    Work::default().with_scalar_field(field, flops)
}

pub fn nvfp4_product(rows_columns: i64, depth: i64, wide: bool) -> Work {
    let extended = if wide { (depth / 256) * 192 } else { 0 };
    Work {
        nvfp4_flops: (2 * rows_columns * (depth - extended)) as f64,
        nvfp4_k96_flops: (2 * rows_columns * extended) as f64,
        ..Work::default()
    }
}

/// Per-second unit throughput rates for a target (either per-SM or whole-device).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    pub tensor: Option<f64>,
    pub tf32: Option<f64>,
    pub eight: Option<f64>,
    pub nvfp4: Option<f64>,
    pub nvfp4_k96: Option<f64>,
    pub cuda: Option<f64>,
    pub special: Option<f64>,
    pub shared: Option<f64>,
    pub kept: Option<f64>,
    pub integer: Option<f64>,
    pub multiply_adds: Option<f64>,
    pub device: Option<f64>,
    pub l2: Option<f64>,
    pub reductions: Option<f64>,
    pub partial_reductions: f64,
    pub whole_reductions: f64,
    pub pair_reductions: Option<f64>,
    pub bulk_reductions: Option<f64>,
    pub issue: Option<f64>,
    pub fused: Option<f64>,
}

fn nonzero_or(opt: Option<f64>, fallback: Option<f64>) -> Option<f64> {
    match opt {
        Some(v) if v != 0.0 => Some(v),
        _ => fallback,
    }
}

/// A per-clock rate at `each` clocks a second, where both are stated.
fn per_second(per_clock: Option<f64>, each: Option<f64>) -> Option<f64> {
    match (per_clock, each) {
        (Some(p), Some(e)) => Some(p * e),
        _ => None,
    }
}

/// The rate of the reductions a slower request path takes beside the `fast` one, where it is slower.
fn residual(slower: Option<f64>, fast: f64, each: Option<f64>) -> Option<f64> {
    match slower {
        Some(s) if s != 0.0 && s < fast => per_second(Some(1.0 / (1.0 / s - 1.0 / fast)), each),
        _ => None,
    }
}

pub fn rates(target: &TargetSpec, device: bool) -> Rates {
    let clock = target.loaded_clock_hz();
    let each = if !device {
        clock
    } else {
        match (clock, target.multiprocessors) {
            (Some(c), Some(m)) if c != 0.0 => Some(c * f64::from(m.get())),
            _ => None,
        }
    };

    let arch = target.architecture();
    let held = arch.multiprocessor;
    let is_tpu = target.is_tpu();

    let mut tensor = per_second(target.tensor_rate("16bit"), each);
    let mut eight = per_second(target.tensor_rate("8bit"), each);
    if device {
        tensor = tensor.or(target.bf16_peak());
        eight = eight.or(target.fp8_peak());
    }
    eight = nonzero_or(eight, tensor);

    let kept = if device && is_tpu {
        target.vmem_rate
    } else {
        Some(f64::INFINITY)
    };
    let staged = if is_tpu {
        target.vmem_rate
    } else {
        match held {
            Some(h) => per_second(Some(h.shared_bytes_per_clock as f64), each),
            None => None,
        }
    };

    let vector = arch.rates.vector_per_clock;
    let lanes = match (vector, held) {
        (Some(v), Some(_)) => Some(v / 2.0),
        (v, None) => v,
        (None, Some(_)) => None,
    };

    let half = arch.rates.global_reduction_requests_per_clock;
    let whole = arch.rates.whole_reduction_requests_per_clock;
    let fast = half.unwrap_or(0.0).max(whole.unwrap_or(0.0));
    let partial = residual(half, fast, each);
    let filled = residual(whole, fast, each);

    let issue = match held {
        Some(h) if !device => per_second(Some(h.issue_per_clock as f64), each),
        _ => Some(f64::INFINITY),
    };
    let l2 = if device {
        if is_tpu {
            target.memory_rate()
        } else {
            Some(match target.l2_rate() {
                Some(v) if v != 0.0 => v,
                _ => f64::INFINITY,
            })
        }
    } else {
        Some(f64::INFINITY)
    };

    Rates {
        tensor,
        tf32: per_second(target.tensor_rate("tf32"), each),
        eight,
        nvfp4: per_second(target.tensor_rate("nvfp4"), each),
        nvfp4_k96: per_second(target.tensor_rate("nvfp4_k96"), each),
        cuda: per_second(lanes, each),
        special: per_second(arch.rates.exponentials_per_clock, each),
        shared: if device { Some(f64::INFINITY) } else { staged },
        kept,
        integer: per_second(arch.rates.integer_per_clock, each),
        multiply_adds: per_second(arch.rates.integer_multiply_adds_per_clock, each),
        device: if device {
            target.memory_rate()
        } else {
            Some(f64::INFINITY)
        },
        l2,
        reductions: per_second(if fast != 0.0 { Some(fast) } else { None }, each),
        partial_reductions: match partial {
            Some(v) if v != 0.0 => v,
            _ => f64::INFINITY,
        },
        whole_reductions: match filled {
            Some(v) if v != 0.0 => v,
            _ => f64::INFINITY,
        },
        pair_reductions: per_second(arch.rates.pair_reduction_requests_per_clock, each),
        bulk_reductions: per_second(arch.rates.l2_reduction_bytes_per_clock, each),
        issue,
        fused: if held.is_none() {
            per_second(vector, each)
        } else {
            Some(f64::INFINITY)
        },
    }
}

pub fn core_rates(target: &TargetSpec) -> Rates {
    let mut at = rates(target, false);
    if !target.is_tpu() {
        return at;
    }
    if let Some(whole) = rates(target, true).device {
        let sms = match target.multiprocessors {
            Some(m) => f64::from(m.get()),
            None => 1.0,
        };
        at.device = Some(whole / sms);
    }
    at
}

/// Seconds priced on each unit (`units`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UnitSeconds {
    pub tensor: f64,
    pub cuda: f64,
    pub special: f64,
    pub on_chip: f64,
    pub device: f64,
    pub integer: f64,
    pub reductions: f64,
    pub issue: f64,
    pub unpriced: f64,
}

impl UnitSeconds {
    pub fn as_array(self) -> [f64; 9] {
        [
            self.tensor,
            self.cuda,
            self.special,
            self.on_chip,
            self.device,
            self.integer,
            self.reductions,
            self.issue,
            self.unpriced,
        ]
    }

    /// The units' seconds summed in order, as `Iterator::sum` sums them.
    pub fn sum(self) -> f64 {
        self.tensor
            + self.cuda
            + self.special
            + self.on_chip
            + self.device
            + self.integer
            + self.reductions
            + self.issue
            + self.unpriced
    }

    /// The busiest unit's seconds.
    pub fn max_unit(self) -> f64 {
        f64::NEG_INFINITY
            .max(self.tensor)
            .max(self.cuda)
            .max(self.special)
            .max(self.on_chip)
            .max(self.device)
            .max(self.integer)
            .max(self.reductions)
            .max(self.issue)
            .max(self.unpriced)
    }
}

/// Single-source-of-truth allocation-free `UnitSeconds` calculation over `ScalarWork` and `Rates`.
#[inline]
pub fn units_seconds_scalars(work: &ScalarWork, at: &Rates) -> UnitSeconds {
    #[inline]
    fn acc_one(sum: &mut f64, amount: f64, per_second: Option<f64>) {
        if let Some(ps) = per_second
            && amount != 0.0
        {
            *sum += amount / ps;
        }
    }
    let mut tensor = 0.0;
    acc_one(&mut tensor, work.flops, at.tensor);
    acc_one(&mut tensor, work.tf32_flops, at.tf32);
    acc_one(&mut tensor, work.fp8_flops, at.eight);
    acc_one(&mut tensor, work.nvfp4_flops, at.nvfp4);
    acc_one(&mut tensor, work.nvfp4_k96_flops, at.nvfp4_k96);

    let mut cuda = 0.0;
    acc_one(&mut cuda, work.operations + work.conversions, at.cuda);
    acc_one(&mut cuda, work.fused_multiply_adds, at.fused);
    acc_one(&mut cuda, work.integer_multiply_adds, at.multiply_adds);

    let mut special = 0.0;
    acc_one(&mut special, work.exponentials, at.special);

    let mut on_chip = 0.0;
    acc_one(&mut on_chip, work.shared_bytes, at.shared);
    acc_one(&mut on_chip, work.kept_bytes, at.kept);

    let mut device = 0.0;
    acc_one(&mut device, work.device_bytes, at.device);
    acc_one(&mut device, work.l2_bytes, at.l2);

    let mut integer = 0.0;
    acc_one(&mut integer, work.integer_operations, at.integer);

    let mut reductions = 0.0;
    acc_one(&mut reductions, work.global_reductions, at.reductions);
    acc_one(
        &mut reductions,
        work.partial_reductions,
        Some(at.partial_reductions),
    );
    acc_one(
        &mut reductions,
        work.whole_reductions,
        Some(at.whole_reductions),
    );
    acc_one(&mut reductions, work.pair_reductions, at.pair_reductions);
    acc_one(&mut reductions, work.bulk_reductions, at.bulk_reductions);

    let mut issue = 0.0;
    acc_one(&mut issue, work.issued(), at.issue);

    UnitSeconds {
        tensor,
        cuda,
        special,
        on_chip,
        device,
        integer,
        reductions,
        issue,
        unpriced: 0.0,
    }
}

pub fn units(work: &Work, at: &Rates) -> (UnitSeconds, Vec<f64>) {
    let sw = ScalarWork {
        flops: work.flops,
        operations: work.operations,
        exponentials: work.exponentials,
        conversions: work.conversions,
        device_bytes: work.device_bytes,
        l2_bytes: work.l2_bytes,
        shared_bytes: work.shared_bytes,
        tf32_flops: work.tf32_flops,
        fp8_flops: work.fp8_flops,
        nvfp4_flops: work.nvfp4_flops,
        nvfp4_k96_flops: work.nvfp4_k96_flops,
        kernels: work.kernels,
        kept_bytes: work.kept_bytes,
        integer_operations: work.integer_operations,
        integer_multiply_adds: work.integer_multiply_adds,
        fused_multiply_adds: work.fused_multiply_adds,
        issue_excess: work.issue_excess,
        shuffles: work.shuffles,
        global_reductions: work.global_reductions,
        partial_reductions: work.partial_reductions,
        whole_reductions: work.whole_reductions,
        pair_reductions: work.pair_reductions,
        bulk_reductions: work.bulk_reductions,
        control: work.control,
    };
    let on_units = units_seconds_scalars(&sw, at);
    let mut unpriced = Vec::with_capacity(22);
    let mut record = |amount: f64, per_second: Option<f64>| {
        if per_second.is_some() {
            unpriced.push(0.0);
        } else {
            unpriced.push(amount);
        }
    };
    record(work.flops, at.tensor);
    record(work.tf32_flops, at.tf32);
    record(work.fp8_flops, at.eight);
    record(work.nvfp4_flops, at.nvfp4);
    record(work.nvfp4_k96_flops, at.nvfp4_k96);
    record(work.operations + work.conversions, at.cuda);
    record(work.fused_multiply_adds, at.fused);
    record(work.integer_multiply_adds, at.multiply_adds);
    record(work.exponentials, at.special);
    record(work.shared_bytes, at.shared);
    record(work.kept_bytes, at.kept);
    record(work.device_bytes, at.device);
    record(work.l2_bytes, at.l2);
    record(work.integer_operations, at.integer);
    record(work.global_reductions, at.reductions);
    record(work.partial_reductions, Some(at.partial_reductions));
    record(work.whole_reductions, Some(at.whole_reductions));
    record(work.pair_reductions, at.pair_reductions);
    record(work.quad_reductions, None);
    record(work.bulk_reductions, at.bulk_reductions);
    record(work.issued(), at.issue);
    record(work.unpriced_operations, None);
    (on_units, unpriced)
}

pub fn latency_bound(work: &Work, at: &Rates, target: &TargetSpec, held: f64) -> f64 {
    let Some(mp) = target.architecture().multiprocessor else {
        return 0.0;
    };
    let Some(interval) = mp.issue_interval else {
        return 0.0;
    };
    if held <= 0.0 {
        return 0.0;
    }
    let Some(issue_rate) = at.issue else {
        return 0.0;
    };
    if issue_rate.is_infinite() {
        return 0.0;
    }
    let schedulers = (mp.issue_per_clock as f64) / 32.0;
    work.issued() / issue_rate * (interval / (held / schedulers)).max(1.0)
}

pub fn spanned(work: &Work, latency: Option<f64>) -> (f64, f64) {
    if work.span == 0.0 {
        return (0.0, 0.0);
    }
    match latency {
        None => (0.0, work.span),
        Some(lat) => (work.span * lat, 0.0),
    }
}

pub fn step_latency(target: &TargetSpec, device: bool) -> Option<f64> {
    if device {
        target.step_seconds()
    } else {
        target.kernel_step_seconds()
    }
}

/// The latencies a chain's steps wait on a target (`chained`), 0 where it states none.
struct Latencies {
    step: f64,
    fixed: f64,
    per_column: f64,
    mma_fixed: f64,
    mma_per_column: f64,
    fence: f64,
    per_fenced: f64,
    stored: f64,
    per_stored: f64,
    reduced: f64,
    per_reduced: f64,
    barrier: f64,
    copied: f64,
    per_byte: f64,
}

impl Latencies {
    fn of(target: &TargetSpec) -> Self {
        let (fixed, per_column) = target.product_latency().unwrap_or((0.0, 0.0));
        let (mma_fixed, mma_per_column) = target.mma_latency().unwrap_or((0.0, 0.0));
        let (fence, per_fenced) = target.fence_latency().unwrap_or((0.0, 0.0));
        let (stored, per_stored) = target.store_latency().unwrap_or((0.0, 0.0));
        let (reduced, per_reduced) = target.store_reduce_latency().unwrap_or((0.0, 0.0));
        let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));
        Self {
            step: target.kernel_step_seconds().unwrap_or(0.0),
            fixed,
            per_column,
            mma_fixed,
            mma_per_column,
            fence,
            per_fenced,
            stored,
            per_stored,
            reduced,
            per_reduced,
            barrier: target.barrier_seconds().unwrap_or(0.0),
            copied,
            per_byte,
        }
    }

    /// The seconds `chain` waits: its steps' latencies, or its ring's copies spread over its stages.
    fn waited(&self, chain: &Chain) -> f64 {
        let waited = chain.span * self.step
            + chain.products * self.fixed
            + chain.columns * self.per_column
            + chain.mma_products * self.mma_fixed
            + chain.mma_columns * self.mma_per_column
            + chain.fences * self.fence
            + chain.fence_bytes * self.per_fenced
            + chain.stores * self.stored
            + chain.store_bytes * self.per_stored
            + chain.reduced_stores * self.reduced
            + chain.reduced_store_bytes * self.per_reduced
            + chain.barriers * self.barrier
            + chain.exposed
            + (chain.whole_copies * self.copied + chain.whole_copy_bytes * self.per_byte).max(0.0);
        let ring = (chain.copies * self.copied + chain.copy_bytes * self.per_byte + waited)
            / (chain.stages as f64);
        waited.max(ring) + chain.seconds
    }
}

pub fn chained(work: &Work, target: &TargetSpec) -> f64 {
    let latencies = Latencies::of(target);
    let mut longest = 0.0f64;
    let mut i = 0;
    while i < work.chains.len() {
        longest = longest.max(latencies.waited(&work.chains[i]));
        i += 1;
    }
    longest
}

pub fn path(work: &Work, target: &TargetSpec) -> f64 {
    spanned(work, step_latency(target, false))
        .0
        .max(chained(work, target))
}

pub fn waited_whole(work: &Work, target: &TargetSpec) -> f64 {
    let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));
    let mut longest = 0.0f64;
    let mut i = 0;
    while i < work.chains.len() {
        let chain = &work.chains[i];
        longest = longest
            .max(chain.whole_copies * copied + chain.whole_copy_bytes * per_byte + chain.exposed);
        i += 1;
    }
    longest
}

/// Single-source-of-truth unit-seconds grouping for `(is_tpu, l2_shares_reductions)`.
#[inline]
pub fn grouped_for_flags(
    on_units: UnitSeconds,
    is_tpu: bool,
    l2_shares_reductions: bool,
) -> UnitSeconds {
    if !is_tpu {
        if l2_shares_reductions {
            return UnitSeconds {
                device: on_units.device + on_units.reductions,
                ..on_units
            };
        }
        return on_units;
    }
    UnitSeconds {
        cuda: on_units.cuda + on_units.special,
        special: 0.0,
        ..on_units
    }
}

pub fn grouped(on_units: UnitSeconds, target: &TargetSpec) -> UnitSeconds {
    grouped_for_flags(
        on_units,
        target.is_tpu(),
        target.architecture().rates.l2_shares_reductions,
    )
}

pub fn overlapped(on_units: UnitSeconds, target: &TargetSpec, waited: f64) -> f64 {
    let mut issued = grouped(on_units, target);
    if !target.is_tpu() {
        return issued.max_unit();
    }
    issued.device = (issued.device - waited).max(0.0);
    issued.max_unit() + waited
}

pub fn core_computed(work: &Work, target: &TargetSpec) -> f64 {
    let ran = grouped(units(work, &core_rates(target)).0, target);
    ran.tensor.max(ran.cuda)
}

pub fn copy_exposed(copied: f64, ran: f64, target: &TargetSpec) -> f64 {
    match core_rates(target).device {
        Some(rate) if rate != 0.0 => (copied / rate - ran).max(0.0),
        _ => 0.0,
    }
}

pub fn walked(work: &Work, target: &TargetSpec) -> f64 {
    let at = rates(target, false);
    overlapped(units(work, &at).0, target, 0.0).max(path(work, target))
}

pub fn seconds(work: &Work, target: &TargetSpec) -> f64 {
    let launch = target.launch_seconds().unwrap_or(0.0);
    let at = rates(target, true);
    let worked = overlapped(units(work, &at).0, target, 0.0).max(path(work, target));
    worked + work.kernels * launch
}

/// `count`, or one where it is below one, as the nonzero count a divisor takes.
const fn at_least_one(count: i64) -> NonZeroU64 {
    NonZeroU64::MIN.saturating_add(if count > 1 { count.unsigned_abs() - 1 } else { 0 })
}

/// The programs one wave of a launch holds: `resident` programs (at least one) on each of the
/// target's multiprocessors (one where it states none), saturating at `u64::MAX`.
pub fn wave(multiprocessors: Option<NonZeroU32>, resident: i64) -> NonZeroU64 {
    let held = at_least_one(resident);
    match multiprocessors {
        Some(sms) => held.saturating_mul(NonZeroU64::from(sms)),
        None => held,
    }
}

/// `⌈programs / over⌉`, exact for every `programs`: the quotient never exceeds `programs`'s
/// magnitude (or one), so it is computed in `i128` and returned without loss.
pub const fn spread(programs: i64, over: NonZeroU64) -> i64 {
    let whole = programs as i128 / over.get() as i128;
    let rest = programs as i128 % over.get() as i128;
    (if rest > 0 { whole + 1 } else { whole }) as i64
}

/// The base of `wide_product`'s low digit.
const DIGIT: u128 = u64::MAX as u128 + 1;

/// `a · b` exactly, as `(high, low)` with `a · b = high · 2^64 + low` and `low < 2^64`: the product
/// of a `u128` and a `u64` needs 192 bits, and each partial product, and `high`, stays below 2^128.
const fn wide_product(a: u128, b: u64) -> (u128, u64) {
    let low = (a % DIGIT) * b as u128;
    ((a / DIGIT) * b as u128 + low / DIGIT, (low % DIGIT) as u64)
}

/// `⌈x / d⌉`, for a nonzero `d`.
const fn ceil_quotient(x: u128, d: u128) -> u128 {
    x / d + !x.is_multiple_of(d) as u128
}

/// Whether the wide price `a` is below `b`.
const fn cheaper(a: (u128, u64), b: (u128, u64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// The waves `count` splits of `programs` take, times each split's blocks, exactly: the price
/// `waved_spans` minimises, `⌈programs · count / wave_size⌉ · ⌈blocks / count⌉` (`wide_product`).
fn spans_price(blocks: u64, programs: u64, wave_size: NonZeroU64, count: NonZeroU64) -> (u128, u64) {
    let split = count.get() as u128;
    let waves = ceil_quotient(programs as u128 * split, wave_size.get() as u128);
    wide_product(waves, ceil_quotient(blocks as u128, split) as u64)
}

/// The fewest splits, at least `fewest` (and one) and at most `blocks`, whose `spans_price` is least.
pub fn waved_spans(blocks: u64, programs: u64, wave_size: NonZeroU64, fewest: u64) -> NonZeroU64 {
    let mut count = NonZeroU64::MIN.saturating_add(fewest.saturating_sub(1));
    let mut best_count = count;
    let mut best_price = spans_price(blocks, programs, wave_size, count);
    while count.get() < blocks {
        count = count.saturating_add(1);
        let price = spans_price(blocks, programs, wave_size, count);
        if cheaper(price, best_price) {
            best_price = price;
            best_count = count;
        }
    }
    best_count
}

pub fn sharing(programs: i64, resident: i64, target: &TargetSpec) -> i64 {
    match target.multiprocessors {
        None => resident,
        Some(sms) => resident.min(spread(programs, NonZeroU64::from(sms))),
    }
}

/// The programs a launch's busiest multiprocessor runs: each of `programs`'s waves of `wave_size`
/// spread over `multiprocessors`, saturating at `i64::MAX`.
pub fn busiest_programs(programs: i64, wave_size: NonZeroU64, multiprocessors: NonZeroU32) -> i64 {
    let count = programs.max(1);
    let first_wave = if count.unsigned_abs() < wave_size.get() {
        count
    } else {
        wave_size.get() as i64
    };
    spread(count, wave_size).saturating_mul(spread(first_wave, NonZeroU64::from(multiprocessors)))
}

pub fn streamed(
    per_program_bytes: f64,
    busiest: i64,
    bandwidth: f64,
    multiprocessors: NonZeroU32,
) -> f64 {
    (busiest as f64) * per_program_bytes * f64::from(multiprocessors.get()) / bandwidth
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Serial {
    pub consumers: i64,
    pub ahead: f64,
}

impl Default for Serial {
    fn default() -> Self {
        Self {
            consumers: 1,
            ahead: 0.0,
        }
    }
}

impl Serial {
    pub fn hidden(self, tensor: f64, issue: f64) -> f64 {
        if self.consumers < 3 {
            return 0.0;
        }
        (tensor * self.ahead).min(issue) * ((self.consumers - 2) as f64)
            / ((self.consumers - 1) as f64)
    }
}

/// What one wave of a launch's programs resident on a multiprocessor is priced from (`launch_seconds`).
struct ResidentWave<'a> {
    per_program: &'a Work,
    at: &'a Rates,
    target: &'a TargetSpec,
    share: f64,
    warps: f64,
    turns: bool,
    throughput: f64,
    taken: f64,
    chain: f64,
    exposed: f64,
    lone: f64,
}

impl ResidentWave<'_> {
    /// The seconds a wave of `held` resident programs takes.
    fn seconds(&self, held: i64) -> f64 {
        let bound = latency_bound(
            self.per_program,
            self.at,
            self.target,
            (1.0 + self.share * ((held - 1) as f64)) * self.warps,
        );
        if !self.turns {
            return ((held as f64) * self.throughput.max(bound)).max(self.lone);
        }
        let alone = self.chain + if held == 1 { self.exposed } else { 0.0 };
        ((held as f64) * self.taken.max(bound)).max(alone)
    }
}

pub fn launch_seconds(
    work: &Work,
    programs: i64,
    target: &TargetSpec,
    resident: i64,
    warps: f64,
    serial: Option<Serial>,
) -> f64 {
    let count = programs.max(1);
    let per_program = work.scaled_per_program(count as f64);
    let sms = match target.multiprocessors {
        Some(m) => NonZeroU64::from(m),
        None => NonZeroU64::MIN,
    };
    let per_sm = spread(count, sms);
    let waves = spread(count, wave(target.multiprocessors, resident));
    let at = core_rates(target);
    let on_units = units(&per_program, &at).0;
    let turns = serial.is_some() && target.clocks().copy.is_some();
    let exposed = if turns {
        waited_whole(&per_program, target)
    } else {
        0.0
    };
    let tpu_waited = if target.is_tpu() {
        waited_whole(&per_program, target)
    } else {
        0.0
    };
    let taken = overlapped(on_units, target, tpu_waited);
    let chain = match serial {
        None => 0.0,
        Some(s) => on_units.tensor + on_units.issue - s.hidden(on_units.tensor, on_units.issue),
    };
    let throughput = taken.max(chain);
    let mp = target.architecture().multiprocessor;
    let share = match mp {
        Some(m) => m.resident_issue_share,
        None => 1.0,
    };
    let walked = path(&per_program, target);
    let lone = match mp {
        Some(m) if warps > 0.0 && warps <= (m.issue_per_clock as f64) / 32.0 => {
            throughput.max(latency_bound(&per_program, &at, target, warps)) + walked
        }
        _ => 0.0,
    };

    let one_wave = ResidentWave {
        per_program: &per_program,
        at: &at,
        target,
        share,
        warps,
        turns,
        throughput,
        taken,
        chain,
        exposed,
        lone,
    };

    let chunk = resident.min(per_sm).max(1);
    let full = per_sm / chunk;
    let left = per_sm % chunk;
    let busiest = (full as f64) * one_wave.seconds(chunk)
        + if left > 0 { one_wave.seconds(left) } else { 0.0 };
    let wave_secs = busiest
        .max((waves as f64) * walked)
        .max(streamed_busiest(&per_program, count, resident, target));
    (wave_secs + target.launch_seconds().unwrap_or(0.0)).max(seconds(work, target))
}

/// The seconds a GPU launch's busiest multiprocessor streams its programs' device bytes at its
/// share of the device's rate (`streamed`, `busiest_programs`): a launch of programs its
/// multiprocessors take unevenly waits on its busiest's, past the whole launch's bytes at the
/// device's rate (a B200's decode step at 192 programs, two on some of its 148, ran 200 us, at 256
/// 164, priced alike at the device bound); 0 where the target states no multiprocessors or device
/// rate, or is a TPU's, whose cores' copies its programs' price holds (`overlapped`).
fn streamed_busiest(per_program: &Work, programs: i64, resident: i64, target: &TargetSpec) -> f64 {
    if target.is_tpu() {
        return 0.0;
    }
    match (target.multiprocessors, rates(target, true).device) {
        (Some(sms), Some(bandwidth)) if bandwidth > 0.0 => {
            let busiest = busiest_programs(programs, wave(Some(sms), resident), sms);
            streamed(per_program.device_bytes, busiest, bandwidth, sms)
        }
        _ => 0.0,
    }
}

/// XLA fusion schedule (`dew.algebra.cost.Fused`).
#[derive(Debug, Clone)]
pub struct FusedSchedule {
    pub facts: TargetSpec,
}

impl FusedSchedule {
    pub fn pieces(&self, done: &Work) -> Vec<f64> {
        let at = rates(&self.facts, true);
        let fixed = self.facts.fixed_seconds().unwrap_or(0.0);
        vec![units(done, &at).0.sum() + done.kernels * fixed]
    }

    pub fn spanned(&self, done: &Work) -> f64 {
        spanned(done, step_latency(&self.facts, true)).0
    }

    pub fn price(&self, done: &Work) -> f64 {
        let pieces = self.pieces(done);
        let mut price = self.spanned(done);
        let mut i = 0;
        while i < pieces.len() {
            price = price.max(pieces[i]);
            i += 1;
        }
        price
    }

    pub fn tiebreak(&self, _done: &Work) -> f64 {
        0.0
    }

    pub fn unpriced(&self, done: &Work) -> Vec<f64> {
        let at = rates(&self.facts, true);
        let mut out = units(done, &at).1;
        out.push(spanned(done, step_latency(&self.facts, true)).1);
        out.push(if self.facts.fixed_seconds().is_none() {
            done.kernels
        } else {
            0.0
        });
        out
    }
}

/// Template tile-walk schedule (`dew.algebra.cost.Walk`).
#[derive(Debug, Clone)]
pub struct WalkSchedule {
    pub facts: TargetSpec,
}

impl WalkSchedule {
    pub fn pieces(&self, done: &Work) -> Vec<f64> {
        let at = rates(&self.facts, false);
        let on_units = units(done, &at).0;
        grouped(on_units, &self.facts).as_array().to_vec()
    }

    pub fn spanned(&self, done: &Work) -> f64 {
        path(done, &self.facts)
    }

    pub fn price(&self, done: &Work) -> f64 {
        walked(done, &self.facts)
    }

    pub fn tiebreak(&self, done: &Work) -> f64 {
        let at = rates(&self.facts, false);
        units(done, &at).0.sum()
    }

    pub fn unpriced(&self, done: &Work) -> Vec<f64> {
        let at = rates(&self.facts, false);
        let mut out = units(done, &at).1;
        out.push(spanned(done, step_latency(&self.facts, false)).1);
        out
    }
}

pub fn cheaper_values(
    form_value: f64,
    form_unpriced: &[f64],
    than_value: f64,
    than_unpriced: &[f64],
) -> bool {
    if !(form_value < than_value && form_unpriced.len() == than_unpriced.len()) {
        return false;
    }
    let mut within = true;
    let mut i = 0;
    while within && i < form_unpriced.len() {
        within = form_unpriced[i] <= than_unpriced[i];
        i += 1;
    }
    within
}

// === Shared operation work & product-mode tables (retiring operation_work.py & product_modes.py) ===

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelFormsKind {
    None,
    Approximate,
    Accurate,
}

pub fn mosaic_division() -> Work {
    Work {
        exponentials: 1.0,
        operations: 7.0,
        ..Work::default()
    }
}

pub fn ieee_division() -> Work {
    Work {
        exponentials: 1.0,
        operations: 6.0,
        ..Work::default()
    }
}

pub fn polynomial_form(prim_name: &str) -> Option<Work> {
    match prim_name {
        "erf" => Some(Work {
            exponentials: 1.0,
            operations: 21.0,
            integer_operations: 2.0,
            ..Work::default()
        }),
        "atan2" => Some(mosaic_division().add_parallel(&Work {
            exponentials: 1.0,
            operations: 30.0,
            integer_operations: 3.0,
            ..Work::default()
        })),
        _ => None,
    }
}

pub fn kernel_form(kind: KernelFormsKind, prim_name: &str) -> Option<Work> {
    match kind {
        KernelFormsKind::None => None,
        KernelFormsKind::Approximate => match prim_name {
            "exp" | "log" => Some(Work {
                exponentials: 1.0,
                operations: 1.0,
                ..Work::default()
            }),
            "exp2" | "log2" | "tanh" | "sin" | "cos" => Some(Work {
                exponentials: 1.0,
                ..Work::default()
            }),
            "sqrt" | "rsqrt" => Some(Work {
                exponentials: 1.0,
                operations: 3.0,
                ..Work::default()
            }),
            "logistic" => Some(Work {
                exponentials: 2.0,
                operations: 3.0,
                ..Work::default()
            }),
            "div" => Some(mosaic_division()),
            other => polynomial_form(other),
        },
        KernelFormsKind::Accurate => match prim_name {
            "exp" => Some(Work {
                exponentials: 1.0,
                operations: 7.0,
                conversions: 1.0,
                integer_operations: 1.0,
                ..Work::default()
            }),
            "exp2" => Some(Work {
                exponentials: 1.0,
                ..Work::default()
            }),
            "log" => Some(Work {
                operations: 21.0,
                conversions: 1.0,
                integer_operations: 4.0,
                ..Work::default()
            }),
            "log2" => Some(Work {
                operations: 23.0,
                conversions: 1.0,
                integer_operations: 4.0,
                ..Work::default()
            }),
            "tanh" => Some(Work {
                exponentials: 2.0,
                operations: 13.0,
                integer_operations: 3.0,
                ..Work::default()
            }),
            "logistic" => Some(Work {
                exponentials: 2.0,
                operations: 9.0,
                conversions: 1.0,
                integer_operations: 1.0,
                ..Work::default()
            }),
            "sqrt" | "rsqrt" => Some(Work {
                exponentials: 1.0,
                operations: 3.0,
                ..Work::default()
            }),
            "div" => Some(mosaic_division()),
            other => polynomial_form(other),
        },
    }
}

pub fn xla_form(prim_name: &str) -> Option<Work> {
    match prim_name {
        "exp" => Some(Work {
            exponentials: 1.0,
            operations: 6.0,
            integer_operations: 1.0,
            ..Work::default()
        }),
        "exp2" => Some(Work {
            exponentials: 1.0,
            operations: 7.0,
            integer_operations: 1.0,
            ..Work::default()
        }),
        "log" => Some(Work {
            operations: 19.0,
            conversions: 1.0,
            integer_operations: 4.0,
            ..Work::default()
        }),
        "log2" => Some(Work {
            operations: 20.0,
            conversions: 1.0,
            integer_operations: 4.0,
            ..Work::default()
        }),
        "log1p" => Some(Work {
            operations: 19.0,
            conversions: 1.0,
            integer_operations: 6.0,
            ..Work::default()
        }),
        "sqrt" | "rsqrt" => Some(Work {
            exponentials: 1.0,
            operations: 3.0,
            ..Work::default()
        }),
        _ => None,
    }
}

pub fn conversion_form(src_dtype: &str, dst_dtype: &str) -> Option<Work> {
    match (src_dtype, dst_dtype) {
        ("float32", "bfloat16") | ("float32", "float16") | ("float32", "float8_e4m3fn") => {
            Some(Work {
                conversions: 0.5,
                ..Work::default()
            })
        }
        ("bfloat16", "float32") => Some(Work {
            integer_operations: 1.0,
            ..Work::default()
        }),
        ("float16", "float32") => Some(Work {
            operations: 1.0,
            ..Work::default()
        }),
        ("float8_e4m3fn", "float32") => Some(Work {
            conversions: 0.5,
            operations: 1.0,
            ..Work::default()
        }),
        ("float32", "int32") => Some(Work {
            conversions: 1.0,
            operations: 2.0,
            ..Work::default()
        }),
        ("int32", "float32") => Some(Work {
            conversions: 1.0,
            ..Work::default()
        }),
        ("bfloat16", "float16") => Some(Work {
            integer_operations: 1.0,
            conversions: 0.5,
            ..Work::default()
        }),
        _ => None,
    }
}

pub fn software_division_work(is_cuda_mp: bool, kind: KernelFormsKind) -> Work {
    match (is_cuda_mp, kind) {
        (true, KernelFormsKind::None) => Work {
            conversions: 6.0,
            exponentials: 3.0,
            fused_multiply_adds: 10.0,
            integer_operations: 95.0,
            operations: 82.0,
            ..Work::default()
        },
        (false, KernelFormsKind::None) => Work {
            conversions: 6.0,
            integer_operations: 95.0,
            operations: 77.0,
            ..Work::default()
        },
        (true, KernelFormsKind::Approximate | KernelFormsKind::Accurate) => Work {
            conversions: 6.0,
            exponentials: 3.0,
            fused_multiply_adds: 10.0,
            integer_operations: 95.0,
            operations: 89.0,
            ..Work::default()
        },
        (false, KernelFormsKind::Approximate | KernelFormsKind::Accurate) => Work {
            conversions: 6.0,
            integer_operations: 95.0,
            operations: 81.0,
            ..Work::default()
        },
    }
}

pub fn tpu_passes(precision_name: &str) -> Option<i64> {
    match precision_name {
        "DEFAULT" => Some(1),
        "HIGH" => Some(3),
        "HIGHEST" => Some(6),
        _ => None,
    }
}

pub fn tpu_algorithm_precision(preset_name: &str) -> Option<&'static str> {
    match preset_name {
        "BF16_BF16_F32" => Some("DEFAULT"),
        "BF16_BF16_F32_X3" => Some("HIGH"),
        "BF16_BF16_F32_X6" => Some("HIGHEST"),
        _ => None,
    }
}

pub fn mode_work_field(mode: &str) -> &'static str {
    match mode {
        "16bit" => "flops",
        "tf32" => "tf32_flops",
        "8bit" => "fp8_flops",
        "fp32" => "operations",
        _ => "unpriced_operations",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::target_by_generation;

    #[test]
    fn chain_ring_validation_and_pruning() {
        let bad = Chain {
            copies: 1.0,
            stages: 1,
            ..Chain::default()
        };
        assert!(bad.validate().is_err());

        let c1 = Chain {
            products: 2.0,
            columns: 128.0,
            copies: 1.0,
            stages: 3,
            ..Chain::default()
        };
        let c2 = Chain {
            products: 1.0,
            columns: 64.0,
            copies: 1.0,
            stages: 3,
            ..Chain::default()
        };
        assert!(c1.outlasts(&c2));
        assert_eq!(kept_chains(&[c1, c2]).len(), 1);
    }

    #[test]
    fn work_pricing_parity_on_hopper_and_tpu() {
        let h100 = target_by_generation("sm90").unwrap();
        let w = Work {
            flops: 4096.0 * 1000.0,
            operations: 128.0 * 1000.0,
            device_bytes: 1e9,
            kernels: 1.0,
            ..Work::default()
        };
        let r_sm = rates(&h100, false);
        let r_dev = rates(&h100, true);
        assert!(r_sm.tensor.unwrap() > 0.0);
        assert!(r_dev.device.unwrap() > 0.0);
        let s = launch_seconds(&w, 132, &h100, 1, 4.0, None);
        assert!(s > 0.0);

        let v5e = target_by_generation("v5e").unwrap();
        let ws = WalkSchedule { facts: v5e };
        let tpu_w = Work {
            flops: 131072.0 * 10.0,
            operations: 1000.0,
            exponentials: 500.0,
            ..Work::default()
        };
        assert!(ws.price(&tpu_w) > 0.0);
        let wave_296 = NonZeroU64::new(296).unwrap();
        assert_eq!(waved_spans(192, 32, wave_296, 1).get(), 64);
        assert_eq!(waved_spans(192, 32, wave_296, 65).get(), 192);
        // Both splits of 2^62 + 2 programs cost 2^62 + 2 exactly: the first is the fewest.
        let two = NonZeroU64::new(2).unwrap();
        assert_eq!(waved_spans(2, (1 << 62) + 2, two, 1).get(), 1);

        let store_w = Work {
            chains: vec![Chain {
                stores: 1.0,
                store_bytes: 16384.0,
                reduced_stores: 1.0,
                reduced_store_bytes: 8192.0,
                ..Chain::default()
            }],
            ..Work::default()
        };
        let expected_store = 32.5e-9 + 16384.0 * 15.8e-12 + 36.7e-9 + 8192.0 * 19.74e-12;
        assert!((chained(&store_w, &h100) - expected_store).abs() < 1e-15);

        let shared_l2 = grouped(
            UnitSeconds {
                device: 2.0,
                reductions: 3.0,
                ..UnitSeconds::default()
            },
            &h100,
        );
        assert_eq!(shared_l2.device, 5.0);
        assert_eq!(shared_l2.reductions, 3.0);

        let b200 = target_by_generation("sm100").unwrap();
        let unshared_l2 = grouped(
            UnitSeconds {
                device: 2.0,
                reductions: 3.0,
                ..UnitSeconds::default()
            },
            &b200,
        );
        assert_eq!(unshared_l2.device, 2.0);

        let lone_w = Work {
            flops: 4096.0 * 100.0 * 132.0,
            chains: vec![Chain {
                products: 100.0,
                columns: 6400.0,
                ..Chain::default()
            }],
            ..Work::default()
        };
        let s_4w = launch_seconds(&lone_w, 132, &h100, 1, 4.0, None);
        let s_8w = launch_seconds(&lone_w, 132, &h100, 1, 8.0, None);
        assert!(s_4w > s_8w);
    }
}
