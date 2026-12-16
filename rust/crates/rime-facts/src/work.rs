//! Unified `Work`, `Chain`, `Rates`, `UnitSeconds`, `Serial`, schedule pricing (`FusedSchedule`,
//! `WalkSchedule`, `cheaper`), `launch_seconds`, `product_mode`, and `operation_work` rules.
//!
//! Single Rust source of truth shared directly by `rime-algebra`, `rime-schedule`, and Python
//! consumers via `dew._rime.facts` (retiring `templates/cost.py`, `operation_work.py`,
//! `product_modes.py`, and `algebra/cost.py` pricing duplication).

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

pub fn kept_chains(chains: &[Chain]) -> Vec<Chain> {
    let mut kept: Vec<Chain> = Vec::with_capacity(chains.len());
    for &chain in chains {
        if kept.iter().any(|held| held.outlasts(&chain)) {
            continue;
        }
        kept.retain(|held| !chain.outlasts(held));
        kept.push(chain);
    }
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
    for one in first {
        for other in then {
            product.push(one.then(other));
        }
    }
    kept_chains(&product)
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
    for i in 0..len {
        out.push(left.get(i).copied().unwrap_or(0.0) + right.get(i).copied().unwrap_or(0.0));
    }
    out
}

pub fn by_buffer_max(reads: &[&[f64]]) -> Vec<f64> {
    let len = reads.iter().map(|r| r.len()).max().unwrap_or(0);
    if len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let mut best = reads[0].get(i).copied().unwrap_or(0.0);
        for slice in &reads[1..] {
            let v = slice.get(i).copied().unwrap_or(0.0);
            if v > best {
                best = v;
            }
        }
        out.push(best);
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
            device_reads: self.device_reads.iter().map(|r| r * count).collect(),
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
            chains: self.chains.iter().map(|c| c.times(count)).collect(),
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
    for w in &works[1..] {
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
    let read_slices: Vec<&[f64]> = works.iter().map(|w| w.device_reads.as_slice()).collect();
    acc.device_reads = by_buffer_max(&read_slices);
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

pub fn rates(target: &TargetSpec, device: bool) -> Rates {
    let clock = target.loaded_clock_hz();
    let each = if !device {
        clock
    } else {
        match (clock, target.multiprocessors) {
            (Some(c), Some(m)) if c != 0.0 && m != 0 => Some(c * (m as f64)),
            _ => None,
        }
    };
    let scale = |per_clock: Option<f64>| match (per_clock, each) {
        (Some(p), Some(e)) => Some(p * e),
        _ => None,
    };

    let arch = target.architecture();
    let held = arch.multiprocessor;
    let is_tpu = target.is_tpu();

    let mut tensor = scale(target.tensor_rate("16bit"));
    let mut eight = scale(target.tensor_rate("8bit"));
    if device {
        tensor = tensor.or_else(|| target.bf16_peak());
        eight = eight.or_else(|| target.fp8_peak());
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
        scale(held.map(|h| h.shared_bytes_per_clock as f64))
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
    let residual = |slower: Option<f64>| match slower {
        Some(s) if s != 0.0 && s < fast => scale(Some(1.0 / (1.0 / s - 1.0 / fast))),
        _ => None,
    };
    let partial = residual(half);
    let filled = residual(whole);

    let issue = if device || held.is_none() {
        Some(f64::INFINITY)
    } else {
        scale(held.map(|h| h.issue_per_clock as f64))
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
        tf32: scale(target.tensor_rate("tf32")),
        eight,
        nvfp4: scale(target.tensor_rate("nvfp4")),
        nvfp4_k96: scale(target.tensor_rate("nvfp4_k96")),
        cuda: scale(lanes),
        special: scale(arch.rates.exponentials_per_clock),
        shared: if device { Some(f64::INFINITY) } else { staged },
        kept,
        integer: scale(arch.rates.integer_per_clock),
        multiply_adds: scale(arch.rates.integer_multiply_adds_per_clock),
        device: if device {
            target.memory_rate()
        } else {
            Some(f64::INFINITY)
        },
        l2,
        reductions: scale(if fast != 0.0 { Some(fast) } else { None }),
        partial_reductions: match partial {
            Some(v) if v != 0.0 => v,
            _ => f64::INFINITY,
        },
        whole_reductions: match filled {
            Some(v) if v != 0.0 => v,
            _ => f64::INFINITY,
        },
        pair_reductions: scale(arch.rates.pair_reduction_requests_per_clock),
        bulk_reductions: scale(arch.rates.l2_reduction_bytes_per_clock),
        issue,
        fused: if held.is_none() {
            scale(vector)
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
            Some(m) if m != 0 => m as f64,
            _ => 1.0,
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

    pub fn sum(self) -> f64 {
        self.as_array().iter().sum()
    }

    pub fn max_unit(self) -> f64 {
        self.as_array()
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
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

pub fn chained(work: &Work, target: &TargetSpec) -> f64 {
    let step = target.kernel_step_seconds().unwrap_or(0.0);
    let (fixed, per_column) = target.product_latency().unwrap_or((0.0, 0.0));
    let (mma_fixed, mma_per_column) = target.mma_latency().unwrap_or((0.0, 0.0));
    let (fence, per_fenced) = target.fence_latency().unwrap_or((0.0, 0.0));
    let (stored, per_stored) = target.store_latency().unwrap_or((0.0, 0.0));
    let (reduced, per_reduced) = target.store_reduce_latency().unwrap_or((0.0, 0.0));
    let barrier = target.barrier_seconds().unwrap_or(0.0);
    let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));

    work.chains
        .iter()
        .map(|chain| {
            let waited = chain.span * step
                + chain.products * fixed
                + chain.columns * per_column
                + chain.mma_products * mma_fixed
                + chain.mma_columns * mma_per_column
                + chain.fences * fence
                + chain.fence_bytes * per_fenced
                + chain.stores * stored
                + chain.store_bytes * per_stored
                + chain.reduced_stores * reduced
                + chain.reduced_store_bytes * per_reduced
                + chain.barriers * barrier
                + chain.exposed
                + (chain.whole_copies * copied + chain.whole_copy_bytes * per_byte).max(0.0);
            let ring = (chain.copies * copied + chain.copy_bytes * per_byte + waited)
                / (chain.stages as f64);
            waited.max(ring) + chain.seconds
        })
        .fold(0.0f64, f64::max)
}

pub fn path(work: &Work, target: &TargetSpec) -> f64 {
    spanned(work, step_latency(target, false))
        .0
        .max(chained(work, target))
}

pub fn waited_whole(work: &Work, target: &TargetSpec) -> f64 {
    let (copied, per_byte) = target.copy_latency().unwrap_or((0.0, 0.0));
    work.chains
        .iter()
        .map(|chain| {
            chain.whole_copies * copied + chain.whole_copy_bytes * per_byte + chain.exposed
        })
        .fold(0.0f64, f64::max)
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

pub const fn wave(multiprocessors: Option<i64>, resident: i64) -> i64 {
    let sms = match multiprocessors {
        Some(m) if m != 0 => m,
        _ => 1,
    };
    let res = if resident > 1 { resident } else { 1 };
    sms * res
}

pub const fn spread(programs: i64, over: i64) -> i64 {
    if programs >= 0 {
        (programs + over - 1) / over
    } else {
        programs / over
    }
}

pub fn waved_spans(blocks: i64, programs: i64, wave_size: i64, fewest: i64) -> i64 {
    let start = fewest.max(1);
    let mut best_count = start;
    let mut best_cost = spread(programs * start, wave_size) * spread(blocks, start);
    for count in (start + 1)..=blocks {
        let cost = spread(programs * count, wave_size) * spread(blocks, count);
        if cost < best_cost {
            best_cost = cost;
            best_count = count;
        }
    }
    best_count
}

pub fn sharing(programs: i64, resident: i64, target: &TargetSpec) -> i64 {
    match target.multiprocessors {
        None => resident,
        Some(sms) => resident.min(spread(programs, sms)),
    }
}

pub const fn busiest_programs(programs: i64, wave_size: i64, multiprocessors: i64) -> i64 {
    let count = if programs > 1 { programs } else { 1 };
    let first_wave = if count < wave_size { count } else { wave_size };
    spread(count, wave_size) * spread(first_wave, multiprocessors)
}

pub fn streamed(
    per_program_bytes: f64,
    busiest: i64,
    bandwidth: f64,
    multiprocessors: i64,
) -> f64 {
    (busiest as f64) * per_program_bytes * (multiprocessors as f64) / bandwidth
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
        Some(m) if m != 0 => m,
        _ => 1,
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
    let share = mp.map_or(1.0, |m| m.resident_issue_share);
    let walked = path(&per_program, target);
    let lone = match mp {
        Some(m) if warps > 0.0 && warps <= (m.issue_per_clock as f64) / 32.0 => {
            throughput.max(latency_bound(&per_program, &at, target, warps)) + walked
        }
        _ => 0.0,
    };

    let resident_wave = |held: i64| -> f64 {
        let bound = latency_bound(
            &per_program,
            &at,
            target,
            (1.0 + share * ((held - 1) as f64)) * warps,
        );
        if !turns {
            return ((held as f64) * throughput.max(bound)).max(lone);
        }
        let alone = chain + if held == 1 { exposed } else { 0.0 };
        ((held as f64) * taken.max(bound)).max(alone)
    };

    let chunk = resident.min(per_sm).max(1);
    let full = per_sm / chunk;
    let left = per_sm % chunk;
    let busiest = (full as f64) * resident_wave(resident.min(per_sm))
        + if left > 0 { resident_wave(left) } else { 0.0 };
    let wave_secs = busiest.max((waves as f64) * walked);
    (wave_secs + target.launch_seconds().unwrap_or(0.0)).max(seconds(work, target))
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
        self.pieces(done)
            .into_iter()
            .fold(self.spanned(done), f64::max)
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
    form_value < than_value
        && form_unpriced.len() == than_unpriced.len()
        && form_unpriced
            .iter()
            .zip(than_unpriced.iter())
            .all(|(a, b)| a <= b)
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
        assert_eq!(waved_spans(192, 32, 296, 1), 64);
        assert_eq!(waved_spans(192, 32, 296, 65), 192);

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
