//! Pure-Rust (`#![forbid(unsafe_code)]`, zero external dependencies) Layer 2 in-cell GBDT
//! residual model and canonical 23-feature dimensionless physics extractor for `ResidualCalibrator`.
//!
//! Design:
//! - Extracts 23 dimensionless hardware/workload ratios directly from pinned `nvgpu-lean` SKU
//!   facts and `rime-facts::Work` counters (explicitly excluding raw `ptxas` covariates, which
//!   degraded held-out regret in cross-validation).
//! - Trains a deterministic SplitMix64 bootstrap ensemble of L2-regularized histogram regression
//!   trees (best-first up to `max_leaf_nodes`, capped `max_depth`, `min_samples_leaf`) over
//!   centered log-residuals `ln(observed / physics) - layer1_bias`.
//! - Calibrates out-of-bag residual spread with split-conformal 80%/95% widening and clips member
//!   predictions within `[min_target - 0.5, max_target + 0.5]` so unseen configurations cannot blow
//!   up. Activated strictly inside calibrated `(sku, family)` cells with `>= min_cell_rows` rows.

use crate::FactsError;
use crate::bounds::{BoundsError, RatedResource, SkuBounds, SplitMix64, sample_variance};
use crate::catalog::pinned_facts_for;
use crate::nvgpu_lean::NvgpuLeanFacts;
use crate::work::Work;

/// Number of canonical dimensionless features for Layer 2 in-cell GBDT residual modeling.
pub const RESIDUAL_FEATURE_COUNT: usize = 23;

/// Ordered names of the 23 dimensionless residual features (no raw `ptxas` covariates).
pub const RESIDUAL_FEATURE_NAMES: [&str; RESIDUAL_FEATURE_COUNT] = [
    "share_dram",
    "share_l2",
    "share_shared",
    "share_tensor16",
    "share_tensor8",
    "share_tf32",
    "share_mufu",
    "share_issue",
    "log_intensity_over_balance",
    "log_waves",
    "tail",
    "log_launches",
    "occupancy_threads",
    "regs_pressure",
    "regs_per_thread",
    "smem_pressure",
    "fp8_share",
    "exp_per_flop",
    "reductions_per_byte",
    "clock_ratio",
    "log_rime_over_lean",
    "rime_priced",
    "log_seconds_scale",
];

/// Per-launch workload summary consumed by `extract_residual_features`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchFeatureInput {
    pub work: Work,
    pub programs: u64,
    pub resident: u64,
    pub warps: f64,
    pub live_regs: f64,
    pub shared_bytes_cta: u64,
}

/// Computes the `nvgpu-lean` physics runtime bound (seconds) and the canonical 23 dimensionless
/// residual features for a sequence of launches on a SKU.
pub fn extract_residual_features_from_facts(
    facts: &NvgpuLeanFacts,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    if launches.is_empty() {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features requires at least one launch".into(),
        ));
    }
    let bounds = SkuBounds::from_facts(facts)?;
    let sms = f64::from(bounds.sms);
    let clock_hz = (bounds.clock_mhz as f64) * 1e6;
    let res_per_s = |res: Option<&RatedResource>, label: &str| -> Result<f64, BoundsError> {
        res.map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
            .filter(|&v| v.is_finite() && v > 0.0)
            .ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} missing positive {label} rate", facts.part))
            })
    };
    let dram_per_s = res_per_s(bounds.dram.as_ref(), "DRAM")?;
    let l2_per_s = res_per_s(bounds.l2.as_ref(), "L2 slices")?;
    let shared_per_s = res_per_s(bounds.l1.as_ref(), "L1/shared")?;
    let fma16_per_s = res_per_s(bounds.tensor_macs_16.as_ref(), "16-bit tensor")?;
    let fma8_per_s = bounds
        .tensor_macs_8
        .as_ref()
        .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
        .filter(|&v| v.is_finite() && v > 0.0);
    let fma_tf32_per_s = bounds
        .tensor_macs_tf32
        .as_ref()
        .map(|r| r.capacity.aggregate_per_cycle_f64() * clock_hz)
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(fma16_per_s);
    let mufu_pipe = bounds.pipes.get("MUFU").ok_or_else(|| {
        BoundsError::InvalidModel(format!("SKU {:?} missing MUFU pipe interval", facts.part))
    })?;
    let mufu_per_s = (mufu_pipe.instances as f64 / mufu_pipe.interval as f64) * clock_hz;
    let issue_per_s = (bounds.issue.instances as f64 / bounds.issue.interval as f64) * clock_hz;
    let threads_per_sm = facts
        .max_threads_per_sm
        .map(|v| v as f64)
        .filter(|&v| v > 0.0)
        .ok_or_else(|| {
            BoundsError::InvalidModel(format!("SKU {:?} missing max_threads_per_sm", facts.part))
        })?;
    let regs_per_sm = facts
        .regs_per_sm
        .map(|v| v as f64)
        .filter(|&v| v > 0.0)
        .ok_or_else(|| {
            BoundsError::InvalidModel(format!("SKU {:?} missing regs_per_sm", facts.part))
        })?;
    let smem_per_sm = facts
        .smem_per_sm
        .map(|v| v as f64)
        .filter(|&v| v > 0.0)
        .ok_or_else(|| {
            BoundsError::InvalidModel(format!("SKU {:?} missing smem_per_sm", facts.part))
        })?;
    let kernel_gap_s = facts
        .launch_kernel_gap_ps
        .map_or(0.0, |ps| (ps as f64) * 1e-12);

    let mut term_sums = [0.0f64; 8];
    let mut lean_total = 0.0f64;
    let mut max_waves = 0.0f64;
    let mut max_tail = 1.0f64;

    let mut total_flops = 0.0f64;
    let mut total_fp8_flops = 0.0f64;
    let mut total_device_bytes = 0.0f64;
    let mut total_exponentials = 0.0f64;
    let mut total_reductions = 0.0f64;
    let mut max_live_regs = 0.0f64;
    let mut max_warps = 0.0f64;
    let mut max_resident = 1u64;
    let mut max_shared_cta = 0u64;

    for launch in launches {
        let w = &launch.work;
        let t_dram = w.device_bytes.max(0.0) / dram_per_s;
        let t_l2 = w.l2_bytes.max(0.0) / l2_per_s;
        let t_shared = w.shared_bytes.max(0.0) / shared_per_s;
        let t_tensor16 = (w.flops - w.tf32_flops).max(0.0) / (2.0 * fma16_per_s);
        let t_tensor8 = match fma8_per_s {
            Some(rate) => w.fp8_flops.max(0.0) / (2.0 * rate),
            None => 0.0,
        };
        let t_tf32 = w.tf32_flops.max(0.0) / (2.0 * fma_tf32_per_s);
        let t_mufu = w.exponentials.max(0.0) / (32.0 * mufu_per_s);
        let t_issue = (w.operations + w.integer_operations).max(0.0) / (32.0 * issue_per_s);
        let terms = [
            t_dram, t_l2, t_shared, t_tensor16, t_tensor8, t_tf32, t_mufu, t_issue,
        ];

        let programs = launch.programs.max(1) as f64;
        let resident = launch.resident.max(1);
        let slots = sms * (resident as f64);
        let waves = programs / slots;
        let tail = if waves > 0.0 {
            waves.ceil() / waves
        } else {
            1.0
        };
        let launch_bound = terms.iter().copied().fold(0.0f64, f64::max);
        lean_total += launch_bound * tail + kernel_gap_s;

        for i in 0..8 {
            term_sums[i] += terms[i];
        }
        max_waves = max_waves.max(waves);
        max_tail = max_tail.max(tail);

        total_flops += w.flops.max(0.0) + w.fp8_flops.max(0.0);
        total_fp8_flops += w.fp8_flops.max(0.0);
        total_device_bytes += w.device_bytes.max(0.0);
        total_exponentials += w.exponentials.max(0.0);
        total_reductions += w.global_reductions.max(0.0) + w.whole_reductions.max(0.0);
        if launch.live_regs.is_finite() && launch.live_regs > max_live_regs {
            max_live_regs = launch.live_regs;
        }
        if launch.warps.is_finite() && launch.warps > max_warps {
            max_warps = launch.warps;
        }
        max_resident = max_resident.max(resident);
        max_shared_cta = max_shared_cta.max(launch.shared_bytes_cta);
    }

    if !lean_total.is_finite() || lean_total <= 0.0 {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features produced non-positive lean bound".into(),
        ));
    }

    let bound = term_sums
        .iter()
        .copied()
        .fold(0.0f64, f64::max)
        .max(1e-30);
    let bytes_denom = total_device_bytes + 1.0;
    let balance = (fma16_per_s * 2.0) / dram_per_s;
    let threads = max_warps * 32.0;
    let resident_f = max_resident as f64;
    let clock_ratio = match sm_clock_mhz {
        Some(mhz) if mhz.is_finite() && mhz > 0.0 => (mhz * 1e6) / clock_hz,
        _ => 1.0,
    };
    let (log_rime_over_lean, rime_priced) = match rime_seconds {
        Some(rs) if rs.is_finite() && rs > 0.0 => ((rs / lean_total).ln(), 1.0),
        _ => (0.0, 0.0),
    };

    let features = [
        term_sums[0] / bound,
        term_sums[1] / bound,
        term_sums[2] / bound,
        term_sums[3] / bound,
        term_sums[4] / bound,
        term_sums[5] / bound,
        term_sums[6] / bound,
        term_sums[7] / bound,
        (((total_flops + 1.0) / bytes_denom) / balance).ln(),
        max_waves.max(1e-3).ln(),
        max_tail,
        (launches.len().max(1) as f64).ln(),
        (resident_f * threads) / threads_per_sm,
        if threads > 0.0 {
            (max_live_regs * threads * resident_f) / regs_per_sm
        } else {
            0.0
        },
        max_live_regs / 255.0,
        ((max_shared_cta as f64) * resident_f) / smem_per_sm,
        total_fp8_flops / (total_flops + 1.0),
        ((total_exponentials / (total_flops + 1.0)) * 1e3).ln_1p(),
        ((total_reductions / bytes_denom) * 1e3).ln_1p(),
        clock_ratio,
        log_rime_over_lean,
        rime_priced,
        lean_total.log10(),
    ];
    if features.iter().any(|v| !v.is_finite()) {
        return Err(BoundsError::InvalidModel(
            "extract_residual_features produced non-finite feature value".into(),
        ));
    }
    Ok((lean_total, features))
}

/// Convenience entry point resolving `sku` directly against pinned `nvgpu-lean` facts.
pub fn extract_residual_features(
    sku: &str,
    launches: &[LaunchFeatureInput],
    rime_seconds: Option<f64>,
    sm_clock_mhz: Option<f64>,
) -> Result<(f64, [f64; RESIDUAL_FEATURE_COUNT]), BoundsError> {
    let facts = pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.to_string()))?;
    extract_residual_features_from_facts(facts, launches, rime_seconds, sm_clock_mhz)
}

/// Hyperparameters for the pure-Rust Layer 2 bootstrap GBDT ensemble.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GbdtConfig {
    pub num_members: usize,
    pub max_trees: usize,
    pub learning_rate: f64,
    pub max_leaf_nodes: usize,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub l2_regularization: f64,
    pub max_bins: usize,
    pub min_cell_rows: u64,
    pub seed: u64,
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            num_members: 16,
            max_trees: 160,
            learning_rate: 0.05,
            max_leaf_nodes: 15,
            max_depth: 6,
            min_samples_leaf: 8,
            l2_regularization: 1.0,
            max_bins: 64,
            min_cell_rows: 8,
            seed: 0,
        }
    }
}

impl GbdtConfig {
    pub fn validate(&self) -> Result<(), BoundsError> {
        if self.num_members == 0
            || self.max_trees == 0
            || self.max_leaf_nodes < 2
            || self.max_depth == 0
            || self.min_samples_leaf == 0
            || !(2..=255).contains(&self.max_bins)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.learning_rate > 1.0
            || !self.l2_regularization.is_finite()
            || self.l2_regularization < 0.0
        {
            return Err(BoundsError::InvalidModel(
                "invalid GBDT hyperparameters".into(),
            ));
        }
        Ok(())
    }
}

/// Compact flat node inside a `RegressionTree`.
///
/// `left == 0` encodes a leaf whose prediction is `value`; internal nodes route
/// `features[feature as usize] <= value` to `left` and otherwise to `right`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeNode {
    pub feature: u16,
    pub left: u16,
    pub right: u16,
    pub value: f64,
}

/// One flat regression tree with zero pointer chasing.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionTree {
    pub nodes: Vec<TreeNode>,
}

impl RegressionTree {
    pub fn validate(&self, feature_dim: usize) -> Result<(), BoundsError> {
        if self.nodes.is_empty() {
            return Err(BoundsError::InvalidModel(
                "regression tree must have at least one root node".into(),
            ));
        }
        let n = self.nodes.len();
        for (idx, node) in self.nodes.iter().enumerate() {
            if !node.value.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "regression tree node {idx} has non-finite value"
                )));
            }
            if node.left == 0 {
                if node.right != 0 {
                    return Err(BoundsError::InvalidModel(format!(
                        "regression tree leaf {idx} has non-zero right child"
                    )));
                }
            } else {
                let l = usize::from(node.left);
                let r = usize::from(node.right);
                if usize::from(node.feature) >= feature_dim || l <= idx || r <= idx || l >= n || r >= n
                {
                    return Err(BoundsError::InvalidModel(format!(
                        "regression tree internal node {idx} has invalid feature/child indices"
                    )));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut idx = 0usize;
        loop {
            let node = self.nodes[idx];
            if node.left == 0 {
                return node.value;
            }
            idx = if features[usize::from(node.feature)] <= node.value {
                usize::from(node.left)
            } else {
                usize::from(node.right)
            };
        }
    }
}

/// One boosted ensemble member trained on a deterministic bootstrap resample.
#[derive(Debug, Clone, PartialEq)]
pub struct GbdtMember {
    pub base_score: f64,
    pub trees: Vec<RegressionTree>,
}

impl GbdtMember {
    pub fn validate(&self, feature_dim: usize) -> Result<(), BoundsError> {
        if !self.base_score.is_finite() {
            return Err(BoundsError::InvalidModel(
                "GBDT member base_score must be finite".into(),
            ));
        }
        for tree in &self.trees {
            tree.validate(feature_dim)?;
        }
        Ok(())
    }

    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut out = self.base_score;
        for tree in &self.trees {
            out += tree.predict(features);
        }
        out
    }
}

/// Bootstrap ensemble of pure-Rust L2-regularized histogram regression trees with out-of-bag
/// conformal spread calibration and strict target-range clipping.
#[derive(Debug, Clone, PartialEq)]
pub struct GbdtEnsemble {
    pub feature_dim: usize,
    pub oob_var: f64,
    pub min_target: f64,
    pub max_target: f64,
    pub members: Vec<GbdtMember>,
}

struct BinnedDataset {
    n: usize,
    dim: usize,
    /// Per-feature sorted split thresholds (length `<= max_bins - 1`).
    thresholds: Vec<Vec<f64>>,
    /// Row-major `n * dim` bin indices (`0..=thresholds[f].len()`).
    bins: Vec<u8>,
}

impl BinnedDataset {
    fn build(features: &[Vec<f64>], max_bins: usize) -> Self {
        let n = features.len();
        let dim = features[0].len();
        let mut thresholds = Vec::with_capacity(dim);
        let mut bins = vec![0u8; n * dim];
        let mut col = Vec::with_capacity(n);

        for f in 0..dim {
            col.clear();
            for row in features {
                col.push(row[f]);
            }
            col.sort_by(f64::total_cmp);
            col.dedup();
            let mut cuts = Vec::new();
            if col.len() >= 2 {
                if col.len() <= max_bins {
                    for pair in col.windows(2) {
                        cuts.push(0.5 * (pair[0] + pair[1]));
                    }
                } else {
                    for b in 1..max_bins {
                        let pos = (b * (col.len() - 1)) / max_bins;
                        let cut = 0.5 * (col[pos] + col[(pos + 1).min(col.len() - 1)]);
                        if cuts.last().is_none_or(|&prev| cut > prev) {
                            cuts.push(cut);
                        }
                    }
                }
            }
            for (r, row) in features.iter().enumerate() {
                let v = row[f];
                let bin = cuts.partition_point(|&t| v > t);
                bins[r * dim + f] = bin as u8;
            }
            thresholds.push(cuts);
        }
        Self {
            n,
            dim,
            thresholds,
            bins,
        }
    }
}

struct ActiveLeaf {
    node_idx: usize,
    depth: usize,
    rows: Vec<usize>,
    sum_g: f64,
    sum_h: f64,
    best_split: Option<(usize, usize, f64, f64)>,
}

struct BestSplit {
    leaf_pos: usize,
    feature: usize,
    bin: usize,
    threshold: f64,
    gain: f64,
}

fn find_best_split(
    data: &BinnedDataset,
    leaf: &ActiveLeaf,
    grads: &[f64],
    weights: &[u32],
    cfg: &GbdtConfig,
) -> Option<(usize, usize, f64, f64)> {
    if leaf.depth >= cfg.max_depth || leaf.rows.len() < 4 {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let parent_score = (leaf.sum_g * leaf.sum_g) / (leaf.sum_h + lambda);
    let min_h = cfg.min_samples_leaf as f64;
    let mut best: Option<(usize, usize, f64, f64)> = None;

    for f in 0..data.dim {
        let cuts = &data.thresholds[f];
        if cuts.is_empty() {
            continue;
        }
        let mut hist_g = [0.0f64; 256];
        let mut hist_h = [0.0f64; 256];
        let mut hist_u = [0usize; 256];
        for &r in &leaf.rows {
            let b = usize::from(data.bins[r * data.dim + f]);
            let w = f64::from(weights[r]);
            hist_g[b] += w * grads[r];
            hist_h[b] += w;
            hist_u[b] += 1;
        }
        let mut left_g = 0.0f64;
        let mut left_h = 0.0f64;
        let mut left_u = 0usize;
        let total_u = leaf.rows.len();
        for (b, &cut) in cuts.iter().enumerate() {
            left_g += hist_g[b];
            left_h += hist_h[b];
            left_u += hist_u[b];
            let right_h = leaf.sum_h - left_h;
            let right_u = total_u - left_u;
            if left_h < min_h || right_h < min_h || left_u < 2 || right_u < 2 {
                continue;
            }
            let right_g = leaf.sum_g - left_g;
            let gain = 0.5
                * ((left_g * left_g) / (left_h + lambda)
                    + (right_g * right_g) / (right_h + lambda)
                    - parent_score);
            if gain > 1e-12 && best.is_none_or(|(_, _, _, bg)| gain > bg) {
                best = Some((f, b, cut, gain));
            }
        }
    }
    best
}

fn fit_one_tree(
    data: &BinnedDataset,
    grads: &[f64],
    weights: &[u32],
    in_bag_rows: &[usize],
    cfg: &GbdtConfig,
) -> Option<RegressionTree> {
    let mut root_g = 0.0f64;
    let mut root_h = 0.0f64;
    for &r in in_bag_rows {
        let w = f64::from(weights[r]);
        root_g += w * grads[r];
        root_h += w;
    }
    if root_h <= 0.0 {
        return None;
    }
    let lambda = cfg.l2_regularization;
    let leaf_val = |g: f64, h: f64| -cfg.learning_rate * g / (h + lambda);

    let mut nodes = vec![TreeNode {
        feature: 0,
        left: 0,
        right: 0,
        value: leaf_val(root_g, root_h),
    }];
    let mut root_leaf = ActiveLeaf {
        node_idx: 0,
        depth: 0,
        rows: in_bag_rows.to_vec(),
        sum_g: root_g,
        sum_h: root_h,
        best_split: None,
    };
    root_leaf.best_split = find_best_split(data, &root_leaf, grads, weights, cfg);
    let mut leaves = vec![root_leaf];

    let mut did_split = false;
    while leaves.len() < cfg.max_leaf_nodes && nodes.len() + 2 <= usize::from(u16::MAX) {
        let mut best_all: Option<BestSplit> = None;
        for (pos, leaf) in leaves.iter().enumerate() {
            if let Some((feature, bin, threshold, gain)) = leaf.best_split
                && best_all.as_ref().is_none_or(|b| gain > b.gain)
            {
                best_all = Some(BestSplit {
                    leaf_pos: pos,
                    feature,
                    bin,
                    threshold,
                    gain,
                });
            }
        }
        let Some(split) = best_all else {
            break;
        };
        did_split = true;
        let leaf = leaves.swap_remove(split.leaf_pos);
        let mut left_rows = Vec::new();
        let mut right_rows = Vec::new();
        let mut lg = 0.0f64;
        let mut lh = 0.0f64;
        for r in leaf.rows {
            if usize::from(data.bins[r * data.dim + split.feature]) <= split.bin {
                let w = f64::from(weights[r]);
                lg += w * grads[r];
                lh += w;
                left_rows.push(r);
            } else {
                right_rows.push(r);
            }
        }
        let rg = leaf.sum_g - lg;
        let rh = leaf.sum_h - lh;
        let left_idx = nodes.len();
        let right_idx = left_idx + 1;
        nodes[leaf.node_idx] = TreeNode {
            feature: split.feature as u16,
            left: left_idx as u16,
            right: right_idx as u16,
            value: split.threshold,
        };
        nodes.push(TreeNode {
            feature: 0,
            left: 0,
            right: 0,
            value: leaf_val(lg, lh),
        });
        nodes.push(TreeNode {
            feature: 0,
            left: 0,
            right: 0,
            value: leaf_val(rg, rh),
        });
        let mut left_leaf = ActiveLeaf {
            node_idx: left_idx,
            depth: leaf.depth + 1,
            rows: left_rows,
            sum_g: lg,
            sum_h: lh,
            best_split: None,
        };
        left_leaf.best_split = find_best_split(data, &left_leaf, grads, weights, cfg);
        let mut right_leaf = ActiveLeaf {
            node_idx: right_idx,
            depth: leaf.depth + 1,
            rows: right_rows,
            sum_g: rg,
            sum_h: rh,
            best_split: None,
        };
        right_leaf.best_split = find_best_split(data, &right_leaf, grads, weights, cfg);
        leaves.push(left_leaf);
        leaves.push(right_leaf);
    }

    if !did_split {
        return None;
    }
    Some(RegressionTree { nodes })
}

fn sorted_abs_quantile(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut abs_vals: Vec<f64> = vals.iter().map(|v| v.abs()).collect();
    abs_vals.sort_by(f64::total_cmp);
    let pos = ((abs_vals.len() - 1) as f64 * q).clamp(0.0, (abs_vals.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    abs_vals[lo] * (1.0 - frac) + abs_vals[hi] * frac
}

impl GbdtEnsemble {
    /// Validates an explicit/deserialized `GbdtEnsemble`.
    pub fn from_parts(
        feature_dim: usize,
        oob_var: f64,
        min_target: f64,
        max_target: f64,
        members: Vec<GbdtMember>,
    ) -> Result<Self, BoundsError> {
        if feature_dim == 0
            || feature_dim > usize::from(u16::MAX)
            || !oob_var.is_finite()
            || oob_var < 0.0
            || !min_target.is_finite()
            || !max_target.is_finite()
            || min_target > max_target
            || members.is_empty()
        {
            return Err(BoundsError::InvalidModel(
                "invalid GbdtEnsemble parameters".into(),
            ));
        }
        for member in &members {
            member.validate(feature_dim)?;
        }
        Ok(Self {
            feature_dim,
            oob_var,
            min_target,
            max_target,
            members,
        })
    }

    /// Fits a deterministic bootstrap ensemble of L2-regularized histogram regression trees with
    /// split-conformal OOB spread calibration.
    pub fn fit(
        features: &[Vec<f64>],
        targets: &[f64],
        cfg: &GbdtConfig,
    ) -> Result<Self, BoundsError> {
        cfg.validate()?;
        if features.is_empty() || features.len() != targets.len() {
            return Err(BoundsError::InvalidModel(
                "GBDT fit requires non-empty aligned features and targets".into(),
            ));
        }
        let dim = features[0].len();
        if dim == 0 || dim > usize::from(u16::MAX) {
            return Err(BoundsError::InvalidModel(
                "GBDT feature dimension must be in 1..=65535".into(),
            ));
        }
        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for (idx, (row, &t)) in features.iter().zip(targets.iter()).enumerate() {
            if row.len() != dim || row.iter().any(|v| !v.is_finite()) || !t.is_finite() {
                return Err(BoundsError::InvalidModel(format!(
                    "GBDT row {idx} has mismatched feature length or non-finite value"
                )));
            }
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }

        let data = BinnedDataset::build(features, cfg.max_bins);
        let n = data.n;
        let mut members = Vec::with_capacity(cfg.num_members);
        let mut oob_residuals = Vec::new();
        let mut in_sample_residuals = Vec::new();

        for m in 0..cfg.num_members {
            let mut rng = SplitMix64::new(
                cfg.seed ^ (m as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut weights = vec![0u32; n];
            for _ in 0..n {
                let idx = (rng.next_u64() as usize) % n;
                weights[idx] += 1;
            }
            let in_bag: Vec<usize> = (0..n).filter(|&i| weights[i] > 0).collect();
            let mut sum_y = 0.0f64;
            let mut sum_w = 0.0f64;
            for &i in &in_bag {
                let w = f64::from(weights[i]);
                sum_y += w * targets[i];
                sum_w += w;
            }
            let base_score = if sum_w > 0.0 { sum_y / sum_w } else { 0.0 };
            let mut preds = vec![base_score; n];
            let mut grads = vec![0.0f64; n];
            let mut trees = Vec::new();

            for _ in 0..cfg.max_trees {
                for &i in &in_bag {
                    grads[i] = preds[i] - targets[i];
                }
                let Some(tree) = fit_one_tree(&data, &grads, &weights, &in_bag, cfg) else {
                    break;
                };
                for i in 0..n {
                    preds[i] += tree.predict(&features[i]);
                }
                trees.push(tree);
            }

            for i in 0..n {
                let resid = targets[i] - preds[i];
                if weights[i] == 0 {
                    oob_residuals.push(resid);
                } else {
                    in_sample_residuals.push(resid);
                }
            }
            members.push(GbdtMember { base_score, trees });
        }

        let spread_source = if oob_residuals.len() >= 2 {
            &oob_residuals
        } else {
            &in_sample_residuals
        };
        let raw_var = if spread_source.is_empty() {
            0.0
        } else {
            let mse = spread_source.iter().map(|&r| r * r).sum::<f64>()
                / (spread_source.len() as f64);
            mse.max(0.0)
        };
        let raw_sigma = raw_var.sqrt();
        let conformal_scale = if raw_sigma > 0.0 {
            let q80 = sorted_abs_quantile(spread_source, 0.80) / (1.281_551_565_544_600_4 * raw_sigma);
            let q95 = sorted_abs_quantile(spread_source, 0.95) / (1.959_963_984_540_054 * raw_sigma);
            1.0f64.max(q80).max(q95)
        } else {
            1.0
        };
        let oob_var = (raw_sigma * conformal_scale).powi(2);

        Self::from_parts(dim, oob_var, min_t, max_t, members)
    }

    /// Evaluates clipped ensemble mean and predictive log-variance `(mean, epistemic_var + oob_var)`.
    pub fn predict_mean_and_var(&self, features: &[f64]) -> Result<(f64, f64), BoundsError> {
        if features.len() != self.feature_dim || features.iter().any(|v| !v.is_finite()) {
            return Err(BoundsError::InvalidModel(format!(
                "expected {} finite features, got {}",
                self.feature_dim,
                features.len()
            )));
        }
        let lo = self.min_target - 0.5;
        let hi = self.max_target + 0.5;
        let mut preds = Vec::with_capacity(self.members.len());
        for member in &self.members {
            preds.push(member.predict(features).clamp(lo, hi));
        }
        let mean = preds.iter().sum::<f64>() / (preds.len() as f64);
        let epistemic_var = sample_variance(preds.iter().copied());
        Ok((mean, (epistemic_var + self.oob_var).max(0.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_extractor_produces_23_finite_dimensionless_features_on_all_pinned_skus() {
        let launch = LaunchFeatureInput {
            work: Work {
                flops: 1.0e12,
                fp8_flops: 2.0e11,
                device_bytes: 3.2e8,
                l2_bytes: 6.4e8,
                shared_bytes: 1.6e9,
                exponentials: 1.0e7,
                operations: 5.0e8,
                integer_operations: 2.0e8,
                global_reductions: 4.0e6,
                ..Work::default()
            },
            programs: 512,
            resident: 2,
            warps: 8.0,
            live_regs: 128.0,
            shared_bytes_cta: 65_536,
        };
        for sku in ["a100-40", "a100-80", "h100", "h200", "gh200", "b200", "b300"] {
            let (lean_s, feats) =
                extract_residual_features(sku, std::slice::from_ref(&launch), Some(1.2e-4), None)
                    .unwrap_or_else(|e| panic!("SKU {sku} failed feature extraction: {e}"));
            assert!(lean_s > 0.0 && lean_s.is_finite(), "SKU {sku} lean_s={lean_s}");
            assert_eq!(feats.len(), RESIDUAL_FEATURE_COUNT);
            assert!(feats.iter().all(|v| v.is_finite()));
            // Resource shares stay in [0, 1] with at least one binding share == 1.0.
            let max_share = feats[0..8].iter().copied().fold(0.0f64, f64::max);
            assert!((max_share - 1.0).abs() < 1e-12, "SKU {sku} max_share={max_share}");
            assert_eq!(feats[21], 1.0); // rime_priced == 1.0
        }
        // Verify exact NV.Bounds L2 slice rates (matching nvgpu-lean resources, not l2Partitions).
        for (sku, expected_l2_bps) in [
            ("a100-80", 4_060_800_000_000.0f64),
            ("h100", 7_612_800_000_000.0f64),
            ("gh200", 9_135_360_000_000.0f64),
            ("b200", 21_081_600_000_000.0f64),
            ("b300", 21_081_600_000_000.0f64),
        ] {
            let b = SkuBounds::for_sku(sku).unwrap();
            let l2_bps = b.l2.unwrap().capacity.aggregate_per_cycle_f64() * (b.clock_mhz as f64) * 1e6;
            assert!(
                (l2_bps - expected_l2_bps).abs() <= 1.0,
                "SKU {sku} L2 rate {l2_bps} != {expected_l2_bps}"
            );
        }
    }

    #[test]
    fn gbdt_recovers_nonlinear_residual_is_deterministic_and_clips_extrapolation() {
        let mut features = Vec::new();
        let mut targets = Vec::new();
        for i in 0..80 {
            let x0 = (i as f64) / 79.0; // e.g. regs_pressure in [0, 1]
            let x1 = ((i * 7) % 13) as f64 / 12.0; // e.g. wave tail proxy
            let mut row = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
            row[0] = x0;
            row[1] = x1;
            row[13] = x0;
            row[10] = 1.0 + 0.5 * x1;
            // Nonlinear regime jump when regs_pressure > 0.6 plus mild wave-tail slope.
            let y = if x0 > 0.6 { 0.35 + 0.12 * x1 } else { -0.15 + 0.05 * x1 };
            features.push(row);
            targets.push(y);
        }
        let cfg = GbdtConfig {
            num_members: 12,
            max_trees: 80,
            min_samples_leaf: 4,
            ..GbdtConfig::default()
        };
        let ens1 = GbdtEnsemble::fit(&features, &targets, &cfg).unwrap();
        let ens2 = GbdtEnsemble::fit(&features, &targets, &cfg).unwrap();
        assert_eq!(ens1, ens2);

        let mut low = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        low[0] = 0.2;
        low[13] = 0.2;
        let mut high = vec![0.0f64; RESIDUAL_FEATURE_COUNT];
        high[0] = 0.9;
        high[1] = 0.8;
        high[13] = 0.9;
        high[10] = 1.4;
        let (low_mu, low_var) = ens1.predict_mean_and_var(&low).unwrap();
        let (high_mu, high_var) = ens1.predict_mean_and_var(&high).unwrap();
        assert!(high_mu > low_mu + 0.35, "expected regime separation: low={low_mu}, high={high_mu}");
        assert!(low_var >= 0.0 && high_var >= 0.0);

        // Extreme out-of-range covariate cannot blow up outside [min_target - 0.5, max_target + 0.5].
        let extreme = vec![1.0e6f64; RESIDUAL_FEATURE_COUNT];
        let (ext_mu, _) = ens1.predict_mean_and_var(&extreme).unwrap();
        assert!(ext_mu >= ens1.min_target - 0.5 && ext_mu <= ens1.max_target + 0.5);
    }
}
