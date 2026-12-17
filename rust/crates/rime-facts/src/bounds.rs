//! Unified exact roofline/chain lower-bound algebra (aligned with `nvgpu-lean` `NV.Bounds`) and
//! regularized probabilistic residual calibration (`(mu_seconds, sigma_seconds)`).
//!
//! All hardware capacities and pipe intervals are derived directly from `NvgpuLeanFacts` without
//! duplicating SKU constants. Rational rate arithmetic uses exact `u128` GCD reduction so
//! `ExactRate::per_second` preserves `units * (clock_mhz * 1_000_000) == units_per_sec * cycles`.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::catalog::pinned_facts_for;
use crate::nvgpu_lean::NvgpuLeanFacts;
use crate::FactsError;

/// Error returned by exact roofline/chain bounds or residual calibration.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BoundsError {
    #[error(transparent)]
    Facts(#[from] FactsError),
    #[error("invalid bounds or residual model: {0}")]
    InvalidModel(String),
}

/// Exact ceiling division `ceil(a / b)` without overflow on `a + b - 1`.
#[inline]
pub const fn cdiv(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 {
        0
    } else {
        (a - 1) / b + 1
    }
}

/// Exact greatest common divisor over `u128`.
#[inline]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact rational throughput rate: `units` served per `cycles` SM cycles (`NV.Core.Rate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExactRate {
    pub units: u128,
    pub cycles: u128,
}

impl ExactRate {
    /// Constructs a reduced rational rate, rejecting zero cycle denominators.
    pub fn new(units: u128, cycles: u128) -> Result<Self, FactsError> {
        if cycles == 0 {
            return Err(FactsError::InvalidRate { rate: "cycles" });
        }
        if units == 0 {
            return Ok(Self {
                units: 0,
                cycles: 1,
            });
        }
        let g = gcd_u128(units, cycles);
        Ok(Self {
            units: units / g,
            cycles: cycles / g,
        })
    }

    /// Converts `units` per cycle at `ref_mhz` into an exact rate per SM cycle at `clock_mhz`
    /// (`NV.Core.Rate.atClock`).
    pub fn at_clock(units: u128, ref_mhz: u128, clock_mhz: u128) -> Result<Self, FactsError> {
        if clock_mhz == 0 {
            return Err(FactsError::InvalidRate { rate: "clock_mhz" });
        }
        let num = units
            .checked_mul(ref_mhz)
            .ok_or(FactsError::UnrepresentableRate { rate: "at_clock" })?;
        Self::new(num, clock_mhz)
    }

    /// Converts a per-second rate and SM clock (MHz) into an exact reduced per-cycle rate
    /// (`NV.Core.Rate.perSecond`). Preserves `rate.units * (clock_mhz * 1_000_000) == units_per_sec * rate.cycles`.
    pub fn per_second(units_per_sec: u128, clock_mhz: u128) -> Result<Self, FactsError> {
        if clock_mhz == 0 {
            return Err(FactsError::InvalidRate { rate: "clock_mhz" });
        }
        let denom = clock_mhz
            .checked_mul(1_000_000)
            .ok_or(FactsError::UnrepresentableRate { rate: "clock_hz" })?;
        Self::new(units_per_sec, denom)
    }

    /// Floating-point units served per SM cycle.
    pub fn per_cycle_f64(self) -> f64 {
        self.units as f64 / self.cycles as f64
    }
}

/// `instances` parallel copies of a resource, each serving at `rate` (`NV.Bounds.Capacity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Capacity {
    pub instances: u128,
    pub rate: ExactRate,
}

impl Capacity {
    /// Fewest SM cycles required to move `work` units (`NV.Bounds.Capacity.minCycles`).
    pub fn min_cycles(self, work: u128) -> Result<u128, FactsError> {
        if work == 0 {
            return Ok(0);
        }
        let denom = self
            .instances
            .checked_mul(self.rate.units)
            .filter(|&d| d > 0)
            .ok_or(FactsError::InvalidRate { rate: "capacity" })?;
        let num = work
            .checked_mul(self.rate.cycles)
            .ok_or(FactsError::UnrepresentableRate { rate: "work" })?;
        Ok(cdiv(num, denom))
    }

    /// Aggregate floating-point units per SM cycle across all `instances`.
    pub fn aggregate_per_cycle_f64(self) -> f64 {
        self.instances as f64 * self.rate.per_cycle_f64()
    }
}

/// Fewest SM cycles for `instances` pipe copies of interval `interval` to issue `count` requests
/// (`NV.Bounds.pipeCycles`).
pub fn pipe_cycles(instances: u128, interval: u128, count: u128) -> Result<u128, FactsError> {
    if count == 0 {
        return Ok(0);
    }
    if instances == 0 || interval == 0 {
        return Err(FactsError::InvalidRate { rate: "pipe" });
    }
    let per_copy = cdiv(count, instances);
    (per_copy - 1)
        .checked_mul(interval)
        .and_then(|v| v.checked_add(1))
        .ok_or(FactsError::UnrepresentableRate { rate: "pipe" })
}

/// Named rated hardware resource (`NV.Bounds.Resource`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatedResource {
    pub name: String,
    pub unit: String,
    pub capacity: Capacity,
}

/// Named pipe-like hardware resource (`NV.Bounds.PipeResource`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeResource {
    pub name: String,
    pub unit: String,
    pub instances: u128,
    pub interval: u128,
}

impl PipeResource {
    pub fn min_cycles(&self, count: u128) -> Result<u128, FactsError> {
        pipe_cycles(self.instances, self.interval, count)
    }
}

/// One instruction node in a fixed straight-line dependence/resource stream (`NV.Bounds.Node`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamNode {
    /// Predecessor instruction indices with minimum issue-to-issue latency in cycles.
    pub preds: Vec<(usize, u128)>,
    /// Cycles from this instruction's issue until its result/effect is complete.
    pub done: u128,
    /// `(resource_id, hold_cycles)` entries held by this instruction.
    pub uses: Vec<(u32, u128)>,
}

/// Fixed instruction stream (`NV.Bounds.Stream`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Stream {
    pub nodes: Vec<StreamNode>,
}

impl Stream {
    /// Earliest cycle each instruction can issue respecting predecessor edges (`NV.Bounds.Stream.depths`).
    pub fn depths(&self) -> Vec<u128> {
        let mut d: Vec<u128> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut earliest = 0u128;
            for &(pred_idx, lat) in &node.preds {
                if pred_idx < d.len() {
                    earliest = earliest.max(d[pred_idx].saturating_add(lat));
                }
            }
            d.push(earliest);
        }
        d
    }

    /// Critical-path completion cycle following dependences alone (`NV.Bounds.Stream.critical`).
    pub fn critical(&self) -> u128 {
        let d = self.depths();
        self.nodes
            .iter()
            .enumerate()
            .fold(0u128, |best, (j, node)| {
                best.max(d[j].saturating_add(node.done))
            })
    }

    /// Total cycles of work the stream places on `resource_id` (`NV.Bounds.Stream.load`).
    pub fn load(&self, resource_id: u32) -> u128 {
        self.nodes.iter().fold(0u128, |acc, node| {
            let node_cost = node
                .uses
                .iter()
                .filter(|&&(r, _)| r == resource_id)
                .fold(0u128, |s, &(_, c)| s.saturating_add(c));
            acc.saturating_add(node_cost)
        })
    }

    /// Lower bound over any valid schedule respecting dependences and chained service of `resources`
    /// (`NV.Bounds.Stream.bound`).
    pub fn bound(&self, resources: &[u32]) -> u128 {
        let max_load = resources
            .iter()
            .fold(0u128, |best, &r| best.max(self.load(r)));
        self.critical().max(max_load)
    }
}

/// Composable lower-bound demand algebra (`NV.Bounds.Demand`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    Rate(Capacity, u128),
    Pipe {
        instances: u128,
        interval: u128,
        count: u128,
    },
    Stream {
        stream: Stream,
        resources: Vec<u32>,
    },
    Chain(Vec<u128>),
    Seq(Box<Demand>, Box<Demand>),
    Both(Box<Demand>, Box<Demand>),
}

impl Demand {
    /// Exact cycle lower bound (`NV.Bounds.Demand.cycles`).
    pub fn cycles(&self) -> Result<u128, FactsError> {
        match self {
            Self::Rate(cap, work) => cap.min_cycles(*work),
            Self::Pipe {
                instances,
                interval,
                count,
            } => pipe_cycles(*instances, *interval, *count),
            Self::Stream { stream, resources } => Ok(stream.bound(resources)),
            Self::Chain(lats) => Ok(lats.iter().copied().fold(0u128, u128::saturating_add)),
            Self::Seq(a, b) => Ok(a.cycles()?.saturating_add(b.cycles()?)),
            Self::Both(a, b) => Ok(a.cycles()?.max(b.cycles()?)),
        }
    }
}

/// One named resource term inside a `Bound` (`NV.Bounds.Term`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundTerm {
    pub resource: String,
    pub unit: String,
    pub demand: Demand,
}

/// Multi-resource roofline/chain lower bound (`NV.Bounds.Bound`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bound {
    pub spec: String,
    pub gpu: String,
    pub terms: Vec<BoundTerm>,
}

impl Bound {
    /// Largest lower bound across all terms (`NV.Bounds.Bound.cycles`).
    pub fn cycles(&self) -> Result<u128, FactsError> {
        let mut best = 0u128;
        for term in &self.terms {
            best = best.max(term.demand.cycles()?);
        }
        Ok(best)
    }

    /// Binding resource term and its cycle bound (`NV.Bounds.Bound.binding`).
    pub fn binding(&self) -> Result<Option<(&BoundTerm, u128)>, FactsError> {
        let mut best: Option<(&BoundTerm, u128)> = None;
        for term in &self.terms {
            let cyc = term.demand.cycles()?;
            if best.is_none_or(|(_, prev)| cyc > prev) {
                best = Some((term, cyc));
            }
        }
        Ok(best)
    }
}

/// Workload counts fed into `SkuBounds::roofline_bound`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorkloadDemands {
    pub dram_bytes: u128,
    pub l1_bytes: u128,
    pub sm_in_bytes: u128,
    pub tma_bytes: u128,
    pub macs_16: u128,
    pub macs_tf32: u128,
    pub macs_8: u128,
    pub macs_f64: u128,
    pub issued_warps: u128,
    pub pipe_warps: BTreeMap<String, u128>,
    pub chain_latencies: Vec<u128>,
}

/// Exact hardware resource capacities and execution pipes derived directly from `NvgpuLeanFacts`
/// (`NV.Bounds.Part`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkuBounds {
    pub sku: String,
    pub sms: u32,
    pub smsps: u32,
    pub clock_mhz: u64,
    pub dram: Option<RatedResource>,
    pub dram_stream: Option<RatedResource>,
    pub l1: Option<RatedResource>,
    pub sm_in: Option<RatedResource>,
    pub tma_issue: Option<RatedResource>,
    pub tensor_macs_16: Option<RatedResource>,
    pub tensor_macs_tf32: Option<RatedResource>,
    pub tensor_macs_8: Option<RatedResource>,
    pub tensor_macs_f64: Option<RatedResource>,
    pub issue: PipeResource,
    pub pipes: BTreeMap<String, PipeResource>,
}

fn round_positive_u128(v: Option<f64>) -> Option<u128> {
    v.filter(|x| x.is_finite() && *x > 0.0)
        .map(|x| x.round() as u128)
        .filter(|&x| x > 0)
}

fn positive_i64_u128(v: Option<i64>) -> Option<u128> {
    v.filter(|&x| x > 0).map(|x| x as u128)
}

impl SkuBounds {
    /// Constructs exact `NV.Bounds` capacities directly from parsed `nvgpu-lean` facts.
    pub fn from_facts(facts: &NvgpuLeanFacts) -> Result<Self, BoundsError> {
        let sms = facts
            .sms
            .map(std::num::NonZeroU32::get)
            .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing sms", facts.part)))?;
        let smsps = facts
            .smsps
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing smsps", facts.part)))?;
        let clock_mhz = facts
            .clock_mhz
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.round() as u64)
            .filter(|&v| v > 0)
            .ok_or_else(|| BoundsError::InvalidModel(format!("facts for {:?} missing clockMHz", facts.part)))?;

        let clock_u = u128::from(clock_mhz);
        let sms_u = u128::from(sms);
        let subpartitions = sms_u * u128::from(smsps);

        let dram = round_positive_u128(facts.dram_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "DRAM".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: 1,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let dram_stream = round_positive_u128(facts.dram_stream_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "DRAM stream".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: 1,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let l1 = positive_i64_u128(facts.l1_bytes_per_cycle).map(|bpc| RatedResource {
            name: "L1/shared data".into(),
            unit: "bytes".into(),
            capacity: Capacity {
                instances: sms_u,
                rate: ExactRate {
                    units: bpc,
                    cycles: 1,
                },
            },
        });

        let sm_in = positive_i64_u128(facts.xbar_bytes_per_cycle).map(|bpc| RatedResource {
            name: "SM inbound (crossbar)".into(),
            unit: "bytes".into(),
            capacity: Capacity {
                instances: sms_u,
                rate: ExactRate {
                    units: bpc,
                    cycles: 1,
                },
            },
        });

        let tma_issue = round_positive_u128(facts.tma_issue_bytes_per_sec)
            .map(|bps| {
                Ok::<_, FactsError>(RatedResource {
                    name: "TMA issue".into(),
                    unit: "bytes".into(),
                    capacity: Capacity {
                        instances: sms_u,
                        rate: ExactRate::per_second(bps, clock_u)?,
                    },
                })
            })
            .transpose()?;

        let mac_res = |label: &str, fma_per_sm: Option<i64>| -> Option<RatedResource> {
            positive_i64_u128(fma_per_sm).map(|fma| RatedResource {
                name: format!("tensor MACs ({label})"),
                unit: "multiply-adds".into(),
                capacity: Capacity {
                    instances: sms_u,
                    rate: ExactRate {
                        units: fma,
                        cycles: 1,
                    },
                },
            })
        };

        let issue = PipeResource {
            name: "issue".into(),
            unit: "warp instructions".into(),
            instances: subpartitions,
            interval: 1,
        };

        let pipes = facts
            .pipes
            .iter()
            .map(|(opcode, spec)| {
                (
                    opcode.clone(),
                    PipeResource {
                        name: format!("{opcode} pipe"),
                        unit: format!("{opcode} warp instructions"),
                        instances: subpartitions,
                        interval: u128::from(spec.interval),
                    },
                )
            })
            .collect();

        Ok(Self {
            sku: facts.part.clone(),
            sms,
            smsps,
            clock_mhz,
            dram,
            dram_stream,
            l1,
            sm_in,
            tma_issue,
            tensor_macs_16: mac_res("16bit", facts.tensor_fma_per_cycle_16),
            tensor_macs_tf32: mac_res("tf32", facts.tensor_fma_per_cycle_tf32),
            tensor_macs_8: mac_res("8bit", facts.tensor_fma_per_cycle_8),
            tensor_macs_f64: mac_res("f64", facts.tensor_fma_per_cycle_f64),
            issue,
            pipes,
        })
    }

    /// Loads exact bounds directly from the pinned `nvgpu-lean` SKU facts bundle.
    pub fn for_sku(sku: &str) -> Result<Self, BoundsError> {
        let facts =
            pinned_facts_for(sku).ok_or_else(|| FactsError::UnknownTarget(sku.to_string()))?;
        Self::from_facts(facts)
    }

    /// Converts SM cycles to seconds at the SKU's clock frequency.
    pub fn cycles_to_seconds(&self, cycles: u128) -> f64 {
        cycles as f64 / (self.clock_mhz as f64 * 1e6)
    }

    /// Evaluates a workload's multi-resource lower bound (`Bound`).
    pub fn roofline_bound(&self, spec: &str, workload: &WorkloadDemands) -> Result<Bound, BoundsError> {
        let mut terms = Vec::new();
        let mut push_rated = |res: Option<&RatedResource>, work: u128, label: &str| -> Result<(), BoundsError> {
            if work == 0 {
                return Ok(());
            }
            let r = res.ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} has no {label} resource", self.sku))
            })?;
            terms.push(BoundTerm {
                resource: r.name.clone(),
                unit: r.unit.clone(),
                demand: Demand::Rate(r.capacity, work),
            });
            Ok(())
        };

        push_rated(self.dram.as_ref(), workload.dram_bytes, "DRAM")?;
        push_rated(self.l1.as_ref(), workload.l1_bytes, "L1/shared")?;
        push_rated(self.sm_in.as_ref(), workload.sm_in_bytes, "SM inbound")?;
        push_rated(self.tma_issue.as_ref(), workload.tma_bytes, "TMA issue")?;
        push_rated(self.tensor_macs_16.as_ref(), workload.macs_16, "16-bit tensor")?;
        push_rated(self.tensor_macs_tf32.as_ref(), workload.macs_tf32, "TF32 tensor")?;
        push_rated(self.tensor_macs_8.as_ref(), workload.macs_8, "FP8 tensor")?;
        push_rated(self.tensor_macs_f64.as_ref(), workload.macs_f64, "FP64 tensor")?;

        if workload.issued_warps > 0 {
            terms.push(BoundTerm {
                resource: self.issue.name.clone(),
                unit: self.issue.unit.clone(),
                demand: Demand::Pipe {
                    instances: self.issue.instances,
                    interval: self.issue.interval,
                    count: workload.issued_warps,
                },
            });
        }
        for (op, &count) in &workload.pipe_warps {
            if count == 0 {
                continue;
            }
            let pipe = self.pipes.get(op).ok_or_else(|| {
                BoundsError::InvalidModel(format!("SKU {:?} has no pipe fact for opcode {op:?}", self.sku))
            })?;
            terms.push(BoundTerm {
                resource: pipe.name.clone(),
                unit: pipe.unit.clone(),
                demand: Demand::Pipe {
                    instances: pipe.instances,
                    interval: pipe.interval,
                    count,
                },
            });
        }
        if !workload.chain_latencies.is_empty() {
            terms.push(BoundTerm {
                resource: "dependent-latency chain".into(),
                unit: "cycles".into(),
                demand: Demand::Chain(workload.chain_latencies.clone()),
            });
        }

        Ok(Bound {
            spec: spec.to_string(),
            gpu: self.sku.clone(),
            terms,
        })
    }
}

/// Probabilistic runtime estimate combining physics lower/roofline time with a regularized
/// log-space residual distribution `log(t) ~ N(log_mu, log_sigma^2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualEstimate {
    pub physics_seconds: f64,
    pub mu_seconds: f64,
    pub sigma_seconds: f64,
    pub log_mu: f64,
    pub log_sigma: f64,
}

/// One labeled timing observation used to fit `ResidualCalibrator::fit_ridge`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualSample {
    pub physics_seconds: f64,
    pub observed_seconds: f64,
    pub features: Vec<f64>,
}

/// Regularized Bayesian linear log-residual calibrator hosting `(mu_seconds, sigma_seconds)` over
/// physics-derived runtime estimates.
///
/// With zero features and zero variance (`ResidualCalibrator::pure_physics`), `predict` reduces
/// identically to exact physics (`mu_seconds == physics_seconds`, `sigma_seconds == 0.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualCalibrator {
    pub feature_means: Vec<f64>,
    pub feature_scales: Vec<f64>,
    pub bias: f64,
    pub weights: Vec<f64>,
    pub noise_var: f64,
    /// Flattened `(d + 1) x (d + 1)` posterior parameter covariance `sigma^2 (X^T X + Lambda)^{-1}`
    /// in standardized `[1, z_0, ..., z_{d-1}]` coordinates.
    pub posterior_cov: Vec<f64>,
}

fn invert_spd_or_pivoted(mut a: Vec<f64>, n: usize) -> Result<Vec<f64>, BoundsError> {
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-15 {
            return Err(BoundsError::InvalidModel(
                "singular normal equations while fitting residual calibrator".into(),
            ));
        }
        if pivot_row != col {
            for k in 0..n {
                a.swap(col * n + k, pivot_row * n + k);
                inv.swap(col * n + k, pivot_row * n + k);
            }
        }
        let diag = a[col * n + col];
        for k in 0..n {
            a[col * n + k] /= diag;
            inv[col * n + k] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r * n + col];
            if factor == 0.0 {
                continue;
            }
            for k in 0..n {
                a[r * n + k] -= factor * a[col * n + k];
                inv[r * n + k] -= factor * inv[col * n + k];
            }
        }
    }
    Ok(inv)
}

impl ResidualCalibrator {
    /// Zero-residual pure-physics baseline (`mu == physics_seconds`, `sigma == 0.0`).
    pub fn pure_physics() -> Self {
        Self {
            feature_means: Vec::new(),
            feature_scales: Vec::new(),
            bias: 0.0,
            weights: Vec::new(),
            noise_var: 0.0,
            posterior_cov: vec![0.0],
        }
    }

    /// Constructs a validated calibrator from explicit fitted parameters.
    pub fn from_params(
        feature_means: Vec<f64>,
        feature_scales: Vec<f64>,
        bias: f64,
        weights: Vec<f64>,
        noise_var: f64,
        posterior_cov: Vec<f64>,
    ) -> Result<Self, BoundsError> {
        let d = weights.len();
        if feature_means.len() != d || feature_scales.len() != d {
            return Err(BoundsError::InvalidModel(format!(
                "feature normalization lengths ({}, {}) must match weights length {d}",
                feature_means.len(),
                feature_scales.len()
            )));
        }
        let dim = d + 1;
        if posterior_cov.len() != dim * dim {
            return Err(BoundsError::InvalidModel(format!(
                "posterior_cov length {} must equal {}x{}",
                posterior_cov.len(),
                dim,
                dim
            )));
        }
        if !bias.is_finite()
            || !noise_var.is_finite()
            || noise_var < 0.0
            || feature_means.iter().any(|v| !v.is_finite())
            || feature_scales.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || weights.iter().any(|v| !v.is_finite())
            || posterior_cov.iter().any(|v| !v.is_finite())
        {
            return Err(BoundsError::InvalidModel(
                "residual calibrator parameters must be finite with positive scales and non-negative variance".into(),
            ));
        }
        Ok(Self {
            feature_means,
            feature_scales,
            bias,
            weights,
            noise_var,
            posterior_cov,
        })
    }

    /// Fits an L2-regularized (ridge) Bayesian log-residual model on observed timings.
    ///
    /// Regularizes feature weights with `ridge_lambda > 0` (leaving the intercept unpenalized),
    /// computes exact effective degrees of freedom `tr(H)`, unbiased residual variance `noise_var`,
    /// and posterior covariance `noise_var * (X^T X + Lambda)^{-1}` so predictive `sigma_seconds`
    /// widens automatically on out-of-distribution shapes.
    pub fn fit_ridge(samples: &[ResidualSample], ridge_lambda: f64) -> Result<Self, BoundsError> {
        if samples.is_empty() {
            return Err(BoundsError::InvalidModel(
                "residual calibration requires at least one sample".into(),
            ));
        }
        if !ridge_lambda.is_finite() || ridge_lambda <= 0.0 {
            return Err(BoundsError::InvalidModel(
                "ridge_lambda must be strictly positive and finite".into(),
            ));
        }
        let d = samples[0].features.len();
        let n = samples.len();
        let mut residuals = Vec::with_capacity(n);
        for (idx, s) in samples.iter().enumerate() {
            if s.features.len() != d {
                return Err(BoundsError::InvalidModel(format!(
                    "sample {idx} has {} features, expected {d}",
                    s.features.len()
                )));
            }
            if !s.physics_seconds.is_finite()
                || s.physics_seconds <= 0.0
                || !s.observed_seconds.is_finite()
                || s.observed_seconds <= 0.0
                || s.features.iter().any(|v| !v.is_finite())
            {
                return Err(BoundsError::InvalidModel(format!(
                    "sample {idx} must have positive finite timings and finite features"
                )));
            }
            residuals.push((s.observed_seconds / s.physics_seconds).ln());
        }

        let mut feature_means = vec![0.0; d];
        for s in samples {
            for (j, &f) in s.features.iter().enumerate() {
                feature_means[j] += f;
            }
        }
        for m in &mut feature_means {
            *m /= n as f64;
        }
        let mut feature_scales = vec![0.0; d];
        for s in samples {
            for (j, &f) in s.features.iter().enumerate() {
                let diff = f - feature_means[j];
                feature_scales[j] += diff * diff;
            }
        }
        for sc in &mut feature_scales {
            let sd = (*sc / n as f64).sqrt();
            *sc = if sd > 1e-12 { sd } else { 1.0 };
        }

        let dim = d + 1;
        let mut xtx = vec![0.0; dim * dim];
        let mut xtr = vec![0.0; dim];
        let mut z_row = vec![0.0; dim];
        for (i, s) in samples.iter().enumerate() {
            z_row[0] = 1.0;
            for j in 0..d {
                z_row[j + 1] = (s.features[j] - feature_means[j]) / feature_scales[j];
            }
            let r = residuals[i];
            for a in 0..dim {
                xtr[a] += z_row[a] * r;
                for b in 0..dim {
                    xtx[a * dim + b] += z_row[a] * z_row[b];
                }
            }
        }
        // Ridge penalty on non-intercept weights; tiny numerical floor on intercept only when n == 0 (unreachable).
        let mut reg = xtx.clone();
        for j in 1..dim {
            reg[j * dim + j] += ridge_lambda;
        }
        let reg_inv = invert_spd_or_pivoted(reg, dim)?;
        let mut beta = vec![0.0; dim];
        for a in 0..dim {
            let mut sum = 0.0;
            for b in 0..dim {
                sum += reg_inv[a * dim + b] * xtr[b];
            }
            beta[a] = sum;
        }

        let mut rss = 0.0;
        for (i, s) in samples.iter().enumerate() {
            let mut pred = beta[0];
            for j in 0..d {
                let z = (s.features[j] - feature_means[j]) / feature_scales[j];
                pred += beta[j + 1] * z;
            }
            let err = residuals[i] - pred;
            rss += err * err;
        }
        // Effective degrees of freedom tr((X^T X + Lambda)^{-1} X^T X).
        let mut df = 0.0;
        for a in 0..dim {
            for b in 0..dim {
                df += reg_inv[a * dim + b] * xtx[b * dim + a];
            }
        }
        let denom = (n as f64 - df).max(1.0);
        let noise_var = (rss / denom).max(0.0);
        let posterior_cov = reg_inv.into_iter().map(|v| v * noise_var).collect();

        Self::from_params(
            feature_means,
            feature_scales,
            beta[0],
            beta[1..].to_vec(),
            noise_var,
            posterior_cov,
        )
    }

    pub fn feature_dim(&self) -> usize {
        self.weights.len()
    }

    /// Evaluates calibrated `(mu_seconds, sigma_seconds)` for a physics runtime estimate and
    /// feature vector.
    pub fn predict(&self, physics_seconds: f64, features: &[f64]) -> Result<ResidualEstimate, BoundsError> {
        if !physics_seconds.is_finite() || physics_seconds <= 0.0 {
            return Err(BoundsError::InvalidModel(
                "physics_seconds must be strictly positive and finite".into(),
            ));
        }
        let d = self.weights.len();
        if features.len() != d {
            return Err(BoundsError::InvalidModel(format!(
                "expected {d} residual features, got {}",
                features.len()
            )));
        }
        if features.iter().any(|v| !v.is_finite()) {
            return Err(BoundsError::InvalidModel(
                "residual features must be finite".into(),
            ));
        }
        let dim = d + 1;
        let mut z = Vec::with_capacity(dim);
        z.push(1.0);
        let mut delta = self.bias;
        for j in 0..d {
            let zj = (features[j] - self.feature_means[j]) / self.feature_scales[j];
            z.push(zj);
            delta += self.weights[j] * zj;
        }
        let mut leverage = 0.0;
        for a in 0..dim {
            let mut row_dot = 0.0;
            for b in 0..dim {
                row_dot += self.posterior_cov[a * dim + b] * z[b];
            }
            leverage += z[a] * row_dot;
        }
        let pred_var = (self.noise_var + leverage.max(0.0)).max(0.0);
        let log_sigma = pred_var.sqrt();
        let log_mu = physics_seconds.ln() + delta;
        let mu_seconds = physics_seconds * (delta + 0.5 * pred_var).exp();
        let sigma_seconds = if pred_var == 0.0 {
            0.0
        } else {
            mu_seconds * pred_var.exp_m1().sqrt()
        };
        Ok(ResidualEstimate {
            physics_seconds,
            mu_seconds,
            sigma_seconds,
            log_mu,
            log_sigma,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_rate_per_second_satisfies_lean_per_second_exact_identity() {
        for &(bps, clock_mhz) in &[
            (7_672_000_000_000u128, 2032u128),
            (3_350_000_000_000u128, 1980u128),
            (1_555_000_000_000u128, 1410u128),
            (259_600_000_000u128, 2032u128),
        ] {
            let rate = ExactRate::per_second(bps, clock_mhz).unwrap();
            assert_eq!(rate.units * (clock_mhz * 1_000_000), bps * rate.cycles);
            assert_eq!(gcd_u128(rate.units, rate.cycles), 1);
        }
    }

    #[test]
    fn b300_bounds_match_measured_rates_and_stream_chain_laws() {
        let b300 = SkuBounds::for_sku("b300").unwrap();
        assert_eq!(b300.sms, 148);
        assert_eq!(b300.smsps, 4);
        assert_eq!(b300.clock_mhz, 2032);
        assert_eq!(b300.pipes.get("MUFU.EX2").map(|p| p.interval), Some(4));
        assert_eq!(b300.pipes.get("MUFU").map(|p| p.interval), Some(8));
        assert_eq!(b300.issue.instances, 148 * 4);

        // Pipe bound: 593 requests across 592 subpartitions with interval 4 -> 2 waves -> (2-1)*4+1 = 5 cycles.
        assert_eq!(pipe_cycles(592, 4, 0).unwrap(), 0);
        assert_eq!(pipe_cycles(592, 4, 592).unwrap(), 1);
        assert_eq!(pipe_cycles(592, 4, 593).unwrap(), 5);

        // Stream bound: max(critical path, busiest resource load).
        let stream = Stream {
            nodes: vec![
                StreamNode {
                    preds: vec![],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
                StreamNode {
                    preds: vec![(0, 14)],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
                StreamNode {
                    preds: vec![(0, 4)],
                    done: 4,
                    uses: vec![(0, 1), (1, 4)],
                },
            ],
        };
        assert_eq!(stream.depths(), vec![0, 14, 4]);
        assert_eq!(stream.critical(), 18);
        assert_eq!(stream.load(1), 12);
        assert_eq!(stream.bound(&[0, 1]), 18);

        let workload = WorkloadDemands {
            dram_bytes: 16 * 1024 * 1024,
            macs_16: 64 * 1024 * 1024,
            pipe_warps: BTreeMap::from([("MUFU.EX2".into(), 100_000)]),
            chain_latencies: vec![63, 332],
            ..WorkloadDemands::default()
        };
        let bound = b300.roofline_bound("softmax-tile", &workload).unwrap();
        let (binding, cycles) = bound.binding().unwrap().unwrap();
        assert_eq!(binding.resource, "DRAM");
        assert_eq!(cycles, bound.cycles().unwrap());
        let secs = b300.cycles_to_seconds(cycles);
        // 16 MiB / 7.672 TB/s ~= 2.187 us
        let expected_secs = (16.0 * 1024.0 * 1024.0) / 7.672e12;
        assert!((secs - expected_secs).abs() / expected_secs < 1e-3);
    }

    #[test]
    fn residual_calibrator_matches_pure_physics_and_widens_ood_sigma() {
        let pure = ResidualCalibrator::pure_physics();
        let est = pure.predict(2.5e-6, &[]).unwrap();
        assert_eq!(est.mu_seconds, 2.5e-6);
        assert_eq!(est.sigma_seconds, 0.0);

        // Fit on synthetic kernels with ~10% positive overhead + mild feature slope.
        let samples = vec![
            ResidualSample {
                physics_seconds: 1.0e-5,
                observed_seconds: 1.08e-5,
                features: vec![0.0],
            },
            ResidualSample {
                physics_seconds: 2.0e-5,
                observed_seconds: 2.26e-5,
                features: vec![1.0],
            },
            ResidualSample {
                physics_seconds: 4.0e-5,
                observed_seconds: 4.72e-5,
                features: vec![2.0],
            },
            ResidualSample {
                physics_seconds: 8.0e-5,
                observed_seconds: 9.80e-5,
                features: vec![3.0],
            },
            ResidualSample {
                physics_seconds: 3.0e-5,
                observed_seconds: 3.30e-5,
                features: vec![1.0],
            },
        ];
        let cal = ResidualCalibrator::fit_ridge(&samples, 1.0).unwrap();
        let in_dist = cal.predict(2.0e-5, &[1.5]).unwrap();
        let ood = cal.predict(2.0e-5, &[10.0]).unwrap();
        assert!(in_dist.mu_seconds > 2.0e-5);
        assert!(in_dist.sigma_seconds > 0.0);
        assert!(ood.log_sigma > in_dist.log_sigma);
        assert!(cal.predict(0.0, &[1.0]).is_err());
        assert!(cal.predict(1.0e-5, &[1.0, 2.0]).is_err());
    }
}
