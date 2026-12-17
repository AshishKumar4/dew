//! Lexicographic MILP session state machine (`MilpSession`) owning sound lower-bound objective and
//! constraint construction, binary no-good cuts, exact reply verification, and global optimality
//! certification vs feasible-only tracking.

use std::collections::BTreeMap;

use rime_facts::exact::ExactSum;
use rime_facts::work::{Work, step_latency};

use crate::engine::AlgebraError;
use crate::extract::{
    ExactExtraction, ExtractGraph, ExtractedTermArena, ExtractionResult, FEASIBLE_SLACK,
    MultiLevelCost, SparseMilpBase, extract_exact_dag_monotone_slice, prune_and_check_acyclic,
    reconstruct_term_dag,
};
use crate::pricing::{
    ChunkCriticalPathEvaluator, ChunkPriceSpec, PriceSchedule, PricingFailure, RegionPriceSpec,
    RegionRawWorkEvaluator, lower_bound_margin_down, lower_div_real, raw_work_milp_level,
    schedule_certifiability, sum_chosen_work,
};
use crate::validate::{validate_extracted_chunk_arena, validate_extracted_term_arena};

/// One sparse CSR MILP step ready for an external solver (`scipy.optimize.milp` / HiGHS).
#[derive(Debug, Clone)]
pub struct MilpStepProblem {
    pub width: usize,
    pub cost_vec: Vec<f64>,
    pub row_data: Vec<f64>,
    pub row_indices: Vec<i32>,
    pub row_indptr: Vec<i32>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub integrality: Vec<f64>,
    pub var_lower: Vec<f64>,
    pub var_upper: Vec<f64>,
}

/// Verified DAG choices, exact canonical cost/work, and optimality certification returned by
/// `MilpSession::finish_choices` (decoupled from legacy `ExtractedTermArena` reconstruction).
#[derive(Debug, Clone)]
pub struct ResolvedMilpChoices {
    pub chosen_by_class: BTreeMap<usize, usize>,
    pub total_cost: MultiLevelCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
    pub solver_within_tol: bool,
    pub certified_global: bool,
    pub certified_lower_bounds: Vec<Option<f64>>,
}

/// Final resolved output from `MilpSession::finish` / `MilpSession::finish_certified` /
/// `MilpSession::finish_feasible`.
#[derive(Debug, Clone)]
pub struct ResolvedMilpOutcome {
    pub arena: ExtractedTermArena,
    pub total_cost: MultiLevelCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
    /// `true` iff the external solver reported dual lower bounds within numerical MILP gap
    /// tolerance (`FEASIBLE_SLACK`) on every resolved level (numerical solver optimality, distinct
    /// from exact mathematical global certification).
    pub solver_within_tol: bool,
    /// `true` iff the **exact DAG returned in `arena`** is independently certified in pure Rust
    /// to have zero strictly cheaper feasible DAGs (via exact zero floor or exact residual search;
    /// NEVER inferred from a `1e-6` solver tolerance, an unverified external float, or a strictly
    /// dearer greedy DAG in checked mode).
    pub certified_global: bool,
    /// Per-level directed-downward solver lower bounds (in raw level units) reported by HiGHS.
    pub certified_lower_bounds: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MilpPhase {
    StartLevel,
    InfProbe,
    RetryInfProbe,
    AfterInfProbe,
    LevelSolve,
    RetryLevel,
    FallbackFeasible,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixDisposition {
    EqualOrFirst,
    WorseRetry,
    BetterRetry,
}

/// Validates every primal constraint, variable bound, binary integrality, exact binary no-good
/// cuts, finite objective equality `opt_value == c · sol`, and optional dual lower bound
/// `dual_bound <= opt_value` on `step` BEFORE any `MilpSession` state mutation occurs.
pub(crate) fn validate_milp_primal_reply(
    step: &MilpStepProblem,
    nogood_cuts: &[Vec<usize>],
    opt_value: f64,
    sol: &[f64],
    dual_bound: Option<f64>,
) -> Result<(), AlgebraError> {
    const BINARY_TOL: f64 = 1e-4;
    const PRIMAL_TOL: f64 = 1e-5;
    const OBJ_TOL: f64 = 1e-5;

    if !opt_value.is_finite() {
        return Err(AlgebraError::ExtractionFailed(format!(
            "non-finite MILP objective value {opt_value}"
        )));
    }
    if sol.len() != step.width {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP solution width mismatch: expected {}, got {}",
            step.width,
            sol.len()
        )));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(AlgebraError::ExtractionFailed(
            "MILP solution vector contains NaN or infinite values".into(),
        ));
    }
    if let Some(db) = dual_bound {
        if !db.is_finite() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "non-finite MILP dual bound {db}"
            )));
        }
        if db > opt_value + OBJ_TOL * opt_value.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP dual bound {db} exceeds primal objective {opt_value}"
            )));
        }
    }

    // Check every variable lower bound, upper bound, and binary integrality.
    for j in 0..step.width {
        let v = sol[j];
        let lo = step.var_lower[j];
        let hi = step.var_upper[j];
        if lo.is_finite() && v < lo - PRIMAL_TOL * lo.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP variable {j} value {v} violates lower bound {lo}"
            )));
        }
        if hi.is_finite() && v > hi + PRIMAL_TOL * hi.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP variable {j} value {v} violates upper bound {hi}"
            )));
        }
        if step.integrality[j] >= 0.5 {
            let rounded = v.round();
            if (v - rounded).abs() > BINARY_TOL || !(0.0..=1.0).contains(&rounded) {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-binary MILP decision value {v} at column {j}"
                )));
            }
        }
    }

    // Check EVERY binary no-good cut directly in exact integer arithmetic on the decoded binary
    // assignment (`active <= cut_cols.len() - 1`, zero floating-point tolerance slack so arbitrarily
    // large cuts such as `|S| = 100,002` can NEVER slip past `PRIMAL_TOL * rhs > 1`).
    for (cut_idx, cut_cols) in nogood_cuts.iter().enumerate() {
        if cut_cols.is_empty() {
            continue;
        }
        let mut active = 0usize;
        for &col in cut_cols {
            if col >= step.width {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP no-good cut {cut_idx} references out-of-bounds column {col}"
                )));
            }
            if sol[col].round() >= 0.5 {
                active += 1;
            }
        }
        if active >= cut_cols.len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution violated exact binary no-good cut {cut_idx} (active={active} >= len={})",
                cut_cols.len()
            )));
        }
    }

    // Check EVERY CSR constraint row (base DAG/choice/acyclicity, chunk span propagation,
    // level bound variables, earlier pinned levels, and binary no-good cuts) via `ExactSum`.
    let n_rows = step.row_lower.len();
    for r in 0..n_rows {
        let start = step.row_indptr[r] as usize;
        let end = step.row_indptr[r + 1] as usize;
        let mut acc = ExactSum::new();
        let mut max_term = 0.0f64;
        for k in start..end {
            let col = step.row_indices[k] as usize;
            let term = step.row_data[k] * sol[col];
            let at = term.abs();
            if !at.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP constraint row {r} produced non-finite term {term}"
                )));
            }
            if at > max_term {
                max_term = at;
            }
            acc.add(term);
        }
        let lhs = acc.finish();
        if !lhs.is_finite() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} evaluated to non-finite lhs {lhs}"
            )));
        }
        let lo = step.row_lower[r];
        let hi = step.row_upper[r];
        let scale = max_term
            .max(if lo.is_finite() { lo.abs() } else { 0.0 })
            .max(if hi.is_finite() { hi.abs() } else { 0.0 })
            .max(1.0);
        if lo.is_finite() && lhs < lo - PRIMAL_TOL * scale {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} violated lower bound: lhs={lhs} < lower={lo}"
            )));
        }
        if hi.is_finite() && lhs > hi + PRIMAL_TOL * scale {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} violated upper bound: lhs={lhs} > upper={hi}"
            )));
        }
    }

    // Check objective consistency `opt_value == c · sol` via `ExactSum` (rejecting non-finite sums).
    let mut obj_acc = ExactSum::new();
    for j in 0..step.width {
        let c = step.cost_vec[j];
        if c != 0.0 {
            let term = c * sol[j];
            if !term.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP objective term at column {j} is non-finite ({term})"
                )));
            }
            obj_acc.add(term);
        }
    }
    let obj_eval = obj_acc.finish();
    if !obj_eval.is_finite() {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP objective c·x evaluated to non-finite value {obj_eval}"
        )));
    }
    let obj_scale = opt_value.abs().max(obj_eval.abs()).max(1.0);
    if (opt_value - obj_eval).abs() > OBJ_TOL * obj_scale {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP reported objective {opt_value} disagrees with c·x = {obj_eval}"
        )));
    }

    Ok(())
}

/// Native Rust lexicographic MILP session owning 100% of sound lower-bound level objective and
/// constraint construction (including exact linear dependency-chain span propagation for Chunk
/// extraction), strict single-pending step state machine, full primal/objective/cut/bound reply
/// validation, exact prefix search via binary no-good cuts + bound tightening, global dual-bound
/// certification vs feasible-only tracking, `Dearer` enforcement, and `ExtractedTermArena`
/// reconstruction.
///
/// The thin Python seam ONLY passes each `MilpStepProblem`'s CSR arrays to HiGHS (`_solved`) and
/// feeds `(opt_value, sol, dual_bound)` back into `submit_solution`.
#[derive(Debug, Clone)]
pub struct MilpSession {
    extract_graph: ExtractGraph,
    region_works: Vec<(Work, bool, f64)>,
    chunk_works: Vec<(Work, f64)>,
    region_spec: Option<RegionPriceSpec>,
    chunk_spec: Option<ChunkPriceSpec>,
    root_class: usize,
    carry_mode: bool,
    exact: bool,
    checked: bool,
    greedy_result: ExtractionResult,
    greedy_cost: MultiLevelCost,
    greedy_work: Work,
    greedy_seq_work: Work,
    greedy_extra: f64,
    pub(crate) base: SparseMilpBase,
    /// Total MILP column width (`base.width + num_chunk_span_vars`).
    total_width: usize,
    /// Optional column index of `t_{root_class}` for Chunk dependency-chain span propagation.
    pub(crate) chunk_root_span_var: Option<usize>,
    /// Precomputed step latency for Chunk dependency-chain span bound (`Some(lat)` when > 0).
    chunk_step_lat: Option<f64>,
    extra_row_data: Vec<f64>,
    extra_row_indices: Vec<i32>,
    extra_row_indptr: Vec<i32>,
    extra_row_lower: Vec<f64>,
    extra_row_upper: Vec<f64>,
    var_upper: Vec<f64>,
    depth: usize,
    phase: MilpPhase,
    /// Strictly enforces one pending problem/response at a time (`next_step` fails while `Some`).
    pending_step: Option<MilpStepProblem>,
    pending_inf_cols: Vec<usize>,
    pending_objective: Vec<f64>,
    pending_unit: f64,
    /// Exact binary no-good cut column sets verified directly in integer arithmetic.
    nogood_cuts: Vec<Vec<usize>>,
    /// Per-level `(extra_row_index, unit)` for previously pinned lexicographic levels `0..depth`.
    pinned_levels: Vec<Option<(usize, f64)>>,
    /// Whether all node work counters satisfy sound lower-bound certification preconditions.
    can_certify_lb: bool,
    /// Remains `true` iff every resolved level had solver dual bounds within numerical tolerance.
    solver_within_tol: bool,
    /// Per-level directed-downward solver lower bounds (in raw level units).
    level_lower_bounds: Vec<Option<f64>>,
    kept_choices: Option<BTreeMap<usize, usize>>,
    kept_cost: Option<MultiLevelCost>,
}

impl MilpSession {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_region(
        extract_graph: ExtractGraph,
        region_works: Vec<(Work, bool, f64)>,
        region_spec: RegionPriceSpec,
        root_class: usize,
        exact: bool,
        checked: bool,
        greedy_result: ExtractionResult,
        greedy_cost: MultiLevelCost,
        greedy_work: Work,
        greedy_seq_work: Work,
        greedy_extra: f64,
        base: SparseMilpBase,
    ) -> Result<Self, AlgebraError> {
        if region_works.len() != extract_graph.nodes.len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::new_region requires exact per-node Work table (expected {}, got {})",
                extract_graph.nodes.len(),
                region_works.len()
            )));
        }
        let carry_mode = region_spec.schedule == PriceSchedule::Carry;
        let can_certify_lb = schedule_certifiability(
            &region_spec.target,
            region_spec.schedule,
            region_works.iter().map(|(w, _, ex)| (w, *ex)),
        )
        .monotone_and_certifiable;
        let total_width = base.width;
        let var_upper = base.var_upper.clone();
        let num_levels = base.num_levels;
        Ok(Self {
            extract_graph,
            region_works,
            chunk_works: Vec::new(),
            region_spec: Some(region_spec),
            chunk_spec: None,
            root_class,
            carry_mode,
            exact,
            checked,
            greedy_result,
            greedy_cost,
            greedy_work,
            greedy_seq_work,
            greedy_extra,
            base,
            total_width,
            chunk_root_span_var: None,
            chunk_step_lat: None,
            extra_row_data: Vec::new(),
            extra_row_indices: Vec::new(),
            extra_row_indptr: vec![0],
            extra_row_lower: Vec::new(),
            extra_row_upper: Vec::new(),
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_step: None,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            pending_unit: 1.0,
            nogood_cuts: Vec::new(),
            pinned_levels: Vec::new(),
            can_certify_lb,
            solver_within_tol: can_certify_lb,
            level_lower_bounds: vec![None; num_levels],
            kept_choices: None,
            kept_cost: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_chunk(
        extract_graph: ExtractGraph,
        chunk_works: Vec<(Work, f64)>,
        chunk_spec: ChunkPriceSpec,
        root_class: usize,
        checked: bool,
        greedy_result: ExtractionResult,
        greedy_cost: MultiLevelCost,
        greedy_work: Work,
        base: SparseMilpBase,
    ) -> Result<Self, AlgebraError> {
        if chunk_works.len() != extract_graph.nodes.len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::new_chunk requires exact per-node Work table (expected {}, got {})",
                extract_graph.nodes.len(),
                chunk_works.len()
            )));
        }
        let can_certify_lb = schedule_certifiability(
            &chunk_spec.target,
            chunk_spec.effective_schedule(),
            chunk_works.iter().map(|(w, ex)| (w, *ex)),
        )
        .monotone_and_certifiable;
        let device = chunk_spec.effective_schedule() != PriceSchedule::Walk;
        let chunk_step_lat =
            step_latency(chunk_spec.target.spec(), device).filter(|&v| v > 0.0 && v.is_finite());

        // Compute per-reachable-class max own span to build exact linear critical-path span
        // variables `t_c` (`t_c >= own * y_col` and `t_c - t_ch - M * y_col >= own - M`) so Chunk
        // MILP optimizes the exact same longest dependency-chain span as greedy, B&B, and reporting.
        let mut max_span_by_class: BTreeMap<usize, f64> = BTreeMap::new();
        for &nid in &base.candidate_node_ids {
            let owner = extract_graph.nodes[nid].owner;
            let own = chunk_works[nid].0.span;
            let entry = max_span_by_class.entry(owner).or_insert(0.0);
            if own > *entry {
                *entry = own;
            }
            for &ch in &extract_graph.nodes[nid].unique_children {
                max_span_by_class.entry(ch).or_insert(0.0);
            }
        }
        let mut span_ub_acc = ExactSum::new();
        for &s in max_span_by_class.values() {
            if s > 0.0 && s.is_finite() {
                span_ub_acc.add(s);
            }
        }
        let total_span_ub = span_ub_acc.finish();

        let mut var_upper = base.var_upper.clone();
        let mut span_var_of_class: BTreeMap<usize, usize> = BTreeMap::new();
        let mut chunk_root_span_var = None;
        let mut extra_row_data = Vec::new();
        let mut extra_row_indices = Vec::new();
        let mut extra_row_indptr = vec![0i32];
        let mut extra_row_lower = Vec::new();
        let mut extra_row_upper = Vec::new();

        if total_span_ub > 0.0 && chunk_step_lat.is_some() {
            for &cls in max_span_by_class.keys() {
                let col = var_upper.len();
                span_var_of_class.insert(cls, col);
                var_upper.push(total_span_ub);
            }
            chunk_root_span_var = span_var_of_class.get(&root_class).copied();
            let push_row = |entries: &[(usize, f64)],
                            lo: f64,
                            hi: f64,
                            data: &mut Vec<f64>,
                            indices: &mut Vec<i32>,
                            indptr: &mut Vec<i32>,
                            lower: &mut Vec<f64>,
                            upper: &mut Vec<f64>| {
                for &(c, v) in entries {
                    indices.push(c as i32);
                    data.push(v);
                }
                indptr.push(indices.len() as i32);
                lower.push(lo);
                upper.push(hi);
            };
            for (col, &nid) in base.candidate_node_ids.iter().enumerate() {
                let node = &extract_graph.nodes[nid];
                let own = chunk_works[nid].0.span;
                let Some(&tc) = span_var_of_class.get(&node.owner) else {
                    continue;
                };
                if own > 0.0 && own.is_finite() {
                    push_row(
                        &[(tc, 1.0), (col, -own)],
                        0.0,
                        f64::INFINITY,
                        &mut extra_row_data,
                        &mut extra_row_indices,
                        &mut extra_row_indptr,
                        &mut extra_row_lower,
                        &mut extra_row_upper,
                    );
                }
                for &ch in &node.unique_children {
                    if let Some(&tch) = span_var_of_class.get(&ch) {
                        // With `big_m = (total_span_ub + own).next_up()` and `rhs0 = (own - big_m).next_down()`:
                        // - `y_col = 0` => `t_c - t_ch >= rhs0 <= -total_span_ub` (always feasible for `t in [0, total_span_ub]`)
                        // - `y_col = 1` => `t_c - t_ch >= rhs0 + big_m <= own` (sound lower bound, feasible at exact `t_c = own + t_ch`).
                        let big_m = (total_span_ub + own).next_up();
                        let rhs0 = (own - big_m).next_down();
                        push_row(
                            &[(tc, 1.0), (tch, -1.0), (col, -big_m)],
                            rhs0,
                            f64::INFINITY,
                            &mut extra_row_data,
                            &mut extra_row_indices,
                            &mut extra_row_indptr,
                            &mut extra_row_lower,
                            &mut extra_row_upper,
                        );
                    }
                }
            }
        }

        let total_width = var_upper.len();
        let num_levels = base.num_levels;
        Ok(Self {
            extract_graph,
            region_works: Vec::new(),
            chunk_works,
            region_spec: None,
            chunk_spec: Some(chunk_spec),
            root_class,
            carry_mode: false,
            exact: false,
            checked,
            greedy_result,
            greedy_cost,
            greedy_work,
            greedy_seq_work: Work::default(),
            greedy_extra: 0.0,
            base,
            total_width,
            chunk_root_span_var,
            chunk_step_lat,
            extra_row_data,
            extra_row_indices,
            extra_row_indptr,
            extra_row_lower,
            extra_row_upper,
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_step: None,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            pending_unit: 1.0,
            nogood_cuts: Vec::new(),
            pinned_levels: Vec::new(),
            can_certify_lb,
            solver_within_tol: can_certify_lb,
            level_lower_bounds: vec![None; num_levels],
            kept_choices: None,
            kept_cost: None,
        })
    }

    /// Returns whether the external solver reported dual lower bounds within numerical tolerance
    /// (`FEASIBLE_SLACK`) on every resolved level so far.
    pub const fn is_solver_within_tol(&self) -> bool {
        self.solver_within_tol
    }

    /// Returns whether the completed session's exact returned DAG is independently certified in
    /// pure Rust to have no strictly cheaper feasible DAG (never inferred solely from numerical
    /// solver tolerance or an unverified external dual bound).
    pub fn is_certified(&self) -> bool {
        if self.phase != MilpPhase::Done || self.pending_step.is_some() {
            return false;
        }
        let Some(ref opt_choices) = self.kept_choices else {
            return false;
        };
        let Ok((pruned_opt, opt_cost)) = self.price_choices_exact(opt_choices) else {
            return false;
        };
        let (returned_choices, returned_cost) = if self.region_spec.is_some() && self.exact {
            (&pruned_opt, &opt_cost)
        } else {
            (&self.greedy_result.chosen_by_class, &self.greedy_cost)
        };
        matches!(
            self.verify_returned_dag_globally_optimal(returned_choices, returned_cost, &opt_cost),
            Ok(true)
        )
    }

    /// Independently certifies in pure Rust that NO feasible rooted acyclic DAG in
    /// `self.extract_graph` has strictly cheaper canonical cost than `(returned_choices, returned_cost)`.
    ///
    /// Immune to BOTH numerical `1e-6` solver tolerances (e.g. two alternatives separated by `2^-24`)
    /// AND spoofed caller-supplied dual bounds (`dual_bound = opt_value`), and strictly refuses to
    /// certify a returned greedy DAG in checked mode whenever it is strictly dearer than `opt_cost`.
    fn verify_returned_dag_globally_optimal(
        &self,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &MultiLevelCost,
        opt_cost: &MultiLevelCost,
    ) -> Result<bool, AlgebraError> {
        // 1. Never certify a returned DAG that is strictly dearer than a known feasible DAG!
        if returned_cost.cmp_exact(opt_cost) == std::cmp::Ordering::Greater {
            return Ok(false);
        }
        if !self.can_certify_lb || !self.solver_within_tol {
            return Ok(false);
        }
        // 2. Exact `O(1)` nonnegative floor or independent zero-tolerance pure-Rust B&B proof.
        const VERIFY_MAX_NODES: usize = 64;
        const VERIFY_STEP_BUDGET: usize = 4_096;
        let all_zero = returned_cost
            .levels
            .iter()
            .all(|lvl| lvl.valued() == 0.0);
        if let Some(ref spec) = self.region_spec {
            let mut evaluator = RegionRawWorkEvaluator::new(spec, &self.region_works);
            if evaluator.can_prune() && all_zero {
                return Ok(true);
            }
            if self.extract_graph.nodes.len() > VERIFY_MAX_NODES {
                return Ok(false);
            }
            let mut chosen_nodes: Vec<usize> = returned_choices.values().copied().collect();
            chosen_nodes.sort_unstable();
            chosen_nodes.dedup();
            let seed = ExtractionResult {
                chosen_by_class: returned_choices.clone(),
                chosen_nodes,
                total_cost: returned_cost.clone(),
            };
            let failed = PricingFailure::default();
            let can_prune = evaluator.can_prune();
            let solved = extract_exact_dag_monotone_slice(
                &self.extract_graph,
                self.root_class,
                VERIFY_STEP_BUDGET,
                can_prune,
                seed,
                |_chosen, nodes, len, out| evaluator.eval_into(&nodes[..len], out),
                |_chosen, nodes| failed.cost(spec.sum_nodes_to_cost(&self.region_works, nodes)),
            );
            evaluator.failure()?;
            failed.checked()?;
            return Ok(matches!(
                solved,
                Some(ExactExtraction::Solved(ref best))
                    if best.total_cost.cmp_exact(returned_cost) != std::cmp::Ordering::Less
            ));
        }
        if let Some(ref cspec) = self.chunk_spec {
            let mut evaluator = ChunkCriticalPathEvaluator::new(
                &self.extract_graph,
                cspec,
                &self.chunk_works,
            );
            if evaluator.can_prune() && all_zero {
                return Ok(true);
            }
            if self.extract_graph.nodes.len() > VERIFY_MAX_NODES {
                return Ok(false);
            }
            let mut chosen_nodes: Vec<usize> = returned_choices.values().copied().collect();
            chosen_nodes.sort_unstable();
            chosen_nodes.dedup();
            let seed = ExtractionResult {
                chosen_by_class: returned_choices.clone(),
                chosen_nodes,
                total_cost: returned_cost.clone(),
            };
            let failed = PricingFailure::default();
            let can_prune = evaluator.can_prune();
            let solved = extract_exact_dag_monotone_slice(
                &self.extract_graph,
                self.root_class,
                VERIFY_STEP_BUDGET,
                can_prune,
                seed,
                |chosen_by_cls, nodes, len, out| {
                    evaluator.eval_into(chosen_by_cls, &nodes[..len], self.root_class, out)
                },
                |chosen_by_cls, _nodes| {
                    failed.cost(
                        cspec
                            .price_dag_work_and_cost(
                                &self.extract_graph,
                                &self.chunk_works,
                                chosen_by_cls,
                                self.root_class,
                            )
                            .map(|(_, cost)| cost),
                    )
                },
            );
            evaluator.failure()?;
            failed.checked()?;
            return Ok(matches!(
                solved,
                Some(ExactExtraction::Solved(ref best))
                    if best.total_cost.cmp_exact(returned_cost) != std::cmp::Ordering::Less
            ));
        }
        Ok(false)
    }

    /// Returns per-level directed-downward solver lower bounds (in raw level units).
    pub fn certified_lower_bounds(&self) -> &[Option<f64>] {
        &self.level_lower_bounds
    }

    fn push_extra_row(&mut self, entries: &[(usize, f64)], low: f64, high: f64) -> usize {
        let row_idx = self.extra_row_lower.len();
        for &(col, val) in entries {
            self.extra_row_indices.push(col as i32);
            self.extra_row_data.push(val);
        }
        self.extra_row_indptr.push(self.extra_row_indices.len() as i32);
        self.extra_row_lower.push(low);
        self.extra_row_upper.push(high);
        row_idx
    }

    fn node_is_infinite_at_level(&self, nid: usize, depth: usize) -> bool {
        if let Some(ref spec) = self.region_spec {
            let (_, reads_state, extra) = &self.region_works[nid];
            return match spec.schedule {
                PriceSchedule::Fused | PriceSchedule::Walk => depth == 0 && extra.is_infinite(),
                PriceSchedule::Carry => {
                    (depth == 0 && *reads_state && extra.is_infinite())
                        || (depth == 2 && !*reads_state && extra.is_infinite())
                }
            };
        }
        if self.chunk_spec.is_some() {
            let (_, extra) = &self.chunk_works[nid];
            return depth == 0 && extra.is_infinite();
        }
        false
    }

    /// Computes sound directed-downward lower-bound linear level-`depth` `(summed, peak, added)`
    /// directly from raw `Work` counters so `L_lo(y) <= E_canon(y)[depth] / unit` for EVERY
    /// feasible DAG `y` (ZERO empty-work fallback).
    fn node_level_coeffs(&self, nid: usize, depth: usize, unit: f64) -> Result<(Vec<f64>, f64, f64), AlgebraError> {
        if let Some(ref spec) = self.region_spec {
            let (done, reads_state, extra) = &self.region_works[nid];
            return Ok(raw_work_milp_level(
                &spec.target,
                spec.schedule,
                done,
                *reads_state,
                *extra,
                depth,
                unit,
                true,
            ));
        }
        if let Some(ref cspec) = self.chunk_spec {
            let (done, extra) = &self.chunk_works[nid];
            let include_span = self.chunk_root_span_var.is_none();
            return Ok(raw_work_milp_level(
                &cspec.target,
                cspec.effective_schedule(),
                done,
                false,
                *extra,
                depth,
                unit,
                include_span,
            ));
        }
        Err(AlgebraError::ExtractionFailed(
            "MilpSession missing RegionPriceSpec/ChunkPriceSpec".into(),
        ))
    }

    fn build_step_problem(&self, cost_vec: Vec<f64>) -> MilpStepProblem {
        let base_nnz = self.base.row_data.len();
        let extra_nnz = self.extra_row_data.len();
        let mut row_data = Vec::with_capacity(base_nnz + extra_nnz);
        row_data.extend_from_slice(&self.base.row_data);
        row_data.extend_from_slice(&self.extra_row_data);

        let mut row_indices = Vec::with_capacity(base_nnz + extra_nnz);
        for &c in &self.base.row_indices {
            row_indices.push(c as i32);
        }
        row_indices.extend_from_slice(&self.extra_row_indices);

        let mut row_indptr =
            Vec::with_capacity(self.base.row_indptr.len() + self.extra_row_indptr.len() - 1);
        for &p in &self.base.row_indptr {
            row_indptr.push(p as i32);
        }
        let base_off = base_nnz as i32;
        for &p in self.extra_row_indptr.iter().skip(1) {
            row_indptr.push(base_off + p);
        }

        let mut row_lower =
            Vec::with_capacity(self.base.row_lower.len() + self.extra_row_lower.len());
        row_lower.extend_from_slice(&self.base.row_lower);
        row_lower.extend_from_slice(&self.extra_row_lower);

        let mut row_upper =
            Vec::with_capacity(self.base.row_upper.len() + self.extra_row_upper.len());
        row_upper.extend_from_slice(&self.base.row_upper);
        row_upper.extend_from_slice(&self.extra_row_upper);

        let num_nodes = self.base.candidate_node_ids.len();
        let mut integrality = vec![0.0; self.total_width];
        for v in &mut integrality[..num_nodes] {
            *v = 1.0;
        }
        MilpStepProblem {
            width: self.total_width,
            cost_vec,
            row_data,
            row_indices,
            row_indptr,
            row_lower,
            row_upper,
            integrality,
            var_lower: vec![0.0; self.total_width],
            var_upper: self.var_upper.clone(),
        }
    }

    fn price_choices_exact(
        &self,
        choices: &BTreeMap<usize, usize>,
    ) -> Result<(BTreeMap<usize, usize>, MultiLevelCost), AlgebraError> {
        let pruned = prune_and_check_acyclic(&self.extract_graph, self.root_class, choices)
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed("MILP solution is cyclic or disconnected from root".into())
            })?;
        let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
        chosen_nodes.sort_unstable();
        chosen_nodes.dedup();
        if let Some(ref spec) = self.region_spec {
            let cost = spec.sum_nodes_to_cost(&self.region_works, &chosen_nodes)?;
            return Ok((pruned, cost));
        }
        if let Some(ref cspec) = self.chunk_spec {
            let (_, cost) = cspec.price_dag_work_and_cost(
                &self.extract_graph,
                &self.chunk_works,
                &pruned,
                self.root_class,
            )?;
            return Ok((pruned, cost));
        }
        Err(AlgebraError::ExtractionFailed(
            "MilpSession missing RegionPriceSpec/ChunkPriceSpec".into(),
        ))
    }

    fn decode_mask_choices(&self, sol: &[f64]) -> Result<BTreeMap<usize, usize>, AlgebraError> {
        const BINARY_TOL: f64 = 1e-4;
        let num_nodes = self.base.candidate_node_ids.len();
        if sol.len() < num_nodes {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution length {} smaller than candidate count {num_nodes}",
                sol.len()
            )));
        }
        let mut out = BTreeMap::new();
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            let val = sol[col];
            if !val.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-finite MILP decision value {val} at column {col}"
                )));
            }
            let rounded = val.round();
            if (val - rounded).abs() > BINARY_TOL || !(0.0..=1.0).contains(&rounded) {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-binary MILP decision value {val} at column {col}"
                )));
            }
            if val > self.var_upper[col] + BINARY_TOL {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP decision value {val} at column {col} exceeds upper bound {}",
                    self.var_upper[col]
                )));
            }
            if rounded >= 0.5 {
                let owner = self.extract_graph.nodes[nid].owner;
                if let Some(prev_nid) = out.insert(owner, nid) {
                    return Err(AlgebraError::ExtractionFailed(format!(
                        "MILP solution selected duplicate nodes ({prev_nid} and {nid}) for class {owner}"
                    )));
                }
            }
        }
        if !out.contains_key(&self.root_class) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution omitted root class {}",
                self.root_class
            )));
        }
        Ok(out)
    }

    /// Appends an exact binary no-good cut `sum_{col in S(pruned)} y_col <= |S| - 1` excluding
    /// ONLY the exact reachable DAG `pruned` (no distinct valid reachable DAG is a superset of
    /// another valid reachable DAG in single-choice-per-class extraction).
    fn push_nogood_cut(&mut self, pruned: &BTreeMap<usize, usize>) {
        let mut cols = Vec::with_capacity(pruned.len());
        let mut col_ids = Vec::with_capacity(pruned.len());
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            let owner = self.extract_graph.nodes[nid].owner;
            if pruned.get(&owner) == Some(&nid) {
                cols.push((col, 1.0));
                col_ids.push(col);
            }
        }
        if !cols.is_empty() {
            let high = (cols.len() as f64) - 1.0;
            self.push_extra_row(&cols, f64::NEG_INFINITY, high);
            self.nogood_cuts.push(col_ids);
        }
    }

    /// Reconciles `cand_cost`'s exact prefix `0..self.depth` against `self.kept_cost`.
    /// Shared by BOTH `InfProbe` and `LevelSolve` so a worse-prefix candidate admitted by an
    /// earlier level's slack pin can NEVER disable infinite columns or corrupt later levels.
    fn reconcile_prefix(
        &mut self,
        pruned: &BTreeMap<usize, usize>,
        cand_cost: &MultiLevelCost,
    ) -> PrefixDisposition {
        let Some(prev) = self.kept_cost.clone() else {
            return PrefixDisposition::EqualOrFirst;
        };
        let prefix_len = self
            .depth
            .min(prev.levels.len())
            .min(cand_cost.levels.len());
        if prefix_len == 0 {
            return PrefixDisposition::EqualOrFirst;
        }
        let prev_prefix = MultiLevelCost {
            levels: prev.levels[..prefix_len].to_vec(),
        };
        let cand_prefix = MultiLevelCost {
            levels: cand_cost.levels[..prefix_len].to_vec(),
        };
        match cand_prefix.cmp_exact(&prev_prefix) {
            std::cmp::Ordering::Greater => {
                // Slack on an earlier pinned level allowed a worse-prefix DAG `C`. Exclude `C` via
                // an exact binary no-good cut, tighten the violated earlier level's upper bound
                // while keeping `kept` strictly feasible, and retry THIS phase/level!
                self.push_nogood_cut(pruned);
                for j in 0..prefix_len {
                    let pv = prev.levels[j].valued();
                    let cv = cand_cost.levels[j].valued();
                    if cv > pv {
                        if let Some(Some((row_idx, unit))) = self.pinned_levels.get(j).copied() {
                            let p_scaled = pv / unit;
                            let c_scaled = cv / unit;
                            if p_scaled.is_finite()
                                && c_scaled.is_finite()
                                && c_scaled > p_scaled
                            {
                                let mid = p_scaled + 0.5 * (c_scaled - p_scaled);
                                let safe_floor = p_scaled + 1e-9 * p_scaled.abs().max(1.0);
                                let tightened = mid.max(safe_floor);
                                if tightened < self.extra_row_upper[row_idx] {
                                    self.extra_row_upper[row_idx] = tightened;
                                }
                            }
                        }
                        break;
                    }
                }
                PrefixDisposition::WorseRetry
            }
            std::cmp::Ordering::Less => {
                // Strictly improved an earlier exact prefix: accept it, tighten all earlier pinned
                // levels to the strictly better prefix, and re-solve the current phase/level.
                for j in 0..prefix_len {
                    let cj = cand_cost.levels[j].valued();
                    if let Some(Some(lb)) = self.level_lower_bounds.get(j).copied()
                        && lb > cj + FEASIBLE_SLACK * cj.abs().max(1.0)
                    {
                        self.level_lower_bounds[j] = None;
                        self.solver_within_tol = false;
                    }
                    if let Some(Some((row_idx, unit))) = self.pinned_levels.get(j).copied() {
                        let cv = cj / unit;
                        if cv.is_finite() {
                            let hi = cv + FEASIBLE_SLACK * cv.abs().max(1.0);
                            if hi < self.extra_row_upper[row_idx] {
                                self.extra_row_upper[row_idx] = hi;
                            }
                        }
                    }
                }
                self.kept_choices = Some(pruned.clone());
                self.kept_cost = Some(cand_cost.clone());
                PrefixDisposition::BetterRetry
            }
            std::cmp::Ordering::Equal => PrefixDisposition::EqualOrFirst,
        }
    }

    /// Returns the next sparse CSR MILP problem to pass to HiGHS, or `Ok(None)` when complete.
    ///
    /// Enforces strictly one pending problem/response at a time: calling `next_step` again while a
    /// previously emitted step is still awaiting `submit_solution` returns `Err`.
    pub fn next_step(&mut self) -> Result<Option<MilpStepProblem>, AlgebraError> {
        if self.pending_step.is_some() {
            return Err(AlgebraError::ExtractionFailed(
                "next_step called while a MILP step is still awaiting submit_solution".into(),
            ));
        }
        loop {
            if self.phase == MilpPhase::Done {
                return Ok(None);
            }
            if self.phase == MilpPhase::RetryInfProbe {
                let mut inf_obj = vec![0.0; self.total_width];
                for &col in &self.pending_inf_cols {
                    if self.var_upper[col] > 0.0 {
                        inf_obj[col] = 1.0;
                    }
                }
                let step = self.build_step_problem(inf_obj);
                self.phase = MilpPhase::InfProbe;
                self.pending_step = Some(step.clone());
                return Ok(Some(step));
            }
            if self.phase == MilpPhase::RetryLevel {
                let step = self.build_step_problem(self.pending_objective.clone());
                self.phase = MilpPhase::LevelSolve;
                self.pending_step = Some(step.clone());
                return Ok(Some(step));
            }
            if self.depth >= self.base.num_levels {
                if self.kept_choices.is_none() {
                    let step = self.build_step_problem(vec![0.0; self.total_width]);
                    self.phase = MilpPhase::FallbackFeasible;
                    self.pending_step = Some(step.clone());
                    return Ok(Some(step));
                }
                self.phase = MilpPhase::Done;
                return Ok(None);
            }

            let depth = self.depth;
            let num_nodes = self.base.candidate_node_ids.len();
            let bound_var = num_nodes + self.base.num_order_vars + depth;

            if self.phase == MilpPhase::StartLevel {
                let mut inf_cols = Vec::new();
                for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
                    if self.var_upper[col] <= 0.0 {
                        continue;
                    }
                    if self.node_is_infinite_at_level(nid, depth) {
                        inf_cols.push(col);
                    }
                }
                if !inf_cols.is_empty() {
                    let mut inf_obj = vec![0.0; self.total_width];
                    for &col in &inf_cols {
                        inf_obj[col] = 1.0;
                    }
                    self.pending_inf_cols = inf_cols;
                    let step = self.build_step_problem(inf_obj);
                    self.phase = MilpPhase::InfProbe;
                    self.pending_step = Some(step.clone());
                    return Ok(Some(step));
                }
            }

            // Scale level `depth` in units of `greedy_cost`'s level value so picosecond / nanosecond
            // TPU levels and large byte/FLOP levels are both O(1.0) in HiGHS.
            let raw_unit = self.greedy_cost.levels.get(depth).map_or(1.0, |lvl| {
                let base = lvl.summed.iter().copied().fold(lvl.peak, f64::max);
                let add = if lvl.added.is_finite() { lvl.added } else { 0.0 };
                base + add
            });
            let unit = if raw_unit > 0.0 && raw_unit.is_finite() {
                raw_unit
            } else {
                1.0
            };

            // Build level `depth` objective and bounding constraints from sound directed-downward
            // lower-bound raw-work coefficients (`L_lo(y) <= E_canon(y)[depth] / unit`).
            let mut objective = vec![0.0; self.total_width];
            let mut per_col_coeffs: Vec<(usize, Vec<f64>, f64, f64)> = Vec::new();
            let mut n_summed = 0usize;
            for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
                if self.var_upper[col] <= 0.0 {
                    continue;
                }
                let (summed, peak, added) = self.node_level_coeffs(nid, depth, unit)?;
                n_summed = n_summed.max(summed.len());
                per_col_coeffs.push((col, summed, peak, added));
            }
            let mut summed_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_summed];
            let mut has_peak = false;
            let mut peak_rows: Vec<(usize, f64)> = Vec::new();

            for (col, summed, peak, added) in per_col_coeffs {
                if added != 0.0 && added.is_finite() {
                    objective[col] += added;
                }
                for (s_idx, val) in summed.into_iter().enumerate() {
                    if val != 0.0 && val.is_finite() {
                        summed_rows[s_idx].push((col, -val));
                    }
                }
                if peak != 0.0 && peak.is_finite() {
                    has_peak = true;
                    peak_rows.push((col, -peak));
                }
            }

            // In Chunk mode at level 0, link `bound_var` directly to the longest dependency-chain
            // span variable `t_{root_class}` with directed-downward latency coefficient.
            let chunk_span_link = if depth == 0 {
                match (self.chunk_root_span_var, self.chunk_step_lat) {
                    (Some(root_t_col), Some(lat)) => {
                        let lat_lo = lower_bound_margin_down(lower_div_real(lat, 1.0, unit));
                        if lat_lo > 0.0 && lat_lo.is_finite() {
                            Some((root_t_col, lat_lo))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            if chunk_span_link.is_some() {
                has_peak = true;
            }

            let has_summed = summed_rows.iter().any(|r| !r.is_empty());
            if has_summed || has_peak {
                objective[bound_var] = 1.0;
                for mut row in summed_rows {
                    if !row.is_empty() {
                        row.push((bound_var, 1.0));
                        self.push_extra_row(&row, 0.0, f64::INFINITY);
                    }
                }
                for (col, neg_pk) in peak_rows {
                    self.push_extra_row(&[(col, neg_pk), (bound_var, 1.0)], 0.0, f64::INFINITY);
                }
                if let Some((root_t_col, lat_lo)) = chunk_span_link {
                    self.push_extra_row(
                        &[(root_t_col, -lat_lo), (bound_var, 1.0)],
                        0.0,
                        f64::INFINITY,
                    );
                }
            }

            self.pending_objective = objective.clone();
            self.pending_unit = unit;
            let step = self.build_step_problem(objective);
            self.phase = MilpPhase::LevelSolve;
            self.pending_step = Some(step.clone());
            return Ok(Some(step));
        }
    }

    /// Consumes and fully validates the solver output `(opt_value, sol, dual_bound)` for the
    /// single active pending `MilpStepProblem`.
    ///
    /// Rejects any violated variable bound, integrality, CSR constraint/pin/cut residual,
    /// objective mismatch, or cyclic/disconnected DAG mask BEFORE mutating session state.
    /// Tracks whether global optimality is certified via verified `dual_bound` vs primal
    /// feasibility only.
    pub fn submit_solution(
        &mut self,
        opt_value: f64,
        sol: &[f64],
        dual_bound: Option<f64>,
    ) -> Result<(), AlgebraError> {
        let step = self.pending_step.as_ref().ok_or_else(|| {
            AlgebraError::ExtractionFailed("submit_solution called without a pending MILP step".into())
        })?;
        // 1. Validate EVERY bound, integrality, exact binary no-good cuts, CSR row (base + span +
        //    level + pin + cut), finite objective `opt_value == c·sol`, and optional `dual_bound <= opt_value`.
        validate_milp_primal_reply(step, &self.nogood_cuts, opt_value, sol, dual_bound)?;
        // 2. Decode and verify a rooted acyclic DAG mask on ALL phases (including `InfProbe <= 0.5`).
        let raw = self.decode_mask_choices(sol)?;
        let (pruned, cand_cost) = self.price_choices_exact(&raw)?;

        // Phase-specific validation BEFORE mutating any session state.
        if self.phase == MilpPhase::InfProbe && opt_value <= 0.5 {
            for &col in &self.pending_inf_cols {
                if sol[col].round() >= 0.5 {
                    return Err(AlgebraError::ExtractionFailed(format!(
                        "InfProbe reported opt_value={opt_value} <= 0.5 while selecting infinite column {col}"
                    )));
                }
            }
            if self
                .depth
                .lt(&cand_cost.levels.len())
                && !cand_cost.levels[self.depth].valued().is_finite()
            {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "InfProbe reported opt_value={opt_value} <= 0.5 but decoded DAG has non-finite cost at level {}",
                    self.depth
                )));
            }
        }

        // All validations passed — consume the pending step and advance state cleanly.
        self.pending_step = None;

        match self.phase {
            MilpPhase::InfProbe => {
                // Validate exact prefix `0..self.depth` BEFORE fixing any upper bound! A finite
                // witness with a worse earlier prefix (admitted via slack pin) MUST be excluded by
                // an exact binary no-good cut and retried without disabling infinite columns.
                match self.reconcile_prefix(&pruned, &cand_cost) {
                    PrefixDisposition::WorseRetry | PrefixDisposition::BetterRetry => {
                        self.phase = MilpPhase::RetryInfProbe;
                        return Ok(());
                    }
                    PrefixDisposition::EqualOrFirst => {}
                }
                if opt_value > 0.5 {
                    let inf_within_tol = self.can_certify_lb
                        && dual_bound.is_some_and(|db| db > 0.5);
                    if inf_within_tol {
                        if let Some(slot) = self.level_lower_bounds.get_mut(self.depth) {
                            *slot = Some(f64::INFINITY);
                        }
                    } else {
                        self.solver_within_tol = false;
                    }
                    if self.kept_choices.is_none()
                        || self
                            .kept_cost
                            .as_ref()
                            .is_some_and(|prev| cand_cost.cmp_exact(prev) == std::cmp::Ordering::Less)
                    {
                        self.kept_choices = Some(pruned);
                        self.kept_cost = Some(cand_cost);
                    }
                    self.pending_inf_cols.clear();
                    self.pinned_levels.push(None);
                    self.depth += 1;
                    self.phase = MilpPhase::StartLevel;
                } else {
                    if self.kept_choices.is_none()
                        || self
                            .kept_cost
                            .as_ref()
                            .is_some_and(|prev| cand_cost.cmp_exact(prev) == std::cmp::Ordering::Less)
                    {
                        self.kept_choices = Some(pruned);
                        self.kept_cost = Some(cand_cost);
                    }
                    for &col in &self.pending_inf_cols {
                        self.var_upper[col] = 0.0;
                    }
                    self.pending_inf_cols.clear();
                    self.phase = MilpPhase::AfterInfProbe;
                }
                Ok(())
            }
            MilpPhase::LevelSolve => {
                match self.reconcile_prefix(&pruned, &cand_cost) {
                    PrefixDisposition::WorseRetry | PrefixDisposition::BetterRetry => {
                        self.phase = MilpPhase::RetryLevel;
                        return Ok(());
                    }
                    PrefixDisposition::EqualOrFirst => {
                        if self.kept_choices.is_none()
                            || self
                                .kept_cost
                                .as_ref()
                                .is_some_and(|prev| cand_cost.cmp_exact(prev) != std::cmp::Ordering::Greater)
                        {
                            self.kept_choices = Some(pruned);
                            self.kept_cost = Some(cand_cost);
                        }
                    }
                }

                // Check numerical solver dual bound convergence within `FEASIBLE_SLACK` (kept
                // strictly separate from exact mathematical global certification in `finish_inner`).
                let kept_val = self
                    .kept_cost
                    .as_ref()
                    .and_then(|c| c.levels.get(self.depth))
                    .map_or(0.0, |lvl| lvl.valued());
                let kept_scaled = if kept_val.is_finite() {
                    kept_val / self.pending_unit
                } else {
                    kept_val
                };
                if self.can_certify_lb
                    && let Some(db) = dual_bound
                    && db.is_finite()
                {
                    let raw_lb = if db > 0.0 {
                        (db * self.pending_unit).next_down().max(0.0)
                    } else {
                        0.0
                    };
                    if let Some(slot) = self.level_lower_bounds.get_mut(self.depth) {
                        *slot = Some(raw_lb);
                    }
                    let gap_tol = FEASIBLE_SLACK * kept_scaled.abs().max(db.abs()).max(1.0);
                    if !kept_scaled.is_finite() || db < kept_scaled - gap_tol {
                        self.solver_within_tol = false;
                    }
                } else {
                    self.solver_within_tol = false;
                }

                let pin_entries: Vec<(usize, f64)> = self
                    .pending_objective
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v != 0.0)
                    .collect();
                let pinned = if !pin_entries.is_empty() && opt_value.is_finite() {
                    let anchor = if kept_scaled.is_finite() {
                        opt_value.max(kept_scaled)
                    } else {
                        opt_value
                    };
                    let hi = anchor + FEASIBLE_SLACK * anchor.abs().max(1.0);
                    let row_idx = self.push_extra_row(&pin_entries, f64::NEG_INFINITY, hi);
                    Some((row_idx, self.pending_unit))
                } else {
                    None
                };
                self.pinned_levels.push(pinned);
                self.depth += 1;
                self.phase = MilpPhase::StartLevel;
                Ok(())
            }
            MilpPhase::FallbackFeasible => {
                self.kept_choices = Some(pruned);
                self.kept_cost = Some(cand_cost);
                self.solver_within_tol = false;
                self.phase = MilpPhase::Done;
                Ok(())
            }
            _ => Err(AlgebraError::ExtractionFailed(
                "submit_solution called in invalid MILP phase".into(),
            )),
        }
    }

    /// Finalizes the MILP session into verified `chosen_by_class` + exact cost/work + certification
    /// flags without invoking legacy string-based `ExtractedTermArena` reconstruction.
    pub fn finish_choices(
        &mut self,
        require_solver_tol: bool,
        require_exact_certified: bool,
    ) -> Result<ResolvedMilpChoices, AlgebraError> {
        if self.pending_step.is_some() {
            return Err(AlgebraError::ExtractionFailed(
                "MilpSession::finish called with an unanswered pending MILP step".into(),
            ));
        }
        if self.phase != MilpPhase::Done {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::finish called before MILP completion (phase={:?}, depth={}/{})",
                self.phase, self.depth, self.base.num_levels
            )));
        }
        let opt_choices = self.kept_choices.clone().ok_or_else(|| {
            AlgebraError::ExtractionFailed(
                "MilpSession::finish called without a verified solved MILP assignment".into(),
            )
        })?;
        let (pruned_opt, opt_cost) = self.price_choices_exact(&opt_choices)?;

        // In checked mode, even a feasible strictly cheaper incumbent immediately proves greedy is dearer.
        if self.checked && self.greedy_cost.is_dearer_than(&opt_cost) {
            return Err(AlgebraError::GreedyDearerThanExact {
                greedy: self.greedy_cost.levels[0].valued(),
                exact: opt_cost.levels[0].valued(),
            });
        }
        if require_solver_tol && !self.solver_within_tol {
            return Err(AlgebraError::ExtractionFailed(
                "MILP session completed with feasible incumbent only; solver dual bounds did not converge within tolerance".into(),
            ));
        }

        if let Some(ref spec) = self.region_spec {
            if self.exact {
                let (w, sw, me, se) = sum_chosen_work(
                    &self.extract_graph,
                    &self.region_works,
                    &pruned_opt,
                    self.root_class,
                    self.carry_mode,
                )?;
                let exact_cost = spec.summed_work_to_cost(&w, &sw, me, se);
                let certified_global =
                    self.verify_returned_dag_globally_optimal(&pruned_opt, &exact_cost, &opt_cost)?;
                if require_exact_certified && !certified_global {
                    return Err(AlgebraError::ExtractionFailed(
                        "MILP returned DAG is not exact-certified globally optimal".into(),
                    ));
                }
                return Ok(ResolvedMilpChoices {
                    chosen_by_class: pruned_opt,
                    total_cost: exact_cost,
                    total_work: w,
                    total_seq_work: sw,
                    total_extra: me + se,
                    solver_within_tol: self.solver_within_tol,
                    certified_global,
                    certified_lower_bounds: self.level_lower_bounds.clone(),
                });
            }
            let certified_global = self.verify_returned_dag_globally_optimal(
                &self.greedy_result.chosen_by_class,
                &self.greedy_cost,
                &opt_cost,
            )?;
            if require_exact_certified && !certified_global {
                return Err(AlgebraError::ExtractionFailed(
                    "retained greedy DAG is not exact-certified globally optimal".into(),
                ));
            }
            return Ok(ResolvedMilpChoices {
                chosen_by_class: self.greedy_result.chosen_by_class.clone(),
                total_cost: self.greedy_cost.clone(),
                total_work: self.greedy_work.clone(),
                total_seq_work: self.greedy_seq_work.clone(),
                total_extra: self.greedy_extra,
                solver_within_tol: self.solver_within_tol,
                certified_global,
                certified_lower_bounds: self.level_lower_bounds.clone(),
            });
        }

        // Chunk derivation mode (`linear_scan.derive`): certify ONLY the actual returned chunk DAG!
        let certified_global = self.verify_returned_dag_globally_optimal(
            &self.greedy_result.chosen_by_class,
            &self.greedy_cost,
            &opt_cost,
        )?;
        if require_exact_certified && !certified_global {
            return Err(AlgebraError::ExtractionFailed(
                "retained chunk greedy DAG is not exact-certified globally optimal".into(),
            ));
        }
        Ok(ResolvedMilpChoices {
            chosen_by_class: self.greedy_result.chosen_by_class.clone(),
            total_cost: self.greedy_cost.clone(),
            total_work: self.greedy_work.clone(),
            total_seq_work: Work::default(),
            total_extra: 0.0,
            solver_within_tol: self.solver_within_tol,
            certified_global,
            certified_lower_bounds: self.level_lower_bounds.clone(),
        })
    }

    fn finish_inner(
        &mut self,
        require_solver_tol: bool,
        require_exact_certified: bool,
    ) -> Result<ResolvedMilpOutcome, AlgebraError> {
        let resolved = self.finish_choices(require_solver_tol, require_exact_certified)?;
        let mut chosen_nodes: Vec<usize> = resolved.chosen_by_class.values().copied().collect();
        chosen_nodes.sort_unstable();
        chosen_nodes.dedup();
        let res = ExtractionResult {
            chosen_by_class: resolved.chosen_by_class,
            chosen_nodes,
            total_cost: resolved.total_cost.clone(),
        };
        let arena = reconstruct_term_dag(&self.extract_graph, self.root_class, &res)
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed("MILP DAG reconstruction failed".into())
            })?;
        if let Some(ref spec) = self.region_spec {
            let _ = validate_extracted_term_arena(&arena, spec, None)?;
        } else {
            let _ = validate_extracted_chunk_arena(&arena)?;
        }
        Ok(ResolvedMilpOutcome {
            arena,
            total_cost: resolved.total_cost,
            total_work: resolved.total_work,
            total_seq_work: resolved.total_seq_work,
            total_extra: resolved.total_extra,
            solver_within_tol: resolved.solver_within_tol,
            certified_global: resolved.certified_global,
            certified_lower_bounds: resolved.certified_lower_bounds,
        })
    }

    /// Finalizes the MILP session, enforcing complete level resolution, numerical solver dual-bound
    /// convergence within `FEASIBLE_SLACK` (rejecting feasible-only replies), `Dearer` on `checked`
    /// mode, and honestly reporting independent exact global certification in `outcome.certified_global`.
    pub fn finish(&mut self) -> Result<ResolvedMilpOutcome, AlgebraError> {
        self.finish_inner(true, false)
    }

    /// Finalizes the MILP session requiring an independent pure-Rust exact global optimality proof
    /// for the exact returned DAG (`outcome.certified_global == true`).
    pub fn finish_certified(&mut self) -> Result<ResolvedMilpOutcome, AlgebraError> {
        self.finish_inner(true, true)
    }

    /// Finalizes the MILP session returning the best verified feasible DAG and explicitly
    /// reporting `outcome.solver_within_tol` and `outcome.certified_global`.
    pub fn finish_feasible(&mut self) -> Result<ResolvedMilpOutcome, AlgebraError> {
        self.finish_inner(false, false)
    }
}
