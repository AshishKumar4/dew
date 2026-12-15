//! Native in-process `egglog` saturation engine with `rayon` parallel multi-region execution.
//!
//! Replaces Python `dew.algebra.engine` and `_bind.py` per-term FFI overhead:
//! - Maintains a thread-local prepared-`EGraph` pool (`(push)`/`(pop)`, matching `engine.fresh_graph`)
//!   so rulesets are parsed and compiled once per `rayon` worker thread rather than per region,
//! - Checks node growth via `(print-size)` (`CommandOutput::PrintAllFunctionsSize`) and fixpoint via
//!   `CommandOutput::RunSchedule(report)` (`report.updated`), never serializing per iteration,
//! - Extracts directly from in-memory `SerializeOutput.egraph` without JSON or Python callbacks,
//! - Saturates independent program windows concurrently across CPU cores via `rayon`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

use egglog::{CommandOutput, EGraph, SerializeConfig};
use rayon::prelude::*;
use thiserror::Error;

use crate::ast::RulesetSpec;
use crate::extract::{
    ExactExtraction, ExtractGraph, ExtractedTermArena, ExtractionResult, FEASIBLE_SLACK, Level,
    MultiLevelCost, SparseMilpBase, extract_exact_dag_with, extract_greedy_dag,
    extract_greedy_dag_with, extract_multiple_with, prune_and_check_acyclic, reconstruct_term_dag,
};
use crate::pricing::{
    ChunkPriceSpec, EGraphFactTables, PriceSchedule, RegionPriceSpec, build_extract_graph_with,
    build_extract_graph_with_map, build_priced_chunk_graph, build_priced_extract_graph,
    build_priced_extract_graph_with_works, bundle_element_classes, chunk_critical_path_work,
    extract_fact_tables, sum_chosen_work,
};
use crate::rules::{carry_rulesets, declare_term_language, facts_ruleset, sourced_rulesets};
use crate::scan_rules::{
    ChunkSpec, chunk_rulesets, chunk_stateful_ruleset, declare_chunk_language,
    declare_token_language, token_affine_ruleset,
};
use rime_facts::work::Work;

/// Canonical immutable built-in `RulesetSpec` catalogue initialized once per process (zero per-call
/// rebuilding or cloning of rulesets on pooled-header hits).
static CANONICAL_RULESETS: OnceLock<Vec<RulesetSpec>> = OnceLock::new();

fn canonical_catalogue() -> &'static [RulesetSpec] {
    CANONICAL_RULESETS.get_or_init(|| {
        let mut all = sourced_rulesets();
        let (carrying, carried) = carry_rulesets();
        all.push(carrying);
        all.push(carried);
        all
    })
}

/// Resolves active built-in `RulesetSpec` references by name/egglog_id with zero cloning.
fn resolve_ruleset_refs(names: &[String]) -> Result<Vec<&'static RulesetSpec>, AlgebraError> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let all = canonical_catalogue();
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let found = all
            .iter()
            .find(|r| r.name == name.as_str() || r.egglog_id == name.as_str())
            .ok_or_else(|| AlgebraError::UnknownRuleset(name.clone()))?;
        out.push(found);
    }
    Ok(out)
}

/// Number of push/pop saturation leases served by one prepared `EGraph` before rebuilding
/// (matches `dew.algebra.engine.BLOCKS_HELD`).
const BLOCKS_HELD: usize = 64;

/// Maximum distinct ruleset configurations kept warm per worker thread (`engine.IDLE_HELD`).
const IDLE_HELD: usize = 8;

struct PreparedLease {
    key: Vec<String>,
    egraph: EGraph,
    served: usize,
}

thread_local! {
    static THREAD_EGRAPH_POOL: RefCell<Vec<PreparedLease>> = const { RefCell::new(Vec::new()) };
}

/// Derived saturation budget (`engine.Saturation`): nodes at `growth` per equation and iterations
/// at `depth` per longest chain level, each at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Saturation {
    pub growth: usize,
    pub depth: usize,
}

pub const DEFAULT_SATURATION: Saturation = Saturation {
    growth: 64,
    depth: 4,
};

#[derive(Debug, Error)]
pub enum AlgebraError {
    #[error("invalid saturation limits: growth={growth}, depth={depth} (both must be >= 1)")]
    InvalidSaturation { growth: usize, depth: usize },
    #[error("unknown ruleset {0:?}")]
    UnknownRuleset(String),
    #[error("egglog execution failed: {0}")]
    Egglog(String),
    #[error("extraction found no valid acyclic DAG for root {0:?}")]
    ExtractionFailed(String),
    #[error("greedy extraction priced {greedy:.6e} above exact optimum {exact:.6e}")]
    GreedyDearerThanExact { greedy: f64, exact: f64 },
}

impl Saturation {
    pub fn new(growth: usize, depth: usize) -> Result<Self, AlgebraError> {
        if growth < 1 || depth < 1 {
            return Err(AlgebraError::InvalidSaturation { growth, depth });
        }
        Ok(Self { growth, depth })
    }

    pub const fn limits(self, equations: usize, chain_depth: usize) -> (usize, usize) {
        let eq_n = if equations == 0 { 1 } else { equations };
        let dep_n = if chain_depth == 0 { 1 } else { chain_depth };
        (self.growth * eq_n, self.depth * dep_n)
    }
}

/// Input specification for one region saturation run.
#[derive(Debug, Clone)]
pub struct RegionSaturationInput {
    /// Egglog program fragment declaring this region's terms, facts, and `(let root ...)`.
    pub region_program: String,
    /// Number of equations in the region (used to derive node limit).
    pub equations: usize,
    /// Longest dependency chain depth in the region (used to derive iteration limit).
    pub depth: usize,
    /// Active ruleset names in saturation order (e.g. `["identities", "contracted", "linear", "joined"]`).
    pub admitted_rulesets: Vec<String>,
    /// Optional runtime-declared extra rulesets `(display_name, egglog_id, egglog_source)`
    /// (for test/dynamic rulesets registered via `rules.register`; never mixed into persistent store keys).
    pub extra_rulesets: Vec<(String, String, String)>,
    /// Derived saturation scaling parameters.
    pub saturation: Saturation,
}

/// Telemetry report matching `engine.AlgebraReport`.
#[derive(Debug, Clone)]
pub struct SaturationReport {
    pub equations: usize,
    pub admitted: Vec<String>,
    pub fired: BTreeMap<String, usize>,
    pub node_limit: usize,
    pub iter_limit: usize,
    pub iterations: usize,
    pub nodes: usize,
    pub limited: bool,
}

/// Output of one native Rust `egglog` saturation + in-memory serialized e-graph snapshot.
#[derive(Debug, Clone)]
pub struct SaturatedRegion {
    pub report: SaturationReport,
    /// Serialized e-graph node count (`egraph.nodes.len()`).
    pub serialized_nodes: usize,
    /// Serialized e-graph class count.
    pub serialized_classes: usize,
    /// Dense extraction graph ready for `extract_greedy_dag` / `extract_exact_dag`.
    pub extract_graph: ExtractGraph,
    /// Class index of the root term inside `extract_graph` (if present).
    pub root_class: Option<usize>,
}

/// Looks up active `RulesetSpec` definitions by registered name across all `Term` rulesets
/// (program-pass, `undifferentiated extrema`, `carrying`, and `carried`).
pub fn resolve_rulesets(names: &[String]) -> Result<Vec<RulesetSpec>, AlgebraError> {
    Ok(resolve_ruleset_refs(names)?.into_iter().cloned().collect())
}

/// Takes a thread-local prepared `EGraph` lease keyed by exact header hash + active ruleset IDs.
fn take_prepared_custom_lease(
    header_key: String,
    build_header: impl FnOnce() -> String,
) -> Result<PreparedLease, AlgebraError> {
    let key = vec![header_key];
    let cached = THREAD_EGRAPH_POOL.with(|pool| {
        let mut guard = pool.borrow_mut();
        guard
            .iter()
            .position(|lease| lease.key == key)
            .map(|idx| guard.remove(idx))
    });
    if let Some(lease) = cached {
        return Ok(lease);
    }
    let header = build_header();
    let mut egraph = EGraph::default();
    egraph
        .parse_and_run_program(None, &header)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    Ok(PreparedLease {
        key,
        egraph,
        served: 0,
    })
}

/// Runs a custom language header + fact schedule + ruleset sequence (`derive`, `derive_moments`,
/// `carry`, `Token`/`Affine`, `Chunk`) through the pooled thread-local `EGraph` engine.
pub fn run_custom_saturation(
    header: &str,
    facts_schedule: &str,
    ruleset_ids: &[(&str, &str)],
    region_program: &str,
    equations: usize,
    depth: usize,
    saturation: Saturation,
) -> Result<(egglog::SerializeOutput, SaturationReport), AlgebraError> {
    let header_key = blake3::hash(header.as_bytes()).to_hex().to_string();
    let lease = take_prepared_custom_lease(header_key, || header.to_owned())?;
    let (ser, _before, rep) = run_saturation_on_lease(
        lease,
        facts_schedule,
        true,
        ruleset_ids,
        region_program,
        equations,
        depth,
        saturation,
        None,
        None,
    )?;
    Ok((ser, rep))
}

type BeforePrice = (MultiLevelCost, Work, f64);

#[allow(clippy::too_many_arguments)]
fn run_saturation_on_lease(
    mut lease: PreparedLease,
    facts_schedule: &str,
    always_run_facts: bool,
    ruleset_ids: &[(&str, &str)],
    region_program: &str,
    equations: usize,
    depth: usize,
    saturation: Saturation,
    before_price_spec: Option<&RegionPriceSpec>,
    root_name: Option<&str>,
) -> Result<(egglog::SerializeOutput, Option<BeforePrice>, SaturationReport), AlgebraError> {
    let (node_limit, iter_limit) = saturation.limits(equations, depth);

    lease
        .egraph
        .parse_and_run_program(None, "(push)")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

    let run_result =
        (|| -> Result<(egglog::SerializeOutput, Option<BeforePrice>, SaturationReport), AlgebraError> {
            lease
                .egraph
                .parse_and_run_program(None, region_program)
                .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
            if !facts_schedule.is_empty() {
                lease
                    .egraph
                    .parse_and_run_program(None, facts_schedule)
                    .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
            }

            let before_price = if let Some(spec) = before_price_spec {
                let pre_ser = lease.egraph.serialize(SerializeConfig::default());
                let pre_tables = extract_fact_tables(&pre_ser.egraph);
                let (pre_graph, pre_root, _, pre_works) =
                    build_priced_extract_graph_with_works(&pre_ser.egraph, &pre_tables, spec, root_name)
                        .map_err(AlgebraError::ExtractionFailed)?;
                pre_root.and_then(|r| {
                    extract_greedy_dag_with(&pre_graph, r, |nodes| {
                        spec.sum_nodes_to_cost(&pre_works, nodes)
                    })
                    .map(|res| {
                        let (w, seq_w, main_ex, seq_ex) = sum_chosen_work(
                            &pre_graph,
                            &pre_works,
                            &res.chosen_by_class,
                            r,
                            spec.schedule == PriceSchedule::Carry,
                        );
                        let cost = spec.summed_work_to_cost(&w, &seq_w, main_ex, seq_ex);
                        (cost, w, main_ex + seq_ex)
                    })
                })
            } else {
                None
            };

            let (fired, iterations, limited) = run_saturation_loop(
                &mut lease.egraph,
                facts_schedule,
                always_run_facts,
                ruleset_ids,
                node_limit,
                iter_limit,
            )?;

            let serialized = lease.egraph.serialize(SerializeConfig::default());
            let nodes = total_table_rows(&mut lease.egraph)?;
            let report = SaturationReport {
                equations,
                admitted: ruleset_ids.iter().map(|&(n, _)| n.to_string()).collect(),
                fired,
                node_limit,
                iter_limit,
                iterations,
                nodes,
                limited,
            };
            Ok((serialized, before_price, report))
        })();

    if run_result.is_ok()
        && lease.egraph.parse_and_run_program(None, "(pop)").is_ok()
    {
        return_prepared_lease(lease);
    }

    run_result
}

fn run_saturation_loop(
    egraph: &mut EGraph,
    facts_schedule: &str,
    always_run_facts: bool,
    ruleset_ids: &[(&str, &str)],
    node_limit: usize,
    iter_limit: usize,
) -> Result<(BTreeMap<String, usize>, usize, bool), AlgebraError> {
    let mut fired: BTreeMap<String, usize> = BTreeMap::new();
    for &(name, _) in ruleset_ids {
        fired.insert(name.to_string(), 0);
    }
    let mut iterations = 0usize;
    let mut limited = false;
    let mut facts_settled = true;
    if !ruleset_ids.is_empty() {
        loop {
            let cur_rows = total_table_rows(egraph)?;
            if iterations == iter_limit || cur_rows > node_limit {
                limited = true;
                break;
            }
            let mut updated = false;
            for &(name, egglog_id) in ruleset_ids {
                if (always_run_facts || !facts_settled) && !facts_schedule.is_empty() {
                    egraph
                        .parse_and_run_program(None, facts_schedule)
                        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
                }
                let cmd = format!("(run-schedule (run {egglog_id}))");
                let outputs = egraph
                    .parse_and_run_program(None, &cmd)
                    .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
                let mut rs_updated = false;
                let mut rs_matches = 0usize;
                for out in &outputs {
                    if let CommandOutput::RunSchedule(rep) = out {
                        if rep.updated {
                            rs_updated = true;
                        }
                        for &cnt in rep.num_matches_per_rule.values() {
                            rs_matches += cnt;
                        }
                    }
                }
                if let Some(entry) = fired.get_mut(name) {
                    *entry += rs_matches;
                }
                updated = updated || rs_updated;
                facts_settled = !rs_updated;
            }
            iterations += 1;
            if !updated {
                break;
            }
        }
        if (always_run_facts || !facts_settled) && !facts_schedule.is_empty() {
            egraph
                .parse_and_run_program(None, facts_schedule)
                .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        }
    }
    Ok((fired, iterations, limited))
}

/// Complete end-to-end extraction output: reconstructed shared DAG (`ExtractedTermArena`),
/// optional pre-saturation cost/work (`before_cost`, `before_work`), optional stable-risk
/// extraction (`stable_arena`), optional bundle-level and per-root variant arenas (`error.py`),
/// exact multi-level cost, and exact aggregated `Work` (preserving unpriced fields for `cost.cheaper`).
#[derive(Debug, Clone)]
pub struct ExtractedRegionResult {
    pub report: SaturationReport,
    pub before_cost: Option<MultiLevelCost>,
    pub before_work: Option<Work>,
    pub total_cost: MultiLevelCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
    pub arena: ExtractedTermArena,
    pub stable_arena: Option<(ExtractedTermArena, MultiLevelCost)>,
    pub variant_arenas: Vec<(ExtractedTermArena, MultiLevelCost)>,
    pub per_root_variants: Vec<Vec<(ExtractedTermArena, MultiLevelCost)>>,
    pub serialized_nodes: usize,
    pub serialized_classes: usize,
}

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

/// Final resolved output from `MilpSession::finish`.
#[derive(Debug, Clone)]
pub struct ResolvedMilpOutcome {
    pub arena: ExtractedTermArena,
    pub total_cost: MultiLevelCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MilpPhase {
    StartLevel,
    InfProbe,
    AfterInfProbe,
    LevelSolve,
    FallbackFeasible,
    Done,
}

/// Native Rust lexicographic MILP session owning 100% of level objective/constraint construction,
/// solution reachability/acyclicity validation, exact reachable-DAG pricing (identical to greedy
/// and B&B), `Dearer` enforcement, and `ExtractedTermArena` reconstruction.
///
/// The thin Python seam ONLY passes each `MilpStepProblem`'s CSR arrays to HiGHS (`_solved`) and
/// feeds `(opt_value, sol)` back into `submit_solution`.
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
    base: SparseMilpBase,
    extra_row_data: Vec<f64>,
    extra_row_indices: Vec<i32>,
    extra_row_indptr: Vec<i32>,
    extra_row_lower: Vec<f64>,
    extra_row_upper: Vec<f64>,
    var_upper: Vec<f64>,
    depth: usize,
    phase: MilpPhase,
    pending_inf_cols: Vec<usize>,
    pending_objective: Vec<f64>,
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
    ) -> Self {
        let carry_mode = region_spec.schedule == PriceSchedule::Carry;
        let var_upper = base.var_upper.clone();
        Self {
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
            extra_row_data: Vec::new(),
            extra_row_indices: Vec::new(),
            extra_row_indptr: vec![0],
            extra_row_lower: Vec::new(),
            extra_row_upper: Vec::new(),
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            kept_choices: None,
            kept_cost: None,
        }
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
    ) -> Self {
        let var_upper = base.var_upper.clone();
        Self {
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
            extra_row_data: Vec::new(),
            extra_row_indices: Vec::new(),
            extra_row_indptr: vec![0],
            extra_row_lower: Vec::new(),
            extra_row_upper: Vec::new(),
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            kept_choices: None,
            kept_cost: None,
        }
    }

    fn push_extra_row(&mut self, entries: &[(usize, f64)], low: f64, high: f64) {
        for &(col, val) in entries {
            self.extra_row_indices.push(col as i32);
            self.extra_row_data.push(val);
        }
        self.extra_row_indptr.push(self.extra_row_indices.len() as i32);
        self.extra_row_lower.push(low);
        self.extra_row_upper.push(high);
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
        let mut integrality = vec![0.0; self.base.width];
        for v in &mut integrality[..num_nodes] {
            *v = 1.0;
        }
        MilpStepProblem {
            width: self.base.width,
            cost_vec,
            row_data,
            row_indices,
            row_indptr,
            row_lower,
            row_upper,
            integrality,
            var_lower: vec![0.0; self.base.width],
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
        let cost = if let Some(ref spec) = self.region_spec {
            spec.sum_nodes_to_cost(&self.region_works, &chosen_nodes)
        } else if let Some(ref cspec) = self.chunk_spec {
            cspec.sum_nodes_to_cost(&self.chunk_works, &chosen_nodes)
        } else {
            self.extract_graph.price_chosen(&chosen_nodes)
        };
        Ok((pruned, cost))
    }

    fn decode_mask_choices(&self, sol: &[f64]) -> Result<BTreeMap<usize, usize>, AlgebraError> {
        let num_nodes = self.base.candidate_node_ids.len();
        if sol.len() < num_nodes {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution length {} smaller than candidate count {num_nodes}",
                sol.len()
            )));
        }
        let mut out = BTreeMap::new();
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            if sol[col] > 0.5 {
                let owner = self.extract_graph.nodes[nid].owner;
                out.insert(owner, nid);
            }
        }
        Ok(out)
    }

    /// Returns the next sparse CSR MILP problem to pass to HiGHS, or `None` when complete.
    pub fn next_step(&mut self) -> Option<MilpStepProblem> {
        loop {
            if self.phase == MilpPhase::Done {
                return None;
            }
            if self.depth >= self.base.num_levels {
                if self.kept_choices.is_none() {
                    self.phase = MilpPhase::FallbackFeasible;
                    return Some(self.build_step_problem(vec![0.0; self.base.width]));
                }
                self.phase = MilpPhase::Done;
                return None;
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
                    let lvl = &self.extract_graph.nodes[nid].cost.levels[depth];
                    if lvl.valued().is_infinite() {
                        inf_cols.push(col);
                    }
                }
                if !inf_cols.is_empty() {
                    let mut inf_obj = vec![0.0; self.base.width];
                    for &col in &inf_cols {
                        inf_obj[col] = 1.0;
                    }
                    self.pending_inf_cols = inf_cols;
                    self.phase = MilpPhase::InfProbe;
                    return Some(self.build_step_problem(inf_obj));
                }
            }

            // Scale level `depth` in units of `greedy_cost`'s level value (matching `extract.py:338`)
            // so picosecond / nanosecond TPU levels and large byte/FLOP levels are both O(1.0) in
            // HiGHS rather than tripping HiGHS `small_matrix_value` / primal feasibility tolerances.
            let unit = self.greedy_cost.levels.get(depth).map_or(1.0, |lvl| {
                let base = lvl.summed.iter().copied().fold(lvl.peak, f64::max);
                let add = if lvl.added.is_finite() { lvl.added } else { 0.0 };
                base + add
            });
            let scale = if unit > 0.0 && unit.is_finite() {
                1.0 / unit
            } else {
                1.0
            };

            // Build level `depth` objective and bounding constraints natively in Rust.
            let mut objective = vec![0.0; self.base.width];
            let mut n_summed = 0usize;
            for &nid in &self.base.candidate_node_ids {
                n_summed = n_summed.max(self.extract_graph.nodes[nid].cost.levels[depth].summed.len());
            }
            let mut summed_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_summed];
            let mut has_peak = false;
            let mut peak_rows: Vec<(usize, f64)> = Vec::new();

            for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
                if self.var_upper[col] <= 0.0 {
                    continue;
                }
                let lvl = &self.extract_graph.nodes[nid].cost.levels[depth];
                if lvl.added != 0.0 && lvl.added.is_finite() {
                    objective[col] += lvl.added * scale;
                }
                for (s_idx, &val) in lvl.summed.iter().enumerate() {
                    if val != 0.0 && val.is_finite() {
                        summed_rows[s_idx].push((col, -val * scale));
                    }
                }
                if lvl.peak != 0.0 && lvl.peak.is_finite() {
                    has_peak = true;
                    peak_rows.push((col, -lvl.peak * scale));
                }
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
            }

            self.pending_objective = objective.clone();
            self.phase = MilpPhase::LevelSolve;
            return Some(self.build_step_problem(objective));
        }
    }

    /// Consumes the solver output `(opt_value, sol)` for the current `MilpStepProblem`.
    pub fn submit_solution(&mut self, opt_value: f64, sol: &[f64]) -> Result<(), AlgebraError> {
        if sol.len() != self.base.width {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution width mismatch: expected {}, got {}",
                self.base.width,
                sol.len()
            )));
        }
        match self.phase {
            MilpPhase::InfProbe => {
                if opt_value > 0.5 {
                    if self.kept_choices.is_none() {
                        let raw = self.decode_mask_choices(sol)?;
                        let (pruned, cost) = self.price_choices_exact(&raw)?;
                        self.kept_choices = Some(pruned);
                        self.kept_cost = Some(cost);
                    }
                    self.pending_inf_cols.clear();
                    self.depth += 1;
                    self.phase = MilpPhase::StartLevel;
                } else {
                    for &col in &self.pending_inf_cols {
                        self.var_upper[col] = 0.0;
                    }
                    self.pending_inf_cols.clear();
                    self.phase = MilpPhase::AfterInfProbe;
                }
                Ok(())
            }
            MilpPhase::LevelSolve => {
                let raw = self.decode_mask_choices(sol)?;
                let (pruned, cand_cost) = self.price_choices_exact(&raw)?;
                if let Some(ref prev) = self.kept_cost {
                    let prev_prefix = MultiLevelCost {
                        levels: prev.levels[..self.depth.min(prev.levels.len())].to_vec(),
                    };
                    let cand_prefix = MultiLevelCost {
                        levels: cand_cost.levels[..self.depth.min(cand_cost.levels.len())].to_vec(),
                    };
                    if cand_prefix.cmp_exact(&prev_prefix) == std::cmp::Ordering::Greater {
                        self.phase = MilpPhase::Done;
                        return Ok(());
                    }
                }
                self.kept_choices = Some(pruned);
                self.kept_cost = Some(cand_cost);

                let pin_entries: Vec<(usize, f64)> = self
                    .pending_objective
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v != 0.0)
                    .collect();
                if !pin_entries.is_empty() && opt_value.is_finite() {
                    let hi = opt_value + FEASIBLE_SLACK * opt_value.abs().max(1.0);
                    self.push_extra_row(&pin_entries, f64::NEG_INFINITY, hi);
                }
                self.depth += 1;
                self.phase = MilpPhase::StartLevel;
                Ok(())
            }
            MilpPhase::FallbackFeasible => {
                let raw = self.decode_mask_choices(sol)?;
                let (pruned, cand_cost) = self.price_choices_exact(&raw)?;
                self.kept_choices = Some(pruned);
                self.kept_cost = Some(cand_cost);
                self.phase = MilpPhase::Done;
                Ok(())
            }
            _ => Err(AlgebraError::ExtractionFailed(
                "submit_solution called without a pending MILP step".into(),
            )),
        }
    }

    /// Finalizes the MILP session, enforcing `Dearer` on `checked` mode and reconstructing the
    /// verified `ExtractedTermArena` natively in Rust.
    pub fn finish(&mut self) -> Result<ResolvedMilpOutcome, AlgebraError> {
        let opt_choices = self
            .kept_choices
            .clone()
            .unwrap_or_else(|| self.greedy_result.chosen_by_class.clone());
        let (pruned_opt, opt_cost) = self.price_choices_exact(&opt_choices)?;

        if let Some(ref spec) = self.region_spec {
            if self.exact {
                let (w, sw, me, se) = sum_chosen_work(
                    &self.extract_graph,
                    &self.region_works,
                    &pruned_opt,
                    self.root_class,
                    self.carry_mode,
                );
                let exact_cost = spec.summed_work_to_cost(&w, &sw, me, se);
                let mut chosen_nodes: Vec<usize> = pruned_opt.values().copied().collect();
                chosen_nodes.sort_unstable();
                chosen_nodes.dedup();
                let res = ExtractionResult {
                    chosen_by_class: pruned_opt,
                    chosen_nodes,
                    total_cost: exact_cost.clone(),
                };
                let arena = reconstruct_term_dag(&self.extract_graph, self.root_class, &res)
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("MILP exact DAG reconstruction failed".into())
                    })?;
                return Ok(ResolvedMilpOutcome {
                    arena,
                    total_cost: exact_cost,
                    total_work: w,
                    total_seq_work: sw,
                    total_extra: me + se,
                });
            }
            if self.checked && self.greedy_cost.is_dearer_than(&opt_cost) {
                return Err(AlgebraError::GreedyDearerThanExact {
                    greedy: self.greedy_cost.levels[0].valued(),
                    exact: opt_cost.levels[0].valued(),
                });
            }
            let arena =
                reconstruct_term_dag(&self.extract_graph, self.root_class, &self.greedy_result)
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed(
                            "retained greedy DAG reconstruction failed".into(),
                        )
                    })?;
            return Ok(ResolvedMilpOutcome {
                arena,
                total_cost: self.greedy_cost.clone(),
                total_work: self.greedy_work.clone(),
                total_seq_work: self.greedy_seq_work.clone(),
                total_extra: self.greedy_extra,
            });
        }

        // Chunk derivation mode (`linear_scan.derive`): always checked vs exact optimum.
        if self.checked && self.greedy_cost.is_dearer_than(&opt_cost) {
            return Err(AlgebraError::GreedyDearerThanExact {
                greedy: self.greedy_cost.levels[0].valued(),
                exact: opt_cost.levels[0].valued(),
            });
        }
        let arena =
            reconstruct_term_dag(&self.extract_graph, self.root_class, &self.greedy_result)
                .ok_or_else(|| {
                    AlgebraError::ExtractionFailed("chunk greedy DAG reconstruction failed".into())
                })?;
        Ok(ResolvedMilpOutcome {
            arena,
            total_cost: self.greedy_cost.clone(),
            total_work: self.greedy_work.clone(),
            total_seq_work: Work::default(),
            total_extra: 0.0,
        })
    }
}

/// Outcome of end-to-end extraction: either completely solved in pure Rust (`Complete`) or
/// explicitly returning a stateful native `MilpSession` (`NeedsExternalMilp`) with zero silent
/// fallback and zero duplicated Python MILP/pricing/reconstruction logic.
#[derive(Debug, Clone)]
pub enum ExtractedRegionOutcome {
    Complete(ExtractedRegionResult),
    NeedsExternalMilp {
        report: SaturationReport,
        before_cost: Option<MultiLevelCost>,
        before_work: Option<Work>,
        milp_session: Box<MilpSession>,
        serialized_nodes: usize,
        serialized_classes: usize,
    },
}

/// Shared single-source extractor from a serialized e-graph + fact tables + price spec.
#[allow(clippy::too_many_arguments)]
pub fn extract_from_serialized(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    report: SaturationReport,
    before_price: Option<BeforePrice>,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
    exact: bool,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    also_extract_stable: bool,
    per_root_variants: usize,
) -> Result<ExtractedRegionOutcome, AlgebraError> {
    let (before_cost, before_work) = match before_price {
        Some((bc, bw, _)) => (Some(bc), Some(bw)),
        None => (None, None),
    };
    let carry_mode = price_spec.schedule == PriceSchedule::Carry;
    let (extract_graph, root_opt, class_map, node_works) =
        build_priced_extract_graph_with_works(ser_eg, tables, price_spec, root_name)
            .map_err(AlgebraError::ExtractionFailed)?;
    let serialized_nodes = ser_eg.nodes.len();
    let serialized_classes = class_map.len();
    let root_cls = root_opt
        .ok_or_else(|| AlgebraError::ExtractionFailed("missing TermBundle root".into()))?;
    let chosen = if exact {
        match extract_exact_dag_with(&extract_graph, root_cls, exact_step_budget, None, |nodes| {
            price_spec.sum_nodes_to_cost(&node_works, nodes)
        })
        .ok_or_else(|| AlgebraError::ExtractionFailed("exact extraction returned None".into()))?
        {
            ExactExtraction::Solved(res) => res,
            ExactExtraction::NeedsExternalMilp {
                greedy_fallback,
                milp,
            } => {
                let (greedy_work, greedy_seq_work, greedy_main_ex, greedy_seq_ex) = sum_chosen_work(
                    &extract_graph,
                    &node_works,
                    &greedy_fallback.chosen_by_class,
                    root_cls,
                    carry_mode,
                );
                let greedy_cost = price_spec.summed_work_to_cost(
                    &greedy_work,
                    &greedy_seq_work,
                    greedy_main_ex,
                    greedy_seq_ex,
                );
                let session = MilpSession::new_region(
                    extract_graph,
                    node_works,
                    price_spec.clone(),
                    root_cls,
                    true,
                    checked,
                    greedy_fallback,
                    greedy_cost,
                    greedy_work,
                    greedy_seq_work,
                    greedy_main_ex + greedy_seq_ex,
                    milp,
                );
                return Ok(ExtractedRegionOutcome::NeedsExternalMilp {
                    report,
                    before_cost,
                    before_work,
                    milp_session: Box::new(session),
                    serialized_nodes,
                    serialized_classes,
                });
            }
        }
    } else {
        let greedy = extract_greedy_dag_with(&extract_graph, root_cls, |nodes| {
            price_spec.sum_nodes_to_cost(&node_works, nodes)
        })
        .ok_or_else(|| AlgebraError::ExtractionFailed("greedy extraction returned None".into()))?;
        if checked {
            // Pass the ACTUAL checked greedy candidate into `extract_exact_dag_with` so both
            // B&B and any external MILP compare against and retain THIS exact candidate.
            match extract_exact_dag_with(
                &extract_graph,
                root_cls,
                exact_step_budget,
                Some(greedy.clone()),
                |nodes| price_spec.sum_nodes_to_cost(&node_works, nodes),
            )
            .ok_or_else(|| AlgebraError::ExtractionFailed("oracle exact check returned None".into()))?
            {
                ExactExtraction::Solved(opt) => {
                    let opt_cost = price_spec.sum_nodes_to_cost(&node_works, &opt.chosen_nodes);
                    if greedy.total_cost.is_dearer_than(&opt_cost) {
                        return Err(AlgebraError::GreedyDearerThanExact {
                            greedy: greedy.total_cost.levels[0].valued(),
                            exact: opt_cost.levels[0].valued(),
                        });
                    }
                }
                ExactExtraction::NeedsExternalMilp {
                    greedy_fallback,
                    milp,
                } => {
                    let (greedy_work, greedy_seq_work, greedy_main_ex, greedy_seq_ex) =
                        sum_chosen_work(
                            &extract_graph,
                            &node_works,
                            &greedy_fallback.chosen_by_class,
                            root_cls,
                            carry_mode,
                        );
                    let greedy_cost = price_spec.summed_work_to_cost(
                        &greedy_work,
                        &greedy_seq_work,
                        greedy_main_ex,
                        greedy_seq_ex,
                    );
                    let session = MilpSession::new_region(
                        extract_graph,
                        node_works,
                        price_spec.clone(),
                        root_cls,
                        false,
                        true,
                        greedy_fallback,
                        greedy_cost,
                        greedy_work,
                        greedy_seq_work,
                        greedy_main_ex + greedy_seq_ex,
                        milp,
                    );
                    return Ok(ExtractedRegionOutcome::NeedsExternalMilp {
                        report,
                        before_cost,
                        before_work,
                        milp_session: Box::new(session),
                        serialized_nodes,
                        serialized_classes,
                    });
                }
            }
        }
        greedy
    };
    let (total_work, total_seq_work, main_extra, seq_extra) = sum_chosen_work(
        &extract_graph,
        &node_works,
        &chosen.chosen_by_class,
        root_cls,
        carry_mode,
    );
    let total_cost =
        price_spec.summed_work_to_cost(&total_work, &total_seq_work, main_extra, seq_extra);
    let arena = reconstruct_term_dag(&extract_graph, root_cls, &chosen)
        .ok_or_else(|| AlgebraError::ExtractionFailed("DAG reconstruction failed".into()))?;

    let stable_arena = if also_extract_stable {
        let mut stable_spec = price_spec.clone();
        stable_spec.stable = true;
        let (st_graph, st_root, _, st_works) =
            build_priced_extract_graph_with_works(ser_eg, tables, &stable_spec, root_name)
                .map_err(AlgebraError::ExtractionFailed)?;
        if let Some(st_cls) = st_root
            && let Some(st_res) = extract_greedy_dag_with(&st_graph, st_cls, |nodes| {
                stable_spec.sum_nodes_to_cost(&st_works, nodes)
            })
            && let Some(st_arena) = reconstruct_term_dag(&st_graph, st_cls, &st_res)
        {
            Some((st_arena, st_res.total_cost))
        } else {
            None
        }
    } else {
        None
    };

    let mut variant_arenas = Vec::new();
    if max_variants > 1 {
        for var_res in extract_multiple_with(&extract_graph, root_cls, max_variants, |nodes| {
            price_spec.sum_nodes_to_cost(&node_works, nodes)
        }) {
            if let Some(var_arena) = reconstruct_term_dag(&extract_graph, root_cls, &var_res) {
                variant_arenas.push((var_arena, var_res.total_cost));
            }
        }
    }

    let mut per_root_out = Vec::new();
    if per_root_variants > 0 {
        let elem_classes = bundle_element_classes(&extract_graph, root_cls);
        for elem_cls in elem_classes {
            let mut forms = Vec::new();
            for var_res in
                extract_multiple_with(&extract_graph, elem_cls, per_root_variants, |nodes| {
                    price_spec.sum_nodes_to_cost(&node_works, nodes)
                })
            {
                if let Some(var_arena) = reconstruct_term_dag(&extract_graph, elem_cls, &var_res) {
                    forms.push((var_arena, var_res.total_cost));
                }
            }
            per_root_out.push(forms);
        }
    }

    Ok(ExtractedRegionOutcome::Complete(ExtractedRegionResult {
        report,
        before_cost,
        before_work,
        total_cost,
        total_work,
        total_seq_work,
        total_extra: main_extra + seq_extra,
        arena,
        stable_arena,
        variant_arenas,
        per_root_variants: per_root_out,
        serialized_nodes,
        serialized_classes,
    }))
}

/// Runs saturation + `rime-facts` pricing + DAG extraction + flat `ExtractedTermArena`
/// reconstruction in one zero-callback Rust call. Never silently degrades `exact` or `checked`.
#[allow(clippy::too_many_arguments)]
pub fn saturate_and_extract_region_full(
    input: &RegionSaturationInput,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
    compute_before: bool,
    also_extract_stable: bool,
    exact: bool,
    exact_if_fired: Option<&str>,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    per_root_variants: usize,
) -> Result<ExtractedRegionOutcome, AlgebraError> {
    let (serialized, before_cost, report) = run_saturation_core_with_before(
        input,
        if compute_before { Some(price_spec) } else { None },
        root_name,
    )?;
    let use_exact = exact
        || exact_if_fired.is_some_and(|rs| report.fired.get(rs).copied().unwrap_or(0) > 0);
    let tables = extract_fact_tables(&serialized.egraph);
    extract_from_serialized(
        &serialized.egraph,
        &tables,
        report,
        before_cost,
        price_spec,
        root_name,
        use_exact,
        checked,
        exact_step_budget,
        max_variants,
        also_extract_stable,
        per_root_variants,
    )
}

/// Convenience wrapper preserving the 6-argument `saturate_and_extract_region` signature.
pub fn saturate_and_extract_region(
    input: &RegionSaturationInput,
    price_spec: &RegionPriceSpec,
    exact: bool,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
) -> Result<ExtractedRegionOutcome, AlgebraError> {
    saturate_and_extract_region_full(
        input,
        price_spec,
        None,
        false,
        false,
        exact,
        None,
        checked,
        exact_step_budget,
        max_variants,
        0,
    )
}

/// Self-contained specification for one parallel end-to-end saturation + extraction job.
#[derive(Debug, Clone)]
pub struct RegionExtractJob {
    pub input: RegionSaturationInput,
    pub price_spec: RegionPriceSpec,
    pub root_name: Option<String>,
    pub compute_before: bool,
    pub also_extract_stable: bool,
    pub exact: bool,
    pub exact_if_fired: Option<String>,
    pub checked: bool,
    pub exact_step_budget: usize,
    pub max_variants: usize,
    pub per_root_variants: usize,
}

/// Runs a batch of independent regions end-to-end (saturation + `rime-facts` pricing + DAG
/// extraction + flat arena reconstruction) concurrently across CPU cores via `rayon`.
pub fn saturate_and_extract_regions_parallel(
    jobs: &[RegionExtractJob],
) -> Vec<Result<ExtractedRegionOutcome, AlgebraError>> {
    jobs.par_iter()
        .map(|job| {
            saturate_and_extract_region_full(
                &job.input,
                &job.price_spec,
                job.root_name.as_deref(),
                job.compute_before,
                job.also_extract_stable,
                job.exact,
                job.exact_if_fired.as_deref(),
                job.checked,
                job.exact_step_budget,
                job.max_variants,
                job.per_root_variants,
            )
        })
        .collect()
}

/// Saturates ONE e-graph with custom header/facts/rulesets (e.g. `carry.py`) and extracts
/// multiple named roots from that same e-graph, each under its own `RegionPriceSpec`.
#[allow(clippy::too_many_arguments)]
pub fn saturate_and_extract_multi_roots(
    header: &str,
    facts_schedule: &str,
    ruleset_ids: &[(&str, &str)],
    region_program: &str,
    equations: usize,
    depth: usize,
    saturation: Saturation,
    extractions: &[(String, RegionPriceSpec, bool, Option<String>, bool, usize)],
) -> Result<(SaturationReport, Vec<ExtractedRegionOutcome>), AlgebraError> {
    let (serialized, report) = run_custom_saturation(
        header,
        facts_schedule,
        ruleset_ids,
        region_program,
        equations,
        depth,
        saturation,
    )?;
    let tables = extract_fact_tables(&serialized.egraph);
    let mut outcomes = Vec::with_capacity(extractions.len());
    for (root_name, spec, exact, exact_if_fired, checked, budget) in extractions {
        let effective_exact = *exact
            || exact_if_fired
                .as_deref()
                .is_some_and(|label| report.fired.get(label).copied().unwrap_or(0) > 0);
        let out = extract_from_serialized(
            &serialized.egraph,
            &tables,
            report.clone(),
            None,
            spec,
            Some(root_name.as_str()),
            effective_exact,
            *checked,
            *budget,
            1,
            false,
            0,
        )?;
        outcomes.push(out);
    }
    Ok((report, outcomes))
}

/// Saturates a `Term` region and checks e-class equivalence for each named root pair
/// `(lhs_root_name, rhs_root_name)` (`dew.algebra.recognize`).
pub fn check_equivalences(
    input: &RegionSaturationInput,
    pairs: &[(String, String)],
) -> Result<Vec<bool>, AlgebraError> {
    let (serialized, _before, _report) = run_saturation_core_with_before(input, None, None)?;
    let tables = extract_fact_tables(&serialized.egraph);
    Ok(pairs
        .iter()
        .map(|(a, b)| match (tables.named_roots.get(a), tables.named_roots.get(b)) {
            (Some(ca), Some(cb)) => ca == cb,
            _ => false,
        })
        .collect())
}

/// Native Rust token-affine saturation & extraction (`linear_scan._extracted`).
pub fn derive_scan_token(
    coupled: bool,
    program: &str,
    sized_hint: Option<usize>,
    chain_depth: usize,
    saturation: Saturation,
    root_names: &[String],
) -> Result<(SaturationReport, Vec<Option<ExtractedTermArena>>), AlgebraError> {
    let mut header = declare_token_language();
    let rs = token_affine_ruleset(coupled);
    rs.write_egglog(&mut header);
    let header_key = blake3::hash(header.as_bytes()).to_hex().to_string();
    let mut lease = take_prepared_custom_lease(header_key, || header)?;
    lease
        .egraph
        .parse_and_run_program(None, "(push)")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

    let run_res = (|| -> Result<(SaturationReport, Vec<Option<ExtractedTermArena>>), AlgebraError> {
        lease
            .egraph
            .parse_and_run_program(None, program)
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        let sized = sized_hint.unwrap_or(total_table_rows(&mut lease.egraph)?);
        let (node_limit, iter_limit) = saturation.limits(sized, chain_depth);
        let label = if coupled {
            "a coupled scan's token"
        } else {
            "a scan's token"
        };
        let (fired, iterations, limited) = run_saturation_loop(
            &mut lease.egraph,
            "",
            false,
            &[(label, rs.egglog_id)],
            node_limit,
            iter_limit,
        )?;
        let nodes = total_table_rows(&mut lease.egraph)?;
        let serialized = lease.egraph.serialize(SerializeConfig::default());
        let tables = extract_fact_tables(&serialized.egraph);
        let (graph, _def_root, class_map) =
            build_extract_graph_with_map(&serialized.egraph, &tables, 1, None, |node, _| {
                let c = node.cost.into_inner();
                MultiLevelCost {
                    levels: vec![Level::new(vec![c], 0.0, 0.0)],
                }
            })
            .map_err(AlgebraError::ExtractionFailed)?;
        let mut arenas = Vec::with_capacity(root_names.len());
        for name in root_names {
            let cls_s = tables.named_roots.get(name).ok_or_else(|| {
                AlgebraError::ExtractionFailed(format!("missing scan token root {name:?}"))
            })?;
            let Some(&cls) = class_map.get(cls_s) else {
                // No extractable `Affine` constructor was unioned into `(form_of made)`.
                arenas.push(None);
                continue;
            };
            let Some(res) = extract_greedy_dag(&graph, cls) else {
                arenas.push(None);
                continue;
            };
            let arena = reconstruct_term_dag(&graph, cls, &res).ok_or_else(|| {
                AlgebraError::ExtractionFailed(format!("token DAG reconstruction failed for {name:?}"))
            })?;
            arenas.push(Some(arena));
        }
        let report = SaturationReport {
            equations: sized,
            admitted: vec![label.to_string()],
            fired,
            node_limit,
            iter_limit,
            iterations,
            nodes,
            limited,
        };
        Ok((report, arenas))
    })();

    if run_res.is_ok() && lease.egraph.parse_and_run_program(None, "(pop)").is_ok() {
        return_prepared_lease(lease);
    }
    run_res
}

/// Output of native Rust `linear_scan.derive` (`Chunk` saturation + pricing + critical-path work).
#[derive(Debug, Clone)]
pub enum ChunkDeriveOutcome {
    Complete {
        report: SaturationReport,
        arena: ExtractedTermArena,
        critical_work: Work,
    },
    NeedsExternalMilp {
        report: SaturationReport,
        milp_session: Box<MilpSession>,
    },
}

/// Native Rust chunked-scan derivation (`linear_scan.derive`): saturates `Chunk` identities +
/// shapes within limits, closes `chunk_stateful` after saturation (outside limit count), prices
/// every `Chunk` constructor natively via `rime-facts`, extracts greedy/exact (`checked`), and
/// returns the exact critical-path `Work`.
#[allow(clippy::too_many_arguments)]
pub fn derive_scan_chunk(
    chunk_spec: ChunkSpec,
    price_spec: &ChunkPriceSpec,
    program: &str,
    root_depth: usize,
    saturation: Saturation,
    checked: bool,
    exact_step_budget: usize,
) -> Result<ChunkDeriveOutcome, AlgebraError> {
    let (id_rs, sh_rs) =
        chunk_rulesets(chunk_spec).map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    let st_rs = chunk_stateful_ruleset();
    let mut header = declare_chunk_language();
    id_rs.write_egglog(&mut header);
    sh_rs.write_egglog(&mut header);
    st_rs.write_egglog(&mut header);
    let header_key = blake3::hash(header.as_bytes()).to_hex().to_string();
    let mut lease = take_prepared_custom_lease(header_key, || header)?;
    lease
        .egraph
        .parse_and_run_program(None, "(push)")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

    let run_res = (|| -> Result<ChunkDeriveOutcome, AlgebraError> {
        lease
            .egraph
            .parse_and_run_program(None, program)
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        let sized = total_table_rows(&mut lease.egraph)?;
        let (node_limit, iter_limit) = saturation.limits(sized, root_depth);
        let label = "a scan's chunk";
        // Match `linear_scan._chunk_rules`: each iteration runs both identities and shape closure.
        let mut iterations = 0usize;
        let mut matches = 0usize;
        let mut limited = false;
        loop {
            if iterations >= iter_limit || total_table_rows(&mut lease.egraph)? > node_limit {
                limited = true;
                break;
            }
            let outputs = lease
                .egraph
                .parse_and_run_program(
                    None,
                    "(run-schedule (seq (run rs_linear_scan) (saturate rs_chunk_shapes)))",
                )
                .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
            iterations += 1;
            let mut updated = false;
            for out in &outputs {
                if let CommandOutput::RunSchedule(rep) = out {
                    if rep.updated {
                        updated = true;
                    }
                    for &cnt in rep.num_matches_per_rule.values() {
                        matches += cnt;
                    }
                }
            }
            if !updated {
                break;
            }
        }
        // Record saturation rows BEFORE closing `chunk_stateful`, matching `linear_scan.py:1087`.
        let sat_nodes = total_table_rows(&mut lease.egraph)?;
        lease
            .egraph
            .parse_and_run_program(None, "(run-schedule (saturate rs_chunk_stateful))")
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

        let serialized = lease.egraph.serialize(SerializeConfig::default());
        let tables = extract_fact_tables(&serialized.egraph);
        let (graph, root_opt, node_works) =
            build_priced_chunk_graph(&serialized.egraph, &tables, price_spec, Some("root"))
                .map_err(AlgebraError::ExtractionFailed)?;
        let root_cls = root_opt
            .ok_or_else(|| AlgebraError::ExtractionFailed("missing Chunk root".into()))?;
        let mut fired = BTreeMap::new();
        fired.insert(label.to_string(), matches);
        let report = SaturationReport {
            equations: sized,
            admitted: vec![label.to_string()],
            fired,
            node_limit,
            iter_limit,
            iterations,
            nodes: sat_nodes,
            limited,
        };

        let greedy = extract_greedy_dag_with(&graph, root_cls, |nodes| {
            price_spec.sum_nodes_to_cost(&node_works, nodes)
        })
        .ok_or_else(|| {
            AlgebraError::ExtractionFailed("Chunk greedy extraction returned None".into())
        })?;
        if checked {
            match extract_exact_dag_with(
                &graph,
                root_cls,
                exact_step_budget,
                Some(greedy.clone()),
                |nodes| price_spec.sum_nodes_to_cost(&node_works, nodes),
            )
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed("Chunk exact oracle returned None".into())
            })? {
                ExactExtraction::Solved(opt) => {
                    let opt_cost = price_spec.sum_nodes_to_cost(&node_works, &opt.chosen_nodes);
                    if greedy.total_cost.is_dearer_than(&opt_cost) {
                        return Err(AlgebraError::GreedyDearerThanExact {
                            greedy: greedy.total_cost.levels[0].valued(),
                            exact: opt_cost.levels[0].valued(),
                        });
                    }
                }
                ExactExtraction::NeedsExternalMilp {
                    greedy_fallback,
                    milp,
                } => {
                    let critical_work = chunk_critical_path_work(
                        &graph,
                        &node_works,
                        &greedy_fallback.chosen_by_class,
                        root_cls,
                    );
                    let greedy_cost = greedy_fallback.total_cost.clone();
                    let session = MilpSession::new_chunk(
                        graph,
                        node_works,
                        price_spec.clone(),
                        root_cls,
                        true,
                        greedy_fallback,
                        greedy_cost,
                        critical_work,
                        milp,
                    );
                    return Ok(ChunkDeriveOutcome::NeedsExternalMilp {
                        report,
                        milp_session: Box::new(session),
                    });
                }
            }
        }
        let arena = reconstruct_term_dag(&graph, root_cls, &greedy)
            .ok_or_else(|| AlgebraError::ExtractionFailed("Chunk reconstruction failed".into()))?;
        let critical_work =
            chunk_critical_path_work(&graph, &node_works, &greedy.chosen_by_class, root_cls);
        Ok(ChunkDeriveOutcome::Complete {
            report,
            arena,
            critical_work,
        })
    })();

    if run_res.is_ok() && lease.egraph.parse_and_run_program(None, "(pop)").is_ok() {
        return_prepared_lease(lease);
    }
    run_res
}

/// Stateful pooled `egglog::EGraph` session for multi-phase interactive derivations (`derive.py`)
/// and soundness tests, sharing the exact same thread-local lease pool and native Rust extractor.
pub struct EGraphSession {
    lease: Option<PreparedLease>,
    poisoned: bool,
}

impl EGraphSession {
    pub fn open(header: &str) -> Result<Self, AlgebraError> {
        let header_key = blake3::hash(header.as_bytes()).to_hex().to_string();
        let mut lease = take_prepared_custom_lease(header_key, || header.to_owned())?;
        lease
            .egraph
            .parse_and_run_program(None, "(push)")
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        Ok(Self {
            lease: Some(lease),
            poisoned: false,
        })
    }

    fn egraph_mut(&mut self) -> Result<&mut EGraph, AlgebraError> {
        self.lease
            .as_mut()
            .map(|l| &mut l.egraph)
            .ok_or_else(|| AlgebraError::Egglog("EGraphSession is already closed".into()))
    }

    pub fn run_program(&mut self, src: &str) -> Result<(bool, usize), AlgebraError> {
        let res = self.egraph_mut()?.parse_and_run_program(None, src);
        match res {
            Ok(outputs) => {
                let mut updated = false;
                let mut matches = 0usize;
                for out in &outputs {
                    if let CommandOutput::RunSchedule(rep) = out {
                        if rep.updated {
                            updated = true;
                        }
                        for &cnt in rep.num_matches_per_rule.values() {
                            matches += cnt;
                        }
                    }
                }
                Ok((updated, matches))
            }
            Err(err) => {
                self.poisoned = true;
                Err(AlgebraError::Egglog(err.to_string()))
            }
        }
    }

    pub fn node_count(&mut self) -> Result<usize, AlgebraError> {
        let eg = self.egraph_mut()?;
        total_table_rows(eg)
    }

    /// Read-only `(check <fact>)` query: returns `Ok(false)` ONLY for an unproved check
    /// (`egglog::Error::CheckError`), propagating parse/type/syntax errors as `Err`!
    pub fn check(&mut self, fact_expr: &str) -> Result<bool, AlgebraError> {
        let cmd = format!("(check {fact_expr})");
        let res = self.egraph_mut()?.parse_and_run_program(None, &cmd);
        match res {
            Ok(_) => Ok(true),
            Err(egglog::Error::CheckError(..)) => Ok(false),
            Err(err) => {
                self.poisoned = true;
                Err(AlgebraError::Egglog(err.to_string()))
            }
        }
    }

    /// Checks whether a function application `call_expr` has a table entry: returns `Ok(false)`
    /// ONLY on `egglog::Error::CheckError`, propagating parse/type/syntax errors as `Err`!
    pub fn has_value(&mut self, call_expr: &str) -> Result<bool, AlgebraError> {
        let cmd = format!("(check (= __rime_exists {call_expr}))");
        let res = self.egraph_mut()?.parse_and_run_program(None, &cmd);
        match res {
            Ok(_) => Ok(true),
            Err(egglog::Error::CheckError(..)) => Ok(false),
            Err(err) => {
                self.poisoned = true;
                Err(AlgebraError::Egglog(err.to_string()))
            }
        }
    }

    /// Runs the native walking-closure schedule for `derive.py` (zero Python schedule strings).
    pub fn run_walking_closure(
        &mut self,
        walking_id: &str,
        moments: bool,
    ) -> Result<(bool, usize), AlgebraError> {
        let sched = if moments {
            format!("(run-schedule (saturate (seq (run {walking_id}) (run rs_moment_walking))))")
        } else {
            format!("(run-schedule (saturate {walking_id}))")
        };
        self.run_program(&sched)
    }

    /// Runs `(run-schedule (saturate rs_plain_walked))` natively in Rust.
    pub fn run_plain_walked(&mut self) -> Result<(bool, usize), AlgebraError> {
        self.run_program("(run-schedule (saturate rs_plain_walked))")
    }

    /// Runs the full derivation plan natively in Rust: builds fact/shape/walk schedules,
    /// closes decoupled readings to fixpoint before saturation, saturates admitted + decoupled
    /// rulesets, probes step/merge parts, binds `(rime_root "derive")`, and extracts priced forms.
    #[allow(clippy::too_many_arguments)]
    pub fn run_derivation_plan(
        &mut self,
        walking_id: &str,
        decoupled_name: &str,
        decoupled_id: &str,
        moments: bool,
        admitted_rulesets: &[(String, String)],
        equations: usize,
        depth: usize,
        saturation: Saturation,
        root_handles: &[String],
        step_handles: &[String],
        merge_handles: &[String],
        price_spec: &RegionPriceSpec,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
    ) -> Result<DerivationPlanResult, AlgebraError> {
        let shapes_inner = if moments {
            "(saturate (seq (run rs_derived_shapes) (run rs_moment_shapes)))"
        } else {
            "(saturate rs_derived_shapes)"
        };
        let walk_inner = if moments {
            format!("(saturate (seq (run {walking_id}) (run rs_moment_walking)))")
        } else {
            format!("(saturate {walking_id})")
        };
        let facts_sched = format!(
            "(run-schedule (seq (saturate rs_facts) {shapes_inner} {walk_inner} (saturate rs_floored)))"
        );
        let step_cmd = if moments {
            format!("(run-schedule (seq (run {decoupled_id}) (run rs_moment_decoupled)))")
        } else {
            format!("(run-schedule (run {decoupled_id}))")
        };

        // Close decoupled readings to fixpoint over the traced region before engine rulesets grow
        // the graph toward limits (preserving exact `_decoupled_through` semantics).
        let decoupled_limit = 4 * depth.max(1) + 8;
        for _ in 0..decoupled_limit {
            self.run_program(&facts_sched)?;
            let (updated, _) = self.run_program(&step_cmd)?;
            if !updated {
                break;
            }
        }
        self.run_program(&facts_sched)?;

        let mut sat_rules: Vec<(&str, &str)> = admitted_rulesets
            .iter()
            .map(|(n, id)| (n.as_str(), id.as_str()))
            .collect();
        sat_rules.push((decoupled_name, decoupled_id));
        if moments {
            sat_rules.push(("moment decoupled", "rs_moment_decoupled"));
        }
        let sat_report = self.saturate(
            &facts_sched,
            true,
            &sat_rules,
            equations,
            depth,
            saturation,
        )?;

        let mut accumulating = Vec::new();
        let mut adding = Vec::new();
        let mut rescaling = Vec::new();
        let mut part_exprs: Vec<String> = Vec::new();
        for (idx, sh) in step_handles.iter().enumerate() {
            if self.has_value(&format!("(weighed {sh})"))? {
                accumulating.push(idx);
                if self.has_value(&format!("(rescaled_by {sh})"))? {
                    rescaling.push(idx);
                    part_exprs.push(format!("(rescaled_by {sh})"));
                }
                part_exprs.push(format!("(weighed {sh})"));
                part_exprs.push(format!("(weighted {sh})"));
            } else if self.has_value(&format!("(summand {sh})"))? {
                adding.push(idx);
                part_exprs.push(format!("(rescaled_by {sh})"));
                part_exprs.push(format!("(summand {sh})"));
                part_exprs.push(format!("(summed_terms {sh})"));
            }
        }

        let mut merging = Vec::new();
        for (idx, mh) in merge_handles.iter().enumerate() {
            if self.has_value(&format!("(merge_factors {mh})"))? {
                merging.push(idx);
                part_exprs.push(format!("(merge_factors {mh})"));
                part_exprs.push(format!("(merge_second {mh})"));
            }
        }

        let mut all_items: Vec<&str> = Vec::with_capacity(root_handles.len() + part_exprs.len());
        for h in root_handles {
            all_items.push(h.as_str());
        }
        for p in &part_exprs {
            all_items.push(p.as_str());
        }
        let vec_expr = if all_items.is_empty() {
            "(vec-empty)".to_string()
        } else {
            format!("(vec-of {})", all_items.join(" "))
        };
        self.run_program(&format!("(set (rime_root \"derive\") (TermBundle {vec_expr}))"))?;

        let extraction = self.extract_priced(
            price_spec,
            Some("derive"),
            exact,
            checked,
            exact_step_budget,
            1,
            false,
            0,
        )?;

        Ok(DerivationPlanResult {
            sat_report,
            accumulating,
            adding,
            rescaling,
            merging,
            extraction,
        })
    }

    /// Reads an `i64` function table entry if present (returns `Ok(None)` without mutating the graph
    /// when absent).
    pub fn lookup_i64(&mut self, call_expr: &str) -> Result<Option<i64>, AlgebraError> {
        if !self.has_value(call_expr)? {
            return Ok(None);
        }
        let eg = self.egraph_mut()?;
        let cmd = format!("(extract {call_expr})");
        let outputs = eg
            .parse_and_run_program(None, &cmd)
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        for out in outputs {
            if let CommandOutput::ExtractBest(termdag, _cost, term) = out {
                let text = termdag.to_string(term);
                if let Ok(v) = text.trim().parse::<i64>() {
                    return Ok(Some(v));
                }
            }
        }
        Ok(None)
    }

    /// Runs saturation on the live session under `facts_schedule` and `ruleset_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn saturate(
        &mut self,
        facts_schedule: &str,
        always_run_facts: bool,
        ruleset_ids: &[(&str, &str)],
        equations: usize,
        depth: usize,
        saturation: Saturation,
    ) -> Result<SaturationReport, AlgebraError> {
        let (node_limit, iter_limit) = saturation.limits(equations, depth);
        let eg = self.egraph_mut()?;
        let res = run_saturation_loop(
            eg,
            facts_schedule,
            always_run_facts,
            ruleset_ids,
            node_limit,
            iter_limit,
        );
        match res {
            Ok((fired, iterations, limited)) => {
                let nodes = total_table_rows(eg)?;
                Ok(SaturationReport {
                    equations,
                    admitted: ruleset_ids.iter().map(|&(n, _)| n.to_string()).collect(),
                    fired,
                    node_limit,
                    iter_limit,
                    iterations,
                    nodes,
                    limited,
                })
            }
            Err(err) => {
                self.poisoned = true;
                Err(err)
            }
        }
    }

    /// Extracts from the current live e-graph using native Rust `rime-facts` pricing.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_priced(
        &mut self,
        price_spec: &RegionPriceSpec,
        root_name: Option<&str>,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
        max_variants: usize,
        also_extract_stable: bool,
        per_root_variants: usize,
    ) -> Result<ExtractedRegionOutcome, AlgebraError> {
        let eg = self.egraph_mut()?;
        let nodes = total_table_rows(eg)?;
        let serialized = eg.serialize(SerializeConfig::default());
        let tables = extract_fact_tables(&serialized.egraph);
        let empty_report = SaturationReport {
            equations: 0,
            admitted: Vec::new(),
            fired: BTreeMap::new(),
            node_limit: 0,
            iter_limit: 0,
            iterations: 0,
            nodes,
            limited: false,
        };
        extract_from_serialized(
            &serialized.egraph,
            &tables,
            empty_report,
            None,
            price_spec,
            root_name,
            exact,
            checked,
            exact_step_budget,
            max_variants,
            also_extract_stable,
            per_root_variants,
        )
    }

    /// Extracts using default serialized node `:cost` annotations.
    pub fn extract_default(&mut self, root_name: Option<&str>) -> Result<ExtractedTermArena, AlgebraError> {
        let eg = self.egraph_mut()?;
        let serialized = eg.serialize(SerializeConfig::default());
        let tables = extract_fact_tables(&serialized.egraph);
        let (graph, root_opt, _) =
            build_extract_graph_with_map(&serialized.egraph, &tables, 1, root_name, |node, _| {
                MultiLevelCost {
                    levels: vec![Level::new(vec![node.cost.into_inner()], 0.0, 0.0)],
                }
            })
            .map_err(AlgebraError::ExtractionFailed)?;
        let root_cls = root_opt
            .ok_or_else(|| AlgebraError::ExtractionFailed("missing root in session".into()))?;
        let res = extract_greedy_dag(&graph, root_cls)
            .ok_or_else(|| AlgebraError::ExtractionFailed("session default extraction failed".into()))?;
        reconstruct_term_dag(&graph, root_cls, &res)
            .ok_or_else(|| AlgebraError::ExtractionFailed("session DAG reconstruction failed".into()))
    }

    pub fn close(&mut self) {
        if let Some(mut lease) = self.lease.take()
            && !self.poisoned
            && lease.egraph.parse_and_run_program(None, "(pop)").is_ok()
        {
            return_prepared_lease(lease);
        }
    }
}

impl Drop for EGraphSession {
    fn drop(&mut self) {
        self.close();
    }
}

fn return_prepared_lease(mut lease: PreparedLease) {
    lease.served += 1;
    if lease.served >= BLOCKS_HELD {
        return;
    }
    THREAD_EGRAPH_POOL.with(|pool| {
        let mut guard = pool.borrow_mut();
        guard.push(lease);
        while guard.len() > IDLE_HELD {
            guard.remove(0);
        }
    });
}

fn total_table_rows(egraph: &mut EGraph) -> Result<usize, AlgebraError> {
    let outputs = egraph
        .parse_and_run_program(None, "(print-size)")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    for out in outputs {
        if let CommandOutput::PrintAllFunctionsSize(sizes) = out {
            return Ok(sizes.into_iter().map(|(_, count)| count).sum());
        }
    }
    Ok(0)
}

/// Output of `EGraphSession::run_derivation_plan`: native schedule/saturation report, probed
/// step/merge part indices, and extracted derivation outcome.
#[derive(Debug, Clone)]
pub struct DerivationPlanResult {
    pub sat_report: SaturationReport,
    pub accumulating: Vec<usize>,
    pub adding: Vec<usize>,
    pub rescaling: Vec<usize>,
    pub merging: Vec<usize>,
    pub extraction: ExtractedRegionOutcome,
}

/// Prices a traced region WITHOUT loading or running any rewrite rulesets (lazy `before_cost`,
/// called only when a rewrite actually changes the chosen form).
pub fn price_traced_region(
    region_program: &str,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<(MultiLevelCost, Work), AlgebraError> {
    let mut lease = take_prepared_custom_lease("term_facts_only_v2".to_string(), || {
        let mut header = declare_term_language();
        facts_ruleset().write_egglog(&mut header);
        header
    })?;
    lease
        .egraph
        .parse_and_run_program(None, "(push)")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

    let run_result = (|| -> Result<(MultiLevelCost, Work), AlgebraError> {
        lease
            .egraph
            .parse_and_run_program(None, region_program)
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        lease
            .egraph
            .parse_and_run_program(None, "(run-schedule (saturate rs_facts))")
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
        let pre_ser = lease.egraph.serialize(SerializeConfig::default());
        let pre_tables = extract_fact_tables(&pre_ser.egraph);
        let (pre_graph, pre_root, _, pre_works) = build_priced_extract_graph_with_works(
            &pre_ser.egraph,
            &pre_tables,
            price_spec,
            root_name,
        )
        .map_err(AlgebraError::ExtractionFailed)?;
        let root_cls = pre_root
            .ok_or_else(|| AlgebraError::ExtractionFailed("missing TermBundle root".into()))?;
        let res = extract_greedy_dag_with(&pre_graph, root_cls, |nodes| {
            price_spec.sum_nodes_to_cost(&pre_works, nodes)
        })
        .ok_or_else(|| AlgebraError::ExtractionFailed("traced region extraction returned None".into()))?;
        let (w, seq_w, main_ex, seq_ex) = sum_chosen_work(
            &pre_graph,
            &pre_works,
            &res.chosen_by_class,
            root_cls,
            price_spec.schedule == PriceSchedule::Carry,
        );
        let cost = price_spec.summed_work_to_cost(&w, &seq_w, main_ex, seq_ex);
        Ok((cost, w))
    })();

    if run_result.is_ok() && lease.egraph.parse_and_run_program(None, "(pop)").is_ok() {
        return_prepared_lease(lease);
    }
    run_result
}

fn run_saturation_core_with_before(
    input: &RegionSaturationInput,
    before_price_spec: Option<&RegionPriceSpec>,
    root_name: Option<&str>,
) -> Result<(egglog::SerializeOutput, Option<BeforePrice>, SaturationReport), AlgebraError> {
    let active_sets = resolve_ruleset_refs(&input.admitted_rulesets)?;
    let mut key_parts = String::from("term_v2");
    for rs in &active_sets {
        key_parts.push('|');
        key_parts.push_str(rs.egglog_id);
    }
    for (name, id, src) in &input.extra_rulesets {
        key_parts.push('|');
        key_parts.push_str(name);
        key_parts.push(':');
        key_parts.push_str(id);
        key_parts.push(':');
        key_parts.push_str(&blake3::hash(src.as_bytes()).to_hex());
    }
    let lease = take_prepared_custom_lease(key_parts, || {
        let mut header = declare_term_language();
        facts_ruleset().write_egglog(&mut header);
        for rs in &active_sets {
            rs.write_egglog(&mut header);
        }
        for (_, _, src) in &input.extra_rulesets {
            header.push('\n');
            header.push_str(src);
        }
        header
    })?;
    let mut ruleset_ids: Vec<(&str, &str)> = active_sets
        .iter()
        .map(|rs| (rs.name, rs.egglog_id))
        .collect();
    for (name, id, _) in &input.extra_rulesets {
        ruleset_ids.push((name.as_str(), id.as_str()));
    }
    run_saturation_on_lease(
        lease,
        "(run-schedule (saturate rs_facts))",
        false,
        &ruleset_ids,
        &input.region_program,
        input.equations,
        input.depth,
        input.saturation,
        before_price_spec,
        root_name,
    )
}

fn run_saturation_core(
    input: &RegionSaturationInput,
) -> Result<(egglog::SerializeOutput, SaturationReport), AlgebraError> {
    let (ser, _before, rep) = run_saturation_core_with_before(input, None, None)?;
    Ok((ser, rep))
}

/// Runs one region through native in-process `egglog::EGraph` with a caller-supplied node cost
/// callback and converts the saturated e-graph into an in-memory `ExtractGraph`.
pub fn saturate_region(
    input: &RegionSaturationInput,
    cost_fn: &(dyn Fn(&str, usize) -> MultiLevelCost + Sync),
    num_levels: usize,
) -> Result<SaturatedRegion, AlgebraError> {
    let (serialized, report) = run_saturation_core(input)?;
    let ser_eg = &serialized.egraph;
    let (extract_graph, root_class, serialized_classes) =
        build_extract_graph(ser_eg, cost_fn, num_levels)?;
    let serialized_nodes = ser_eg.nodes.len();

    Ok(SaturatedRegion {
        report,
        serialized_nodes,
        serialized_classes,
        extract_graph,
        root_class,
    })
}

/// Runs one region end-to-end in pure Rust using `rime-facts` `Work` + `Fused`/`Walk` pricing
/// directly on the saturated e-graph (zero Python callbacks, zero JSON).
pub fn saturate_and_price_region(
    input: &RegionSaturationInput,
    price_spec: &RegionPriceSpec,
) -> Result<SaturatedRegion, AlgebraError> {
    let (serialized, report) = run_saturation_core(input)?;
    let ser_eg = &serialized.egraph;
    let (extract_graph, root_class, serialized_classes) =
        build_priced_extract_graph(ser_eg, price_spec).map_err(AlgebraError::ExtractionFailed)?;
    let serialized_nodes = ser_eg.nodes.len();

    Ok(SaturatedRegion {
        report,
        serialized_nodes,
        serialized_classes,
        extract_graph,
        root_class,
    })
}

/// Saturates a batch of independent program regions in parallel across CPU cores via `rayon`.
pub fn saturate_regions_parallel(
    inputs: &[RegionSaturationInput],
    cost_fn: &(dyn Fn(&str, usize) -> MultiLevelCost + Sync),
    num_levels: usize,
) -> Vec<Result<SaturatedRegion, AlgebraError>> {
    inputs
        .par_iter()
        .map(|inp| saturate_region(inp, cost_fn, num_levels))
        .collect()
}

/// Saturates and prices a batch of independent program regions concurrently across CPU cores via
/// `rayon`, each using `rime-facts` `Work` + schedule rates natively in Rust.
pub fn saturate_and_price_regions_parallel(
    inputs: &[(RegionSaturationInput, RegionPriceSpec)],
) -> Vec<Result<SaturatedRegion, AlgebraError>> {
    inputs
        .par_iter()
        .map(|(inp, spec)| saturate_and_price_region(inp, spec))
        .collect()
}

fn build_extract_graph(
    ser_eg: &egraph_serialize::EGraph,
    cost_fn: &(dyn Fn(&str, usize) -> MultiLevelCost + Sync),
    num_levels: usize,
) -> Result<(ExtractGraph, Option<usize>, usize), AlgebraError> {
    let tables = extract_fact_tables(ser_eg);
    build_extract_graph_with(ser_eg, &tables, num_levels, |node, arity| {
        cost_fn(&node.op, arity)
    })
    .map_err(AlgebraError::ExtractionFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::extract_multiple;
    use crate::extract::{ExactExtraction, Level, extract_exact_dag};

    #[test]
    fn saturates_distributivity_in_process_and_extracts_cheaper_factored_form() {
        let region_program = r#"
(set (reach) 100)
(plain 0)
(plain 1)
(let a (TermLeaf 0))
(let x (TermLeaf 1))
(let y (TermLeaf 2))
(set (shape a) (vec-of 64 128))
(set (shape x) (vec-of 64 128))
(set (shape y) (vec-of 64 128))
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

        let cost_fn = |op: &str, _arity: usize| -> MultiLevelCost {
            let c = if op == "TermBinary" { 1.0 } else { 0.0 };
            MultiLevelCost {
                levels: vec![Level::new(vec![c], 0.0, 0.0)],
            }
        };

        let sat = saturate_region(&inp, &cost_fn, 1).unwrap();
        assert!(sat.serialized_nodes > 0);
        let root_cls = sat.root_class.expect("root TermBundle class present");
        let ExactExtraction::Solved(ext) = extract_exact_dag(&sat.extract_graph, root_cls, 50_000)
            .expect("exact extraction succeeded")
        else {
            panic!("expected native exact solution");
        };
        // Unfactored `a*x + a*y` has 3 TermBinary nodes (cost 3.0);
        // factored `a * (x + y)` has 2 TermBinary nodes (cost 2.0)!
        assert_eq!(ext.total_cost.levels[0].valued(), 2.0);
        // Non-constructor fact nodes (`shape`, `log2_bound`, `plain`, `reach`) MUST NEVER
        // pollute the extraction graph.
        assert!(sat.extract_graph.nodes.iter().all(|n| {
            !matches!(
                n.op.as_str(),
                "shape" | "dtype" | "log2_bound" | "plain" | "reach"
            )
        }));
        // Reconstructed flat DAG arena preserves exact factored structure.
        let arena = reconstruct_term_dag(&sat.extract_graph, root_cls, &ext)
            .expect("DAG reconstruction succeeded");
        assert_eq!(arena.nodes[arena.root as usize].op, "TermBundle");
        assert_eq!(
            arena.nodes.iter().filter(|n| n.op == "TermBinary").count(),
            2
        );
        // Multiple distinct variants enumerate both factored and unfactored forms.
        let vars = extract_multiple(&sat.extract_graph, root_cls, 4);
        assert!(vars.len() >= 2);
    }

    #[test]
    fn rayon_parallel_saturation_handles_multiple_regions_deterministically() {
        let mk = |idx: usize| RegionSaturationInput {
            region_program: format!(
                r#"
(set (reach) 100)
(plain 0)
(plain 1)
(let a (TermLeaf {idx}))
(let x (TermLeaf {}))
(let y (TermLeaf {}))
(set (shape a) (vec-of 32 64))
(set (shape x) (vec-of 32 64))
(set (shape y) (vec-of 32 64))
(set (log2_bound a) 2)
(set (log2_bound x) 2)
(set (log2_bound y) 2)
(let root (TermBundle (vec-of (TermBinary (TermBinary a "mul" x 0) "add" (TermBinary a "mul" y 0) 1))))
"#,
                idx + 1,
                idx + 2
            ),
            equations: 3,
            depth: 2,
            admitted_rulesets: vec!["identities".into(), "linear".into()],
            extra_rulesets: Vec::new(),
            saturation: DEFAULT_SATURATION,
        };
        let inputs: Vec<_> = (0..8).map(mk).collect();
        let cost_fn = |op: &str, _arity: usize| MultiLevelCost {
            levels: vec![Level::new(vec![if op == "TermBinary" { 1.0 } else { 0.0 }], 0.0, 0.0)],
        };
        let results = saturate_regions_parallel(&inputs, &cost_fn, 1);
        assert_eq!(results.len(), 8);
        for res in results {
            let sat = res.unwrap();
            let root = sat.root_class.unwrap();
            let ExactExtraction::Solved(ext) =
                extract_exact_dag(&sat.extract_graph, root, 50_000).unwrap()
            else {
                panic!("expected solved");
            };
            assert_eq!(ext.total_cost.levels[0].valued(), 2.0);
        }
    }

    #[test]
    fn all_term_derive_and_scan_headers_parse_cleanly_in_egglog() {
        use crate::derive_rules;
        use crate::rules::{carry_rulesets, declare_term_language, facts_ruleset, sourced_rulesets};
        use crate::scan_rules::{
            ChunkSpec, chunk_rulesets, chunk_stateful_ruleset, declare_chunk_language,
            declare_token_language, token_affine_ruleset,
        };

        let mut term_hdr = declare_term_language();
        facts_ruleset().write_egglog(&mut term_hdr);
        for rs in sourced_rulesets() {
            rs.write_egglog(&mut term_hdr);
        }
        let (c1, c2) = carry_rulesets();
        c1.write_egglog(&mut term_hdr);
        c2.write_egglog(&mut term_hdr);
        EGraphSession::open(&term_hdr).unwrap();

        let mut derive_hdr = term_hdr.clone();
        derive_hdr.push_str(&derive_rules::declare_derive_language());
        derive_rules::walking_ruleset(true).write_egglog(&mut derive_hdr);
        derive_rules::derived_shapes_ruleset().write_egglog(&mut derive_hdr);
        let (plain, floored) = derive_rules::plain_and_floored_rulesets();
        plain.write_egglog(&mut derive_hdr);
        floored.write_egglog(&mut derive_hdr);
        derive_rules::decoupled_ruleset(true).write_egglog(&mut derive_hdr);
        let (m1, m2, m3) = derive_rules::moment_rulesets();
        m1.write_egglog(&mut derive_hdr);
        m2.write_egglog(&mut derive_hdr);
        m3.write_egglog(&mut derive_hdr);
        EGraphSession::open(&derive_hdr).unwrap();

        for coupled in [false, true] {
            let mut tok_hdr = declare_token_language();
            token_affine_ruleset(coupled).write_egglog(&mut tok_hdr);
            EGraphSession::open(&tok_hdr).unwrap();
        }

        let spec = ChunkSpec {
            corrects: true,
            scalar: false,
            values_read: false,
            apart: 1,
            across: false,
            before: false,
            erased: false,
            tokens: 64,
            keys: 64,
            values: 64,
            readout_stride: 1,
        };
        let (id_rs, sh_rs) = chunk_rulesets(spec).unwrap();
        let mut chunk_hdr = declare_chunk_language();
        id_rs.write_egglog(&mut chunk_hdr);
        sh_rs.write_egglog(&mut chunk_hdr);
        chunk_stateful_ruleset().write_egglog(&mut chunk_hdr);
        EGraphSession::open(&chunk_hdr).unwrap();
    }
}
