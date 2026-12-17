//! Native in-process `egglog` saturation engine with `rayon` parallel multi-region execution.
//!
//! Replaces Python `dew.algebra.engine` and `_bind.py` per-term FFI overhead:
//! - Caches ONLY immutable ruleset header source strings and builds a brand-new `EGraph::default()`
//!   per independent job (never reusing mutated `egglog` solver state via `(push)`/`(pop)` or
//!   `EGraph::clone()`, which aliases `egglog_bridge::EGraph`'s shared `Arc<RwLock<ActionRegistry>>`),
//! - Checks node growth via `(print-size)` (`CommandOutput::PrintAllFunctionsSize`) and fixpoint via
//!   `CommandOutput::RunSchedule(report)` (`report.updated`), never serializing per iteration,
//! - Extracts directly from in-memory `SerializeOutput.egraph` without JSON or Python callbacks,
//! - Validates EVERY extracted DAG at the Rust boundary via pure-safe `CheckedDag` before
//!   returning any term to Python,
//! - Saturates independent program windows concurrently across CPU cores via `rayon`.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

use egglog::{CommandOutput, EGraph, SerializeConfig};
use rayon::prelude::*;
use thiserror::Error;

use crate::ast::RulesetSpec;
use crate::extract::{
    ExactExtraction, ExtractGraph, ExtractedTermArena, Level, MultiLevelCost,
    extract_exact_dag_monotone_slice, extract_greedy_dag, extract_greedy_dag_with,
    extract_greedy_dag_with_choices, extract_multiple_with, reconstruct_term_dag,
};
use crate::pricing::{
    ChunkCriticalPathEvaluator, ChunkPriceSpec, EGraphFactTables, PriceSchedule, PricingFailure,
    RegionPriceSpec, RegionRawWorkEvaluator, build_extract_graph_with,
    build_extract_graph_with_map, build_priced_chunk_graph, build_priced_extract_graph,
    build_priced_extract_graph_with_works, bundle_element_classes, extract_fact_tables,
    sum_chosen_work,
};
use crate::rules::{carry_rulesets, declare_term_language, facts_ruleset, sourced_rulesets};
use crate::scan_rules::{
    ChunkSpec, chunk_rulesets, chunk_stateful_ruleset, declare_chunk_language,
    declare_token_language, token_affine_ruleset,
};
use crate::validate::{
    ValidationError, validate_extracted_chunk_arena, validate_extracted_structural_arena,
    validate_extracted_term_arena, validate_extracted_token_arena,
};
use rime_facts::FactsError;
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

/// Maximum distinct immutable header strings retained in the process-wide header cache.
const IMMUTABLE_HEADERS_HELD: usize = 64;

/// Process-wide cache of IMMUTABLE rendered egglog header strings only (zero mutable `EGraph`
/// state is ever cached, cloned, pushed, or popped across independent jobs).
static IMMUTABLE_HEADER_CACHE: OnceLock<RwLock<BTreeMap<String, Arc<str>>>> = OnceLock::new();

fn cached_immutable_header(header_key: &str, build_header: impl FnOnce() -> String) -> Arc<str> {
    let cache = IMMUTABLE_HEADER_CACHE.get_or_init(|| RwLock::new(BTreeMap::new()));
    if let Ok(guard) = cache.read()
        && let Some(existing) = guard.get(header_key)
    {
        return Arc::clone(existing);
    }
    let rendered: Arc<str> = Arc::from(build_header());
    if let Ok(mut guard) = cache.write() {
        if guard.len() >= IMMUTABLE_HEADERS_HELD && !guard.contains_key(header_key) {
            if let Some(first_key) = guard.keys().next().cloned() {
                guard.remove(&first_key);
            }
        }
        guard.insert(header_key.to_owned(), Arc::clone(&rendered));
    }
    rendered
}

/// Constructs a brand-new isolated `EGraph::default()` initialized with an immutable header
/// (zero `(push)`/`(pop)` or `EGraph::clone()` state sharing across independent jobs).
fn open_fresh_egraph(
    header_key: &str,
    build_header: impl FnOnce() -> String,
) -> Result<EGraph, AlgebraError> {
    let header = cached_immutable_header(header_key, build_header);
    let mut egraph = EGraph::default();
    egraph
        .parse_and_run_program(None, &header)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    Ok(egraph)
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
    #[error("saturation limits overflow: growth={growth}, equations={equations}, depth={depth}, chain_depth={chain_depth}")]
    SaturationOverflow {
        growth: usize,
        equations: usize,
        depth: usize,
        chain_depth: usize,
    },
    #[error("unknown ruleset {0:?}")]
    UnknownRuleset(String),
    #[error("egglog execution failed: {0}")]
    Egglog(String),
    #[error("extraction found no valid acyclic DAG for root {0:?}")]
    ExtractionFailed(String),
    #[error("extracted DAG failed boundary validation: {0}")]
    ValidationFailed(#[from] ValidationError),
    #[error("greedy extraction priced {greedy:.6e} above exact optimum {exact:.6e}")]
    GreedyDearerThanExact { greedy: f64, exact: f64 },
    #[error(transparent)]
    Facts(#[from] FactsError),
    #[error("product pricing failed: {0}")]
    Product(String),
}

impl Saturation {
    pub fn new(growth: usize, depth: usize) -> Result<Self, AlgebraError> {
        if growth < 1 || depth < 1 {
            return Err(AlgebraError::InvalidSaturation { growth, depth });
        }
        Ok(Self { growth, depth })
    }

    pub fn checked_limits(
        self,
        equations: usize,
        chain_depth: usize,
    ) -> Result<(usize, usize), AlgebraError> {
        let eq_n = if equations == 0 { 1 } else { equations };
        let dep_n = if chain_depth == 0 { 1 } else { chain_depth };
        let node_limit = self.growth.checked_mul(eq_n).ok_or(AlgebraError::SaturationOverflow {
            growth: self.growth,
            equations: eq_n,
            depth: self.depth,
            chain_depth: dep_n,
        })?;
        let iter_limit = self.depth.checked_mul(dep_n).ok_or(AlgebraError::SaturationOverflow {
            growth: self.growth,
            equations: eq_n,
            depth: self.depth,
            chain_depth: dep_n,
        })?;
        Ok((node_limit, iter_limit))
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

/// Runs a custom language header + fact schedule + ruleset sequence (`derive`, `derive_moments`,
/// `carry`, `Token`/`Affine`, `Chunk`) in a brand-new isolated `EGraph`.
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
    let egraph = open_fresh_egraph(&header_key, || header.to_owned())?;
    let (ser, _before, rep) = run_saturation_on_egraph(
        egraph,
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
fn run_saturation_on_egraph(
    mut egraph: EGraph,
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
    let (node_limit, iter_limit) = saturation.checked_limits(equations, depth)?;

    egraph
        .parse_and_run_program(None, region_program)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    if !facts_schedule.is_empty() {
        egraph
            .parse_and_run_program(None, facts_schedule)
            .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    }

    let before_price = if let Some(spec) = before_price_spec {
        let pre_ser = egraph.serialize(SerializeConfig::default());
        let pre_tables = extract_fact_tables(&pre_ser.egraph);
        let (pre_graph, pre_root, _, pre_works) =
            build_priced_extract_graph_with_works(&pre_ser.egraph, &pre_tables, spec, root_name)
                .map_err(AlgebraError::ExtractionFailed)?;
        match pre_root {
            Some(r) => {
                let failed = PricingFailure::default();
                let greedy = extract_greedy_dag_with(&pre_graph, r, |nodes| {
                    failed.cost(spec.sum_nodes_to_cost(&pre_works, nodes))
                });
                failed.checked()?;
                match greedy {
                    Some(res) => {
                        let (w, seq_w, main_ex, seq_ex) = sum_chosen_work(
                            &pre_graph,
                            &pre_works,
                            &res.chosen_by_class,
                            r,
                            spec.schedule == PriceSchedule::Carry,
                        )?;
                        let cost = spec.summed_work_to_cost(&w, &seq_w, main_ex, seq_ex);
                        Some((cost, w, main_ex + seq_ex))
                    }
                    None => None,
                }
            }
            None => None,
        }
    } else {
        None
    };

    let (fired, iterations, limited) = run_saturation_loop(
        &mut egraph,
        facts_schedule,
        always_run_facts,
        ruleset_ids,
        node_limit,
        iter_limit,
    )?;

    let serialized = egraph.serialize(SerializeConfig::default());
    let nodes = total_table_rows(&mut egraph)?;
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


pub use crate::milp::{MilpSession, MilpStepProblem, ResolvedMilpChoices, ResolvedMilpOutcome};
#[cfg(test)]
#[cfg(test)]
use crate::milp::validate_milp_primal_reply;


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
    let failed = PricingFailure::default();
    let chosen = if exact {
        let greedy_seed = extract_greedy_dag_with(&extract_graph, root_cls, |nodes| {
            failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes))
        });
        failed.checked()?;
        let greedy_seed = greedy_seed.ok_or_else(|| {
            AlgebraError::ExtractionFailed("greedy seed extraction returned None".into())
        })?;
        let mut eval = RegionRawWorkEvaluator::new(price_spec, &node_works);
        let can_prune = eval.can_prune();
        let solved = extract_exact_dag_monotone_slice(
            &extract_graph,
            root_cls,
            exact_step_budget,
            can_prune,
            greedy_seed,
            |_chosen, nodes, len, out| eval.eval_into(&nodes[..len], out),
            |_chosen, nodes| failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes)),
        );
        eval.failure()?;
        failed.checked()?;
        match solved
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
                )?;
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
                )?;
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
            failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes))
        });
        failed.checked()?;
        let greedy = greedy
            .ok_or_else(|| AlgebraError::ExtractionFailed("greedy extraction returned None".into()))?;
        if checked {
            // Pass the ACTUAL checked greedy candidate into the zero-allocation monotone B&B
            // evaluator so both B&B and any external MILP compare against and retain THIS candidate.
            let mut eval = RegionRawWorkEvaluator::new(price_spec, &node_works);
            let can_prune = eval.can_prune();
            let solved = extract_exact_dag_monotone_slice(
                &extract_graph,
                root_cls,
                exact_step_budget,
                can_prune,
                greedy.clone(),
                |_chosen, nodes, len, out| eval.eval_into(&nodes[..len], out),
                |_chosen, nodes| failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes)),
            );
            eval.failure()?;
            failed.checked()?;
            match solved
                .ok_or_else(|| AlgebraError::ExtractionFailed("oracle exact check returned None".into()))?
            {
                ExactExtraction::Solved(opt) => {
                    let opt_cost = price_spec.sum_nodes_to_cost(&node_works, &opt.chosen_nodes)?;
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
                        )?;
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
                    )?;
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
    )?;
    let total_cost =
        price_spec.summed_work_to_cost(&total_work, &total_seq_work, main_extra, seq_extra);
    let arena = reconstruct_term_dag(&extract_graph, root_cls, &chosen)
        .ok_or_else(|| AlgebraError::ExtractionFailed("DAG reconstruction failed".into()))?;
    let _ = validate_extracted_term_arena(&arena, price_spec, None)?;

    let stable_arena = if also_extract_stable {
        let mut stable_spec = price_spec.clone();
        stable_spec.stable = true;
        let (st_graph, st_root, _, st_works) =
            build_priced_extract_graph_with_works(ser_eg, tables, &stable_spec, root_name)
                .map_err(AlgebraError::ExtractionFailed)?;
        let st_res = st_root.and_then(|st_cls| {
            extract_greedy_dag_with(&st_graph, st_cls, |nodes| {
                failed.cost(stable_spec.sum_nodes_to_cost(&st_works, nodes))
            })
        });
        failed.checked()?;
        if let Some(st_cls) = st_root
            && let Some(st_res) = st_res
            && let Some(st_arena) = reconstruct_term_dag(&st_graph, st_cls, &st_res)
        {
            let _ = validate_extracted_term_arena(&st_arena, &stable_spec, None)?;
            Some((st_arena, st_res.total_cost))
        } else {
            None
        }
    } else {
        None
    };

    let mut variant_arenas = Vec::new();
    if max_variants > 1 {
        let variants = extract_multiple_with(&extract_graph, root_cls, max_variants, |nodes| {
            failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes))
        });
        failed.checked()?;
        for var_res in variants {
            if let Some(var_arena) = reconstruct_term_dag(&extract_graph, root_cls, &var_res) {
                let _ = validate_extracted_term_arena(&var_arena, price_spec, None)?;
                variant_arenas.push((var_arena, var_res.total_cost));
            }
        }
    }

    let mut per_root_out = Vec::new();
    if per_root_variants > 0 {
        let elem_classes = bundle_element_classes(&extract_graph, root_cls);
        if let Some(exp) = price_spec.expected_roots.as_deref()
            && elem_classes.len() != exp.len()
        {
            return Err(ValidationError::RootCountMismatch {
                got: elem_classes.len(),
                expected: exp.len(),
            }
            .into());
        }
        for (elem_idx, elem_cls) in elem_classes.into_iter().enumerate() {
            let single_expected = price_spec
                .expected_roots
                .as_deref()
                .and_then(|roots| roots.get(elem_idx))
                .map(std::slice::from_ref);
            let mut forms = Vec::new();
            let variants =
                extract_multiple_with(&extract_graph, elem_cls, per_root_variants, |nodes| {
                    failed.cost(price_spec.sum_nodes_to_cost(&node_works, nodes))
                });
            failed.checked()?;
            for var_res in variants {
                if let Some(var_arena) = reconstruct_term_dag(&extract_graph, elem_cls, &var_res) {
                    let _ = validate_extracted_term_arena(&var_arena, price_spec, single_expected)?;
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
    let header_key = if coupled {
        "scan_token_coupled_v1"
    } else {
        "scan_token_plain_v1"
    };
    let rs = token_affine_ruleset(coupled);
    let mut egraph = open_fresh_egraph(header_key, || {
        let mut header = declare_token_language();
        rs.write_egglog(&mut header);
        header
    })?;
    egraph
        .parse_and_run_program(None, program)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    let sized = sized_hint.unwrap_or(total_table_rows(&mut egraph)?);
    let (node_limit, iter_limit) = saturation.checked_limits(sized, chain_depth)?;
    let label = if coupled {
        "a coupled scan's token"
    } else {
        "a scan's token"
    };
    let (fired, iterations, limited) = run_saturation_loop(
        &mut egraph,
        "",
        false,
        &[(label, rs.egglog_id)],
        node_limit,
        iter_limit,
    )?;
    let nodes = total_table_rows(&mut egraph)?;
    let serialized = egraph.serialize(SerializeConfig::default());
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
        let _ = validate_extracted_token_arena(&arena)?;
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
    let mut egraph = open_fresh_egraph(&header_key, || header)?;
    egraph
        .parse_and_run_program(None, program)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    let sized = total_table_rows(&mut egraph)?;
    let (node_limit, iter_limit) = saturation.checked_limits(sized, root_depth)?;
    let label = "a scan's chunk";
    // Match `linear_scan._chunk_rules`: each iteration runs both identities and shape closure.
    let mut iterations = 0usize;
    let mut matches = 0usize;
    let mut limited = false;
    loop {
        if iterations >= iter_limit || total_table_rows(&mut egraph)? > node_limit {
            limited = true;
            break;
        }
        let outputs = egraph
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
    let sat_nodes = total_table_rows(&mut egraph)?;
    egraph
        .parse_and_run_program(None, "(run-schedule (saturate rs_chunk_stateful))")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;

    let serialized = egraph.serialize(SerializeConfig::default());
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

    // ONE unified dependency-aware chunk price across greedy selection, exact B&B, MILP,
    // and reported `critical_work` (longest dependency-chain span summed along DAG edges).
    let failed = PricingFailure::default();
    let greedy = extract_greedy_dag_with_choices(&graph, root_cls, |choices, _nodes, cls| {
        failed.cost(
            price_spec
                .price_dag_work_and_cost(&graph, &node_works, choices, cls)
                .map(|(_, cost)| cost),
        )
    });
    failed.checked()?;
    let greedy = greedy.ok_or_else(|| {
        AlgebraError::ExtractionFailed("Chunk greedy extraction returned None".into())
    })?;
    if checked {
        let mut ceval = ChunkCriticalPathEvaluator::new(&graph, price_spec, &node_works);
        let can_prune = ceval.can_prune();
        let solved = extract_exact_dag_monotone_slice(
            &graph,
            root_cls,
            exact_step_budget,
            can_prune,
            greedy.clone(),
            |chosen_by_cls, nodes, len, out| {
                ceval.eval_into(chosen_by_cls, &nodes[..len], root_cls, out);
            },
            |chosen_by_cls, _nodes| {
                failed.cost(
                    price_spec
                        .price_dag_work_and_cost(&graph, &node_works, chosen_by_cls, root_cls)
                        .map(|(_, cost)| cost),
                )
            },
        );
        ceval.failure()?;
        failed.checked()?;
        match solved.ok_or_else(|| {
            AlgebraError::ExtractionFailed("Chunk exact oracle returned None".into())
        })? {
            ExactExtraction::Solved(opt) => {
                let (_, opt_cost) = price_spec.price_dag_work_and_cost(
                    &graph,
                    &node_works,
                    &opt.chosen_by_class,
                    root_cls,
                )?;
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
                let (critical_work, greedy_cost) = price_spec.price_dag_work_and_cost(
                    &graph,
                    &node_works,
                    &greedy_fallback.chosen_by_class,
                    root_cls,
                )?;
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
                )?;
                return Ok(ChunkDeriveOutcome::NeedsExternalMilp {
                    report,
                    milp_session: Box::new(session),
                });
            }
        }
    }
    let arena = reconstruct_term_dag(&graph, root_cls, &greedy)
        .ok_or_else(|| AlgebraError::ExtractionFailed("Chunk reconstruction failed".into()))?;
    let _ = validate_extracted_chunk_arena(&arena)?;
    let (critical_work, _) = price_spec.price_dag_work_and_cost(
        &graph,
        &node_works,
        &greedy.chosen_by_class,
        root_cls,
    )?;
    Ok(ChunkDeriveOutcome::Complete {
        report,
        arena,
        critical_work,
    })
}

/// Isolated `egglog::EGraph` session for multi-phase interactive derivations (`derive.py`)
/// and soundness tests (brand-new `EGraph::default()` per session, zero cross-session reuse).
pub struct EGraphSession {
    egraph: Option<EGraph>,
}

impl EGraphSession {
    pub fn open(header: &str) -> Result<Self, AlgebraError> {
        let header_key = blake3::hash(header.as_bytes()).to_hex().to_string();
        let egraph = open_fresh_egraph(&header_key, || header.to_owned())?;
        Ok(Self {
            egraph: Some(egraph),
        })
    }

    fn egraph_mut(&mut self) -> Result<&mut EGraph, AlgebraError> {
        self.egraph
            .as_mut()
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
            Err(err) => Err(AlgebraError::Egglog(err.to_string())),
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
            Err(err) => Err(AlgebraError::Egglog(err.to_string())),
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
            Err(err) => Err(AlgebraError::Egglog(err.to_string())),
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
        let decoupled_limit = depth
            .max(1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| {
                AlgebraError::Egglog(format!("derivation depth {depth} overflows decoupled limit"))
            })?;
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
        let mut part_sides: Vec<u8> = Vec::new();
        for (idx, sh) in step_handles.iter().enumerate() {
            if self.has_value(&format!("(weighed {sh})"))? {
                accumulating.push(idx);
                if self.has_value(&format!("(rescaled_by {sh})"))? {
                    rescaling.push(idx);
                    part_exprs.push(format!("(rescaled_by {sh})"));
                    part_sides.push(0b01);
                }
                part_exprs.push(format!("(weighed {sh})"));
                part_sides.push(0b01);
                part_exprs.push(format!("(weighted {sh})"));
                part_sides.push(0b01);
            } else if self.has_value(&format!("(summand {sh})"))? {
                adding.push(idx);
                part_exprs.push(format!("(rescaled_by {sh})"));
                part_sides.push(0b01);
                part_exprs.push(format!("(summand {sh})"));
                part_sides.push(0b01);
                part_exprs.push(format!("(summed_terms {sh})"));
                part_sides.push(0b01);
            }
        }

        let mut merging = Vec::new();
        for (idx, mh) in merge_handles.iter().enumerate() {
            if self.has_value(&format!("(merge_factors {mh})"))? {
                merging.push(idx);
                part_exprs.push(format!("(merge_factors {mh})"));
                part_sides.push(0b11);
                part_exprs.push(format!("(merge_second {mh})"));
                part_sides.push(0b11);
            }
        }

        let mut all_items: Vec<&str> = Vec::with_capacity(root_handles.len() + part_exprs.len());
        let mut allowed_sides: Vec<u8> = Vec::with_capacity(root_handles.len() + part_exprs.len());
        let step_count = step_handles.len();
        let merge_end = step_count + merge_handles.len();
        for (idx, h) in root_handles.iter().enumerate() {
            all_items.push(h.as_str());
            allowed_sides.push(if idx >= step_count && idx < merge_end {
                0b11
            } else {
                0b01
            });
        }
        for (p, &sides) in part_exprs.iter().zip(part_sides.iter()) {
            all_items.push(p.as_str());
            allowed_sides.push(sides);
        }
        let vec_expr = if all_items.is_empty() {
            "(vec-empty)".to_string()
        } else {
            format!("(vec-of {})", all_items.join(" "))
        };
        self.run_program(&format!("(set (rime_root \"derive\") (TermBundle {vec_expr}))"))?;

        let mut derive_spec = price_spec.clone();
        derive_spec.allowed_state_sides = Some(allowed_sides);
        let extraction = self.extract_priced(
            &derive_spec,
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
        let (node_limit, iter_limit) = saturation.checked_limits(equations, depth)?;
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
            Err(err) => Err(err),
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
        let arena = reconstruct_term_dag(&graph, root_cls, &res)
            .ok_or_else(|| AlgebraError::ExtractionFailed("session DAG reconstruction failed".into()))?;
        let _ = validate_extracted_structural_arena(&arena)?;
        Ok(arena)
    }

    pub fn close(&mut self) {
        let _ = self.egraph.take();
    }
}

impl Drop for EGraphSession {
    fn drop(&mut self) {
        self.close();
    }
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
    let mut egraph = open_fresh_egraph("term_facts_only_v2", || {
        let mut header = declare_term_language();
        facts_ruleset().write_egglog(&mut header);
        header
    })?;
    egraph
        .parse_and_run_program(None, region_program)
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    egraph
        .parse_and_run_program(None, "(run-schedule (saturate rs_facts))")
        .map_err(|err| AlgebraError::Egglog(err.to_string()))?;
    let pre_ser = egraph.serialize(SerializeConfig::default());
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
    let failed = PricingFailure::default();
    let res = extract_greedy_dag_with(&pre_graph, root_cls, |nodes| {
        failed.cost(price_spec.sum_nodes_to_cost(&pre_works, nodes))
    });
    failed.checked()?;
    let res = res.ok_or_else(|| {
        AlgebraError::ExtractionFailed("traced region extraction returned None".into())
    })?;
    let arena = reconstruct_term_dag(&pre_graph, root_cls, &res)
        .ok_or_else(|| AlgebraError::ExtractionFailed("traced region DAG reconstruction failed".into()))?;
    let _ = validate_extracted_term_arena(&arena, price_spec, None)?;
    let (w, seq_w, main_ex, seq_ex) = sum_chosen_work(
        &pre_graph,
        &pre_works,
        &res.chosen_by_class,
        root_cls,
        price_spec.schedule == PriceSchedule::Carry,
    )?;
    let cost = price_spec.summed_work_to_cost(&w, &seq_w, main_ex, seq_ex);
    Ok((cost, w))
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
    let egraph = open_fresh_egraph(&key_parts, || {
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
    run_saturation_on_egraph(
        egraph,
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
    use crate::extract::{ExactExtraction, ExtractionResult, FEASIBLE_SLACK, Level, extract_exact_dag};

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

    #[test]
    fn milp_session_searches_optimal_prefix_with_nogood_cut_and_enforces_contract() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // Real hardware-Work counterexample on SM90 `Walk`:
        // - Level 0 = max(cuda, special, ...) seconds; Level 1 = sum(cuda + special + ...) seconds.
        // - Candidate A: large span (pure level-0 peak T on Walk) + larger operations (large level-1 tiebreak).
        // - Candidate B: same span (exact same level-0 peak T) + smaller operations (smaller level-1 tiebreak -> true optimum!).
        // - Candidate C: slightly larger span (`*(1 + 1e-7)`, admitted under FEASIBLE_SLACK=1e-6) + 0 operations (lowest level 1!).
        // Also add Candidate D with `extra = +inf` to exercise `InfProbe` strict reply validation.
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let work_a = Work {
            span: 1_000_000_000.0,
            operations: 100_000.0,
            ..Work::default()
        };
        let work_b = Work {
            span: 1_000_000_000.0,
            operations: 10_000.0,
            ..Work::default()
        };
        let work_c = Work {
            span: 1_000_000_100.0, // +1e-7 relative -> admitted under FEASIBLE_SLACK=1e-6
            operations: 0.0,
            ..Work::default()
        };
        let work_inf = Work {
            operations: 1.0,
            ..Work::default()
        };
        let node_works = vec![
            (work_a.clone(), false, 0.0),
            (work_b.clone(), false, 0.0),
            (work_c.clone(), false, 0.0),
            (work_inf.clone(), false, f64::INFINITY),
            (Work::default(), false, 0.0),
        ];

        let mut g = ExtractGraph::new(2, 2);
        let na = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_a, 0.0, false));
        let nb = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_b, 0.0, false));
        let nc = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_c, 0.0, false));
        let nd = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_inf, f64::INFINITY, false));
        let nlit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2));
        assert_eq!((na, nb, nc, nd, nlit), (0, 1, 2, 3, 4));

        // Verify the real SM90 Work ordering matches the counterexample structure:
        // level 0: A == B < C (within 1e-6); level 1: C < B < A!
        let cost_a = spec.sum_nodes_to_cost(&node_works, &[na]).unwrap();
        let cost_b = spec.sum_nodes_to_cost(&node_works, &[nb]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[nc]).unwrap();
        assert_eq!(cost_a.levels[0].valued(), cost_b.levels[0].valued());
        assert!(cost_c.levels[0].valued() > cost_a.levels[0].valued());
        assert!(cost_c.levels[0].valued() < cost_a.levels[0].valued() * (1.0 + FEASIBLE_SLACK));
        assert!(cost_c.levels[1].valued() < cost_b.levels[1].valued());
        assert!(cost_b.levels[1].valued() < cost_a.levels[1].valued());

        // Empty Work table MUST be rejected (zero empty-work production alternative).
        let greedy = extract_greedy_dag_with(&g, 0, |ns| spec.sum_nodes_to_cost(&node_works, ns).unwrap()).unwrap();
        let base_empty = build_milp_base(&g, 0);
        assert!(
            MilpSession::new_region(
                g.clone(),
                Vec::new(),
                spec.clone(),
                0,
                true,
                false,
                greedy.clone(),
                greedy.total_cost.clone(),
                Work::default(),
                Work::default(),
                0.0,
                base_empty,
            )
            .is_err()
        );

        let build_valid_sol = |step: &MilpStepProblem, pick_col: usize| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            sol[nlit] = 1.0;
            // Populate continuous level bound variables strictly satisfying every `-val*y + b >= 0` row.
            let n_rows = step.row_lower.len();
            for r in 0..n_rows {
                let start = step.row_indptr[r] as usize;
                let end = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut rhs_needed = 0.0f64;
                for k in start..end {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] < 0.5 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if (c == pick_col || c == nlit) && a < 0.0 {
                        rhs_needed += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && rhs_needed > sol[bc]
                {
                    sol[bc] = rhs_needed;
                }
            }
            let mut obj = 0.0;
            for j in 0..step.width {
                obj += step.cost_vec[j] * sol[j];
            }
            (obj, sol)
        };

        let base = build_milp_base(&g, 0);
        let mut sess = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost.clone(),
            work_b.clone(),
            Work::default(),
            0.0,
            base,
        )
        .unwrap();

        // Premature finish before solving MUST fail (no silent greedy fallback).
        assert!(sess.finish().is_err());

        // Step 0: InfProbe for candidate D (`extra = +inf`).
        let inf_step = sess.next_step().unwrap().expect("InfProbe step");
        // Calling next_step again while pending MUST fail!
        assert!(sess.next_step().is_err());
        // InfProbe with opt_value <= 0.5 MUST still validate the mask (all-zero mask rejected!).
        assert!(sess.submit_solution(0.0, &vec![0.0; inf_step.width], Some(0.0)).is_err());
        // InfProbe claiming opt_value=0.0 while selecting the infinite col MUST fail!
        let mut bad_inf = vec![0.0; inf_step.width];
        bad_inf[nd] = 1.0;
        assert!(sess.submit_solution(0.0, &bad_inf, Some(0.0)).is_err());
        // Valid finite witness (candidate A) resolves InfProbe cleanly and fixes D's upper bound to 0.
        let (inf_obj, inf_sol) = build_valid_sol(&inf_step, na);
        assert_eq!(inf_obj, 0.0);
        sess.submit_solution(inf_obj, &inf_sol, Some(0.0)).unwrap();

        // Level 0 solve: test strict reply validation before accepting candidate A.
        let step0 = sess.next_step().unwrap().expect("level 0 step");
        assert!(sess.next_step().is_err());
        let (obj_a0, sol_a0) = build_valid_sol(&step0, na);
        // Zeroed bound variable despite positive level-0 cost MUST be rejected!
        let mut zero_bound = vec![0.0; step0.width];
        zero_bound[na] = 1.0;
        assert!(sess.submit_solution(0.0, &zero_bound, Some(0.0)).is_err());
        // Mismatched opt_value != c·x MUST be rejected!
        assert!(sess.submit_solution(obj_a0 + 0.5, &sol_a0, Some(obj_a0)).is_err());
        // Dual bound > opt_value MUST be rejected!
        assert!(sess.submit_solution(obj_a0, &sol_a0, Some(obj_a0 + 0.5)).is_err());
        // Non-binary & duplicate & NaN MUST be rejected!
        let mut nonbin = sol_a0.clone();
        nonbin[na] = 0.6;
        assert!(sess.submit_solution(obj_a0, &nonbin, Some(obj_a0)).is_err());
        let mut dup = sol_a0.clone();
        dup[nb] = 1.0;
        assert!(sess.submit_solution(obj_a0, &dup, Some(obj_a0)).is_err());
        assert!(sess.submit_solution(f64::NAN, &sol_a0, Some(obj_a0)).is_err());
        // Valid certified submission of A at level 0.
        sess.submit_solution(obj_a0, &sol_a0, Some(obj_a0)).unwrap();
        assert!(sess.finish().is_err());

        // Level 1 solve (attempt 1): solver picks slack-admitted C (worse level 0, cheaper level 1).
        let step1 = sess.next_step().unwrap().expect("level 1 step");
        let rows_before_cut = step1.row_lower.len();
        let (obj_c1, sol_c1) = build_valid_sol(&step1, nc);
        sess.submit_solution(obj_c1, &sol_c1, Some(obj_c1)).unwrap();

        // Session MUST retry level 1 with an added no-good cut excluding C!
        let step1_retry = sess
            .next_step()
            .unwrap()
            .expect("must retry level 1 with no-good cut instead of abandoning level");
        assert!(step1_retry.row_lower.len() > rows_before_cut);
        // Re-submitting excluded C MUST now be rejected by CSR cut residual validation!
        assert!(sess.submit_solution(obj_c1, &sol_c1, Some(obj_c1)).is_err());

        // Retry submission picks exact optimum B with certified dual bound.
        let (obj_b1, sol_b1) = build_valid_sol(&step1_retry, nb);
        sess.submit_solution(obj_b1, &sol_b1, Some(obj_b1)).unwrap();
        assert!(sess.next_step().unwrap().is_none());
        assert!(sess.is_certified());

        let outcome = sess.finish().expect("certified MilpSession finishes cleanly");
        assert!(outcome.certified_global);
        assert_eq!(outcome.total_cost.levels[0].valued(), cost_b.levels[0].valued());
        assert_eq!(outcome.total_cost.levels[1].valued(), cost_b.levels[1].valued());

        // Also verify feasible-only (no dual bound) vs globally certified distinction:
        let base2 = build_milp_base(&g, 0);
        let mut sess_feas = MilpSession::new_region(
            g,
            node_works,
            spec,
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost,
            work_b,
            Work::default(),
            0.0,
            base2,
        )
        .unwrap();
        let s_inf = sess_feas.next_step().unwrap().unwrap();
        let (o_i, x_i) = build_valid_sol(&s_inf, na);
        sess_feas.submit_solution(o_i, &x_i, None).unwrap();
        let s0 = sess_feas.next_step().unwrap().unwrap();
        let (o0, x0) = build_valid_sol(&s0, nb);
        sess_feas.submit_solution(o0, &x0, None).unwrap();
        let s1 = sess_feas.next_step().unwrap().unwrap();
        let (o1, x1) = build_valid_sol(&s1, nb);
        sess_feas.submit_solution(o1, &x1, None).unwrap();
        assert!(sess_feas.next_step().unwrap().is_none());
        assert!(!sess_feas.is_certified());
        // Strict `finish()` refuses uncertified feasible-only replies; `finish_feasible()` reports `certified_global == false`.
        assert!(sess_feas.finish().is_err());
        let feas_out = sess_feas.finish_feasible().unwrap();
        assert!(!feas_out.certified_global);

        // Saturation::checked_limits rejects usize overflow loudly.
        let huge = Saturation::new(usize::MAX, 4).unwrap();
        assert!(huge.checked_limits(2, 1).is_err());
        assert!(Saturation::new(0, 4).is_err());
    }

    #[test]
    fn chunk_selection_milp_and_reporting_use_unified_dependency_chain_span() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // Construct a Chunk e-graph comparing:
        // - Candidate 0 (root -> class 1): `ChunkPlain(ChunkSubstituted)` where EACH has `span = 2*64 = 128`,
        //   so dependency-chain span = `256` (while max individual span was falsely `128`), and low ops.
        // - Candidate 1 (root leaf): single loop with `span = 128` and slightly higher ops (still strictly
        //   latency-bound on H100 Walk schedule so total span 128 beats total span 256!).
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            precision_names: vec!["default".into()],
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let w_plain = Work {
            operations: 100.0,
            span: 128.0,
            ..Work::default()
        };
        let w_sub = Work {
            operations: 100.0,
            span: 128.0,
            ..Work::default()
        };
        let w_single = Work {
            operations: 400.0,
            span: 128.0,
            ..Work::default()
        };

        let mut g = ExtractGraph::new(2, 2);
        let n_chain = g.add_node(0, "ChunkPlain", vec![1], MultiLevelCost::from_walk(&w_plain, &target, 0.0));
        let n_single = g.add_node(0, "ChunkPrefix", vec![], MultiLevelCost::from_walk(&w_single, &target, 0.0));
        let n_sub = g.add_node(1, "ChunkEntering", vec![], MultiLevelCost::from_walk(&w_sub, &target, 0.0));
        let cworks = vec![(w_plain, 0.0), (w_single, 0.0), (w_sub, 0.0)];

        // 1. Greedy with dependency-chain span MUST pick `n_single` (span 128 < span 256).
        let greedy = extract_greedy_dag_with_choices(&g, 0, |choices, _nodes, cls| {
            cspec.price_dag_work_and_cost(&g, &cworks, choices, cls).unwrap().1
        })
        .unwrap();
        assert_eq!(greedy.chosen_by_class.get(&0), Some(&n_single));

        // 2. Zero-allocation B&B (`ChunkCriticalPathEvaluator`) MUST agree and pick `n_single`.
        let mut ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
        let ExactExtraction::Solved(exact_res) = extract_exact_dag_monotone_slice(
            &g,
            0,
            1024,
            ceval.can_prune(),
            greedy.clone(),
            |chosen_by_cls, nodes, len, out| ceval.eval_into(chosen_by_cls, &nodes[..len], 0, out),
            |chosen_by_cls, _nodes| cspec.price_dag_work_and_cost(&g, &cworks, chosen_by_cls, 0).unwrap().1,
        )
        .unwrap() else {
            panic!("expected solved chunk B&B");
        };
        assert_eq!(exact_res.chosen_by_class.get(&0), Some(&n_single));
        let (rep_work, rep_cost) =
            cspec.price_dag_work_and_cost(&g, &cworks, &exact_res.chosen_by_class, 0).unwrap();
        assert_eq!(rep_work.span, 128.0);
        assert_eq!(rep_cost, exact_res.total_cost);

        // 3. Chunk MILP MUST include `t_c` span propagation rows forcing `t_root >= 256` when
        //    `n_chain + n_sub` is chosen (so a bogus `t_root = 128` for `n_chain + n_sub` is REJECTED!).
        let base = build_milp_base(&g, 0);
        let mut sess = MilpSession::new_chunk(
            g.clone(),
            cworks.clone(),
            cspec.clone(),
            0,
            true,
            greedy.clone(),
            greedy.total_cost.clone(),
            rep_work,
            base,
        )
        .unwrap();
        let step0 = sess.next_step().unwrap().unwrap();
        assert!(
            step0.width > sess.base.width,
            "Chunk MILP must allocate linear critical-path span variables t_c"
        );
        // Find column indices for `n_chain`, `n_sub`, `n_single`.
        let col_chain = sess.base.candidate_node_ids.iter().position(|&id| id == n_chain).unwrap();
        let col_sub = sess.base.candidate_node_ids.iter().position(|&id| id == n_sub).unwrap();
        let col_single = sess.base.candidate_node_ids.iter().position(|&id| id == n_single).unwrap();
        let bound_col = sess.base.candidate_node_ids.len() + sess.base.num_order_vars;
        let t_root = sess.chunk_root_span_var.unwrap();
        // Attempting to claim `t_root = 128` for `n_chain + n_sub` MUST be rejected by span propagation!
        let mut fake_chain = vec![0.0; step0.width];
        fake_chain[col_chain] = 1.0;
        fake_chain[col_sub] = 1.0;
        fake_chain[t_root] = 128.0;
        fake_chain[t_root + 1] = 128.0;
        fake_chain[bound_col] = 1.0;
        assert!(sess.submit_solution(1.0, &fake_chain, Some(1.0)).is_err());

        // Valid assignment for `n_single` (`t_root = 128`) MUST pass all CSR checks cleanly!
        let mut ok_single = vec![0.0; step0.width];
        ok_single[col_single] = 1.0;
        ok_single[t_root] = 128.0;
        // Compute exact bound_var required by CSR rows for `ok_single`.
        for r in 0..step0.row_lower.len() {
            let s = step0.row_indptr[r] as usize;
            let e = step0.row_indptr[r + 1] as usize;
            let mut has_b = false;
            let mut req = 0.0f64;
            for k in s..e {
                let c = step0.row_indices[k] as usize;
                let a = step0.row_data[k];
                if c == bound_col && a == 1.0 {
                    has_b = true;
                } else if a < 0.0 {
                    req += -a * ok_single[c];
                }
            }
            if has_b && req > ok_single[bound_col] {
                ok_single[bound_col] = req;
            }
        }
        let obj0 = ok_single[bound_col];
        sess.submit_solution(obj0, &ok_single, Some(obj0)).unwrap();
    }

    #[test]
    fn milp_session_separates_numerical_tolerance_from_exact_certification_and_greedy_flag() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        // Two feasible DAGs separated by `2^-24` (strictly ordered, well within `FEASIBLE_SLACK = 1e-6`).
        let work_worse = Work {
            operations: 1_000_000_000.0,
            ..Work::default()
        };
        let work_better = Work {
            operations: 1_000_000_000.0 * (1.0 - f64::from_bits(0x3E70_0000_0000_0000)), // 1 - 2^-24
            ..Work::default()
        };
        let node_works = vec![
            (work_worse.clone(), false, 0.0),
            (work_better.clone(), false, 0.0),
            (Work::default(), false, 0.0),
        ];

        let mut g = ExtractGraph::new(2, 2);
        let n_worse = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_worse, 0.0, false));
        let n_better = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_better, 0.0, false));
        let n_lit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2));
        let cost_worse = spec.sum_nodes_to_cost(&node_works, &[n_worse, n_lit]).unwrap();
        let cost_better = spec.sum_nodes_to_cost(&node_works, &[n_better, n_lit]).unwrap();
        assert_eq!(cost_better.cmp_exact(&cost_worse), std::cmp::Ordering::Less);
        assert!(!cost_worse.is_dearer_than(&cost_better));

        let build_sol = |step: &MilpStepProblem, pick_col: usize| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            sol[n_lit] = 1.0;
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] < 0.5 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if (c == pick_col || c == n_lit) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        let greedy_worse = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, n_worse), (1, n_lit)]),
            chosen_nodes: vec![n_worse, n_lit],
            total_cost: cost_worse.clone(),
        };

        // 1. Suboptimal reply (`n_worse`) with truthful dual bound (`obj_better`, gap `2^-24 < 1e-6`):
        //    numerical solver converged (`solver_within_tol == true`), but exact global certification MUST be false!
        let mut sess_gap = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some(step) = sess_gap.next_step().unwrap() {
            let (obj_w, sol_w) = build_sol(&step, n_worse);
            let (obj_b, _) = build_sol(&step, n_better);
            sess_gap.submit_solution(obj_w, &sol_w, Some(obj_b)).unwrap();
        }
        assert!(sess_gap.is_solver_within_tol());
        assert!(!sess_gap.is_certified());
        assert!(sess_gap.finish_certified().is_err());
        let gap_out = sess_gap.finish().unwrap();
        assert!(gap_out.solver_within_tol);
        assert!(!gap_out.certified_global);

        // 2. Spoofed primal-as-dual (`dual_bound == Some(obj_w)`) on suboptimal `n_worse`:
        //    independent pure-Rust verification STILL catches `n_better` and refuses `certified_global`!
        let mut sess_spoof = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some(step) = sess_spoof.next_step().unwrap() {
            let (obj_w, sol_w) = build_sol(&step, n_worse);
            sess_spoof.submit_solution(obj_w, &sol_w, Some(obj_w)).unwrap();
        }
        assert!(!sess_spoof.is_certified());
        assert!(sess_spoof.finish_certified().is_err());
        assert!(!sess_spoof.finish().unwrap().certified_global);

        // 3. True optimum (`n_better`) passes independent exact verification (`finish_certified` succeeds).
        let mut sess_opt = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some(step) = sess_opt.next_step().unwrap() {
            let (obj_b, sol_b) = build_sol(&step, n_better);
            sess_opt.submit_solution(obj_b, &sol_b, Some(obj_b)).unwrap();
        }
        assert!(sess_opt.is_certified());
        let opt_out = sess_opt.finish_certified().unwrap();
        assert!(opt_out.certified_global);
        assert_eq!(opt_out.total_cost.levels[0].valued(), cost_better.levels[0].valued());

        // 4. Checked mode (`exact = false, checked = true`) returning strictly dearer greedy (`n_worse`)
        //    within `is_dearer_than`'s tolerance MUST NOT attach the optimum's `certified_global` flag!
        let mut sess_checked = MilpSession::new_region(
            g.clone(),
            node_works,
            spec,
            0,
            false,
            true,
            greedy_worse,
            cost_worse.clone(),
            work_worse,
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some(step) = sess_checked.next_step().unwrap() {
            let (obj_b, sol_b) = build_sol(&step, n_better);
            sess_checked.submit_solution(obj_b, &sol_b, Some(obj_b)).unwrap();
        }
        assert!(sess_checked.is_solver_within_tol());
        assert!(!sess_checked.is_certified());
        assert!(sess_checked.finish_certified().is_err());
        let chk_out = sess_checked.finish().unwrap();
        assert!(chk_out.solver_within_tol);
        assert!(!chk_out.certified_global);
        assert_eq!(chk_out.total_cost.levels[0].valued(), cost_worse.levels[0].valued());
    }

    #[test]
    fn milp_session_carry_inf_probe_rejects_worse_prefix_without_disabling_optimal_inf_branch() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // `Carry` schedule (4 levels: `[seq0, seq1, main0, main1]`):
        // - Branch A (`na_root -> na_main`): `seq0 = T`, `seq1 = 0`, `main0 = +inf`, `main1 = 0`.
        // - Branch C (`nc_root` leaf):       `seq0 = T*(1 + 1e-7)` (admitted under level-0 slack),
        //                                    `seq1 = 0`, `main0 = 0`, `main1 = 0`.
        // Lexicographically `A < C` because level 0 of A is strictly cheaper than C!
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Carry,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let work_a_seq = Work {
            operations: 1_000_000_000.0,
            ..Work::default()
        };
        let work_a_main = Work::default();
        let work_c_seq = Work {
            operations: 1_000_000_100.0, // +1e-7 relative -> inside level-0 FEASIBLE_SLACK
            ..Work::default()
        };

        let mut g = ExtractGraph::new(3, 4);
        let na_root = g.add_node(0, "TermClamp", vec![1, 1, 1], spec.work_to_cost(&work_a_seq, 0.0, true));
        let nc_root = g.add_node(0, "TermLeaf", vec![2], spec.work_to_cost(&work_c_seq, 0.0, true));
        let na_main = g.add_node(
            1,
            "TermLeaf",
            vec![2],
            spec.work_to_cost(&work_a_main, f64::INFINITY, false),
        );
        let n_lit = g.add_node(2, "0", vec![], MultiLevelCost::zero(4));
        let node_works = vec![
            (work_a_seq.clone(), true, 0.0),
            (work_c_seq.clone(), true, 0.0),
            (work_a_main.clone(), false, f64::INFINITY),
            (Work::default(), false, 0.0),
        ];

        let cost_a = spec.sum_nodes_to_cost(&node_works, &[na_root, na_main, n_lit]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[nc_root, n_lit]).unwrap();
        assert!(cost_a.levels[0].valued() < cost_c.levels[0].valued());
        assert!(cost_c.levels[0].valued() < cost_a.levels[0].valued() * (1.0 + FEASIBLE_SLACK));
        assert!(cost_a.levels[2].valued().is_infinite());
        assert_eq!(cost_c.levels[2].valued(), 0.0);

        let greedy = extract_greedy_dag_with(&g, 0, |ns| spec.sum_nodes_to_cost(&node_works, ns).unwrap()).unwrap();
        let base = build_milp_base(&g, 0);
        let col_of = |nid: usize| base.candidate_node_ids.iter().position(|&id| id == nid).unwrap();
        let col_a_root = col_of(na_root);
        let col_c_root = col_of(nc_root);
        let col_a_main = col_of(na_main);
        let col_lit = col_of(n_lit);

        let build_branch_sol = |step: &MilpStepProblem, active_cols: &[usize]| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[col_lit] = 1.0;
            for &c in active_cols {
                sol[c] = 1.0;
            }
            // Assign valid topological order if the base graph contains cyclic order vars.
            if base.num_order_vars >= 2 && active_cols.contains(&col_a_main) {
                let order_base = base.candidate_node_ids.len();
                sol[order_base] = 1.0;
                sol[order_base + 1] = 0.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] < 0.5 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if a < 0.0 && sol[c] > 0.0 {
                        req += -a * sol[c];
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        let mut sess = MilpSession::new_region(
            g,
            node_works,
            spec,
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost,
            work_a_main,
            work_a_seq,
            f64::INFINITY,
            base.clone(),
        )
        .unwrap();

        // Depth 0: optimal branch A.
        let s0 = sess.next_step().unwrap().expect("depth 0");
        let (o0, x0) = build_branch_sol(&s0, &[col_a_root, col_a_main]);
        sess.submit_solution(o0, &x0, Some(o0)).unwrap();

        // Depth 1: optimal branch A (`seq1 = 0`).
        let s1 = sess.next_step().unwrap().expect("depth 1");
        let (o1, x1) = build_branch_sol(&s1, &[col_a_root, col_a_main]);
        sess.submit_solution(o1, &x1, Some(o1)).unwrap();

        // Depth 2 `InfProbe`: `na_main` has `+inf` at level 2. Solver returns slack-admitted C!
        let s2_inf = sess.next_step().unwrap().expect("depth 2 InfProbe");
        assert_eq!(s2_inf.cost_vec[col_a_main], 1.0);
        let rows_before = s2_inf.row_lower.len();
        let (o_c, x_c) = build_branch_sol(&s2_inf, &[col_c_root]);
        assert_eq!(o_c, 0.0);
        sess.submit_solution(o_c, &x_c, Some(0.0)).unwrap();

        // Session MUST retry `InfProbe` with an exact no-good cut excluding C, WITHOUT disabling `na_main`!
        let s2_retry = sess.next_step().unwrap().expect("retried depth 2 InfProbe");
        assert!(s2_retry.row_lower.len() > rows_before);
        assert_eq!(s2_retry.var_upper[col_a_main], 1.0);
        assert_eq!(s2_retry.cost_vec[col_a_main], 1.0);
        // Re-submitting excluded C MUST be rejected!
        assert!(sess.submit_solution(o_c, &x_c, Some(0.0)).is_err());

        // Now only branch A is feasible (`opt_value = 1.0`, `dual_bound = 1.0`).
        let (o_a, x_a) = build_branch_sol(&s2_retry, &[col_a_root, col_a_main]);
        assert_eq!(o_a, 1.0);
        sess.submit_solution(o_a, &x_a, Some(1.0)).unwrap();

        // Depth 3: optimal branch A (`main1 = 0`).
        let s3 = sess.next_step().unwrap().expect("depth 3");
        let (o3, x3) = build_branch_sol(&s3, &[col_a_root, col_a_main]);
        sess.submit_solution(o3, &x3, Some(o3)).unwrap();
        assert!(sess.next_step().unwrap().is_none());

        let outcome = sess.finish_certified().expect("branch A exact-certified globally optimal");
        assert!(outcome.certified_global);
        assert_eq!(outcome.total_cost.levels[0].valued(), cost_a.levels[0].valued());
        assert!(outcome.total_cost.levels[2].valued().is_infinite());
    }

    #[test]
    fn validate_milp_primal_reply_enforces_exact_large_nogood_cuts_and_finiteness() {
        // 1. Large binary no-good cut (`k = 100_002`, where `PRIMAL_TOL * 100_001 > 1.0` would let
        //    an excluded all-ones binary mask pass floating-point CSR slack): exact integer check rejects!
        let k = 100_002usize;
        let cut_cols: Vec<usize> = (0..k).collect();
        let step_cut = MilpStepProblem {
            width: k,
            cost_vec: vec![0.0; k],
            row_data: vec![1.0; k],
            row_indices: (0..k as i32).collect(),
            row_indptr: vec![0, k as i32],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![(k - 1) as f64],
            integrality: vec![1.0; k],
            var_lower: vec![0.0; k],
            var_upper: vec![1.0; k],
        };
        let all_ones = vec![1.0; k];
        assert!(
            validate_milp_primal_reply(&step_cut, std::slice::from_ref(&cut_cols), 0.0, &all_ones, Some(0.0))
                .is_err(),
            "exact binary no-good cut check must reject excluded assignment even at k=100,002"
        );
        let mut valid = all_ones;
        valid[0] = 0.0;
        validate_milp_primal_reply(&step_cut, &[cut_cols], 0.0, &valid, Some(0.0))
            .expect("dropping one variable satisfies the exact binary no-good cut");

        // 2. Non-finite CSR row `lhs` (`f64::MAX + f64::MAX -> +inf`) MUST be rejected!
        let step_row_inf = MilpStepProblem {
            width: 2,
            cost_vec: vec![0.0, 0.0],
            row_data: vec![f64::MAX, f64::MAX],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![0.0],
            row_upper: vec![f64::INFINITY],
            integrality: vec![1.0, 1.0],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        assert!(
            validate_milp_primal_reply(&step_row_inf, &[], 0.0, &[1.0, 1.0], Some(0.0)).is_err(),
            "non-finite CSR row lhs must be rejected"
        );

        // 3. Non-finite objective `c · x` (`f64::MAX + f64::MAX -> +inf`) MUST be rejected!
        let step_obj_inf = MilpStepProblem {
            width: 2,
            cost_vec: vec![f64::MAX, f64::MAX],
            row_data: Vec::new(),
            row_indices: Vec::new(),
            row_indptr: vec![0],
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            integrality: vec![1.0, 1.0],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        assert!(
            validate_milp_primal_reply(&step_obj_inf, &[], f64::MAX, &[1.0, 1.0], Some(f64::MAX))
                .is_err(),
            "non-finite objective evaluation must be rejected"
        );
    }

    #[test]
    fn milp_and_bnb_verify_canonical_chain_price_for_outlasted_dearer_chain() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;
        use rime_facts::work::Chain;

        // A target whose product latency is negative (`-1.0`), outside the monotone domain:
        // - Leaf A: chain `(exposed=2.5)` -> alone `chained(A) == 2.5`.
        // - Leaf B: chain `(exposed=2.5, products=0.5)` -> alone `chained(B) == 2.0`.
        // - In DAG `A + B`, `B.outlasts(A)` prunes `A` in canonical `parallel_chains`, so canonical
        //   price of `A + B` is `2.0` (NOT `max(2.5, 2.0) = 2.5`).
        // - Competing leaf C: `(exposed=2.0 + 2^-24)` -> `2.0 + 2^-24 > 2.0`.
        // Both pure-Rust B&B and `MilpSession::finish_certified` MUST NEVER prune `A + B` or
        // falsely certify `C` (across both Region Walk and Chunk Walk schedules).
        let mut facts = target_by_generation("sm90").unwrap();
        for clocks in facts.clocked.values_mut() {
            clocks.product = Some((-1.0, 0.0));
        }
        let target = PricedTarget::new(facts).unwrap();
        let chain_a = Chain {
            exposed: 2.5,
            ..Chain::default()
        };
        let chain_b = Chain {
            exposed: 2.5,
            products: 0.5,
            ..Chain::default()
        };
        let chain_c = Chain {
            exposed: 2.0 + f64::from_bits(0x3E70_0000_0000_0000), // 2 + 2^-24
            ..Chain::default()
        };
        assert!(chain_a.validate().is_ok());
        assert!(chain_b.validate().is_ok());
        assert!(chain_b.outlasts(&chain_a));

        let work_zero = Work::default();
        let work_a = Work {
            chains: vec![chain_a],
            ..Work::default()
        };
        let work_b = Work {
            chains: vec![chain_b],
            ..Work::default()
        };
        let work_c = Work {
            chains: vec![chain_c],
            ..Work::default()
        };

        // 1. Region Walk schedule:
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let mut g = ExtractGraph::new(4, 2);
        let n_ab = g.add_node(0, "TermClamp", vec![1, 2, 2], spec.work_to_cost(&work_zero, 0.0, false));
        let n_c = g.add_node(0, "TermLeaf", vec![3], spec.work_to_cost(&work_c, 0.0, false));
        let n_a = g.add_node(1, "TermLeaf", vec![3], spec.work_to_cost(&work_a, 0.0, false));
        let n_b = g.add_node(2, "TermLeaf", vec![3], spec.work_to_cost(&work_b, 0.0, false));
        let n_lit = g.add_node(3, "0", vec![], MultiLevelCost::zero(2));
        let node_works = vec![
            (work_zero.clone(), false, 0.0),
            (work_c.clone(), false, 0.0),
            (work_a.clone(), false, 0.0),
            (work_b.clone(), false, 0.0),
            (Work::default(), false, 0.0),
        ];

        let cost_ab = spec.sum_nodes_to_cost(&node_works, &[n_ab, n_a, n_b, n_lit]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[n_c, n_lit]).unwrap();
        assert_eq!(cost_ab.levels[0].valued(), 2.0);
        assert_eq!(cost_ab.cmp_exact(&cost_c), std::cmp::Ordering::Less);

        // RegionRawWorkEvaluator disables subset pruning and evaluates canonical `A + B == 2.0`.
        let mut reg_eval = RegionRawWorkEvaluator::new(&spec, &node_works);
        assert!(!reg_eval.can_prune());
        let seed_c = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, n_c), (3, n_lit)]),
            chosen_nodes: vec![n_c, n_lit],
            total_cost: cost_c.clone(),
        };
        let solved_reg = extract_exact_dag_monotone_slice(
            &g,
            0,
            1024,
            reg_eval.can_prune(),
            seed_c.clone(),
            |_chosen, nodes, len, out| reg_eval.eval_into(&nodes[..len], out),
            |_chosen, nodes| spec.sum_nodes_to_cost(&node_works, nodes).unwrap(),
        )
        .unwrap();
        match solved_reg {
            ExactExtraction::Solved(best) => {
                assert_eq!(best.chosen_by_class.get(&0), Some(&n_ab));
                assert_eq!(best.total_cost.levels[0].valued(), 2.0);
            }
            other => panic!("expected Solved(A+B), got {other:?}"),
        }

        // Helper to build a feasible MILP solution picking column `pick_col` (plus optional lit col).
        let build_leaf_sol = |step: &MilpStepProblem, pick_col: usize, extra_col: Option<usize>| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            if let Some(ec) = extra_col {
                sol[ec] = 1.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] < 0.5
                        && a == 1.0
                        && step.row_lower[r] == 0.0
                        && step.row_upper[r].is_infinite()
                    {
                        bound_col = Some(c);
                    } else if (c == pick_col || extra_col == Some(c)) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        // Region `MilpSession::finish_certified()` MUST refuse suboptimal `C` even with spoofed dual!
        let mut sess_reg = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            seed_c.clone(),
            cost_c.clone(),
            work_c.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        let col_c = sess_reg
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == n_c)
            .unwrap();
        let col_lit = sess_reg
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == n_lit)
            .unwrap();
        while let Some(step) = sess_reg.next_step().unwrap() {
            let (obj_c, sol_c) = build_leaf_sol(&step, col_c, Some(col_lit));
            sess_reg.submit_solution(obj_c, &sol_c, Some(obj_c)).unwrap();
        }
        assert!(!sess_reg.is_certified());
        assert!(sess_reg.finish_certified().is_err());
        assert!(!sess_reg.finish_feasible().unwrap().certified_global);

        // 2. Chunk Walk schedule analogue:
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 0,
            apart: 0,
            across: false,
            readout_stride: 1,
            target,
            schedule: PriceSchedule::Walk,
            precision_names: Vec::new(),
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let mut cg = ExtractGraph::new(3, 2);
        let cn_ab = cg.add_node(0, "ChunkPair", vec![1, 2], cspec.work_to_cost(&work_zero, 0.0));
        let cn_c = cg.add_node(0, "ChunkPrefix", vec![], cspec.work_to_cost(&work_c, 0.0));
        let _cn_a = cg.add_node(1, "ChunkEntering", vec![], cspec.work_to_cost(&work_a, 0.0));
        let _cn_b = cg.add_node(2, "ChunkEntering", vec![], cspec.work_to_cost(&work_b, 0.0));
        let cworks = vec![
            (work_zero, 0.0),
            (work_c.clone(), 0.0),
            (work_a, 0.0),
            (work_b, 0.0),
        ];
        let cseed_c = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, cn_c)]),
            chosen_nodes: vec![cn_c],
            total_cost: cost_c.clone(),
        };
        let mut chunk_eval = ChunkCriticalPathEvaluator::new(&cg, &cspec, &cworks);
        assert!(!chunk_eval.can_prune());
        let solved_chunk = extract_exact_dag_monotone_slice(
            &cg,
            0,
            1024,
            chunk_eval.can_prune(),
            cseed_c.clone(),
            |chosen_by_cls, nodes, len, out| chunk_eval.eval_into(chosen_by_cls, &nodes[..len], 0, out),
            |chosen_by_cls, _nodes| cspec.price_dag_work_and_cost(&cg, &cworks, chosen_by_cls, 0).unwrap().1,
        )
        .unwrap();
        match solved_chunk {
            ExactExtraction::Solved(best) => {
                assert_eq!(best.chosen_by_class.get(&0), Some(&cn_ab));
                assert_eq!(best.total_cost.levels[0].valued(), 2.0);
            }
            other => panic!("expected Solved(A+B) in Chunk Walk, got {other:?}"),
        }

        let mut sess_chunk = MilpSession::new_chunk(
            cg.clone(),
            cworks,
            cspec,
            0,
            false,
            cseed_c,
            cost_c,
            work_c,
            build_milp_base(&cg, 0),
        )
        .unwrap();
        let col_c_chunk = sess_chunk
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == cn_c)
            .unwrap();
        while let Some(step) = sess_chunk.next_step().unwrap() {
            let (obj_c, sol_c) = build_leaf_sol(&step, col_c_chunk, None);
            sess_chunk
                .submit_solution(obj_c, &sol_c, Some(obj_c))
                .unwrap();
        }
        assert!(!sess_chunk.is_certified());
        assert!(sess_chunk.finish_certified().is_err());
        assert!(!sess_chunk.finish_feasible().unwrap().certified_global);
    }

    #[test]
    fn fused_and_carry_milp_and_bnb_ignore_unpriced_non_monotone_chains() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;
        use rime_facts::work::Chain;

        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        // A chain outside Walk's monotone domain (a negative exposed latency): Fused and Carry never
        // price chains, so it must neither disable pruning nor certification.
        let non_monotone_chain = Chain {
            exposed: -1.0,
            ..Chain::default()
        };
        assert!(!crate::pricing::chain_is_monotone_and_certifiable(&non_monotone_chain));

        let build_leaf_sol = |step: &MilpStepProblem, pick_col: usize, extra_col: Option<usize>| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            if let Some(ec) = extra_col {
                sol[ec] = 1.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] < 0.5
                        && a == 1.0
                        && step.row_lower[r] == 0.0
                        && step.row_upper[r].is_infinite()
                    {
                        bound_col = Some(c);
                    } else if (c == pick_col || extra_col == Some(c)) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        for schedule in [PriceSchedule::Fused, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: target.clone(),
                schedule,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: rime_facts::op_work::FormsTable::None,
                leaves: BTreeMap::from([(
                    0,
                    crate::pricing::LeafPriceInfo {
                        shape: vec![4],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                )]),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let run_case = |with_chain: bool| -> MultiLevelCost {
                let chains = if with_chain {
                    vec![non_monotone_chain]
                } else {
                    Vec::new()
                };
                let w_fast = Work {
                    operations: 1024.0,
                    device_bytes: 4096.0,
                    chains: chains.clone(),
                    ..Work::default()
                };
                let w_slow = Work {
                    operations: 8192.0,
                    device_bytes: 16384.0,
                    chains,
                    ..Work::default()
                };
                let mut g = ExtractGraph::new(2, 2);
                let n_fast = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&w_fast, 0.0, false));
                let n_slow = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&w_slow, 0.0, false));
                let n_lit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2));
                let node_works = vec![
                    (w_fast.clone(), false, 0.0),
                    (w_slow.clone(), false, 0.0),
                    (Work::default(), false, 0.0),
                ];

                // B&B stays prunable and finds the exact optimum (`n_fast`).
                let mut eval = RegionRawWorkEvaluator::new(&spec, &node_works);
                assert!(eval.can_prune());
                let cost_slow = spec.sum_nodes_to_cost(&node_works, &[n_slow, n_lit]).unwrap();
                let seed_slow = ExtractionResult {
                    chosen_by_class: BTreeMap::from([(0, n_slow), (1, n_lit)]),
                    chosen_nodes: vec![n_slow, n_lit],
                    total_cost: cost_slow.clone(),
                };
                let solved = extract_exact_dag_monotone_slice(
                    &g,
                    0,
                    1024,
                    eval.can_prune(),
                    seed_slow.clone(),
                    |_chosen, nodes, len, out| eval.eval_into(&nodes[..len], out),
                    |_chosen, nodes| spec.sum_nodes_to_cost(&node_works, nodes).unwrap(),
                )
                .unwrap();
                let bnb_cost = match solved {
                    ExactExtraction::Solved(best) => {
                        assert_eq!(best.chosen_by_class.get(&0), Some(&n_fast));
                        best.total_cost
                    }
                    other => panic!("expected Solved(n_fast), got {other:?}"),
                };

                // Forced MILP (`exact=true`, `solver_within_tol` starts true) finishes cleanly.
                let mut sess = MilpSession::new_region(
                    g.clone(),
                    node_works,
                    spec.clone(),
                    0,
                    true,
                    false,
                    seed_slow,
                    cost_slow,
                    w_slow,
                    Work::default(),
                    0.0,
                    build_milp_base(&g, 0),
                )
                .unwrap();
                let col_fast = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_fast)
                    .unwrap();
                let col_lit = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_lit)
                    .unwrap();
                while let Some(step) = sess.next_step().unwrap() {
                    let (obj, sol) = build_leaf_sol(&step, col_fast, Some(col_lit));
                    sess.submit_solution(obj, &sol, Some(obj)).unwrap();
                }
                let outcome = sess.finish().unwrap();
                assert!(outcome.solver_within_tol);
                assert!(outcome.certified_global);
                assert_eq!(outcome.total_cost, bnb_cost);
                outcome.total_cost
            };

            let clean_cost = run_case(false);
            let chained_cost = run_case(true);
            assert_eq!(clean_cost, chained_cost);

            // Chunk analogue under `Fused` and `Carry` also ignores unpriced non-monotone chains.
            let cspec = ChunkPriceSpec {
                tokens: 64,
                keys: 64,
                values: 64,
                decay_keys: 0,
                apart: 0,
                across: false,
                readout_stride: 1,
                target: target.clone(),
                schedule,
                precision_names: Vec::new(),
                asks_default: true,
                dot_arith: None,
                dot_tpu_preset: None,
            };
            let run_chunk_case = |with_chain: bool| -> MultiLevelCost {
                let chains = if with_chain {
                    vec![non_monotone_chain]
                } else {
                    Vec::new()
                };
                let w_fast = Work {
                    operations: 1024.0,
                    device_bytes: 4096.0,
                    chains: chains.clone(),
                    ..Work::default()
                };
                let w_slow = Work {
                    operations: 8192.0,
                    device_bytes: 16384.0,
                    chains,
                    ..Work::default()
                };
                let mut g = ExtractGraph::new(1, 2);
                let n_fast = g.add_node(0, "ChunkEntering", vec![], cspec.work_to_cost(&w_fast, 0.0));
                let _n_slow = g.add_node(0, "ChunkPrefix", vec![], cspec.work_to_cost(&w_slow, 0.0));
                let cworks = vec![(w_fast.clone(), 0.0), (w_slow, 0.0)];
                let ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
                assert!(ceval.can_prune());
                let opt_cost = cspec
                    .price_dag_work_and_cost(&g, &cworks, &BTreeMap::from([(0, n_fast)]), 0)
                    .unwrap()
                    .1;
                let seed_fast = ExtractionResult {
                    chosen_by_class: BTreeMap::from([(0, n_fast)]),
                    chosen_nodes: vec![n_fast],
                    total_cost: opt_cost.clone(),
                };
                let mut sess = MilpSession::new_chunk(
                    g.clone(),
                    cworks,
                    cspec.clone(),
                    0,
                    true,
                    seed_fast,
                    opt_cost,
                    w_fast,
                    build_milp_base(&g, 0),
                )
                .unwrap();
                let col_fast = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_fast)
                    .unwrap();
                while let Some(step) = sess.next_step().unwrap() {
                    let (obj, sol) = build_leaf_sol(&step, col_fast, None);
                    sess.submit_solution(obj, &sol, Some(obj)).unwrap();
                }
                let outcome = sess.finish().unwrap();
                assert!(outcome.solver_within_tol);
                assert!(outcome.certified_global);
                outcome.total_cost
            };
            assert_eq!(run_chunk_case(false), run_chunk_case(true));
        }
    }

    #[test]
    fn consecutive_multi_call_saturation_stays_isolated_and_matches_fresh_calls() {
        use crate::pricing::{LeafPriceInfo, ParamPriceInfo, ProductParamInfo, ShapedParamKind};
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // 12-call canary exercising repeated `Term` saturation with shared `let` names (`t0..t15`)
        // and rank-3 x rank-2 `TermDot` (the exact shape that triggered egglog-3.0.0's push/pop
        // `ActionRegistry` aliasing bug on Call #10). Every consecutive call must produce the
        // exact same validated `ExtractedTermArena` as a standalone call with distinct header key.
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let make_spec = || RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([
                (
                    1,
                    LeafPriceInfo {
                        shape: vec![8, 6, 16],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                ),
                (
                    2,
                    LeafPriceInfo {
                        shape: vec![8, 6, 16],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                ),
                (
                    6,
                    LeafPriceInfo {
                        shape: vec![16, 8],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                ),
            ]),
            params: vec![
                ParamPriceInfo {
                    prim_name: "mul".into(),
                    registered_op: Some(("binary".into(), "mul".into())),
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
                    prim_name: "dot_general".into(),
                    registered_op: Some(("product".into(), "dot_general".into())),
                    op_checked: true,
                    reduce_axes: Vec::new(),
                    convert_new_dtype: None,
                    reduce_precision_bits: None,
                    int_pow_exponent: None,
                    product: Some(ProductParamInfo {
                        lhs_contracted: vec![2],
                        rhs_contracted: vec![0],
                        lhs_batch: Vec::new(),
                        rhs_batch: Vec::new(),
                        lhs_dtype: "float32".into(),
                        rhs_dtype: "float32".into(),
                        made_dtype: "float32".into(),
                        dot_arith: None,
                        dot_tpu_preset: None,
                        precision_names: Vec::new(),
                        asks_default: true,
                    }),
                    shaped_kind: ShapedParamKind::Other,
                    shaped_dims: Vec::new(),
                    shaped_axes: Vec::new(),
                },
            ],
            literals: None,
            expected_roots: Some(vec![(Some(vec![8, 6, 8]), Some("float32".into()))]),
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };

        let prog = r#"
(set (reach) 126)
(plain 0)
(let t1 (TermLeaf 6))
(let t10 (TermLeaf 1))
(let t13 (TermLeaf 2))
(set (shape t1) (vec-of 16 8))
(set (dtype t1) "float32")
(set (shape t10) (vec-of 8 6 16))
(set (dtype t10) "float32")
(set (shape t13) (vec-of 8 6 16))
(set (dtype t13) "float32")
(let t14 (TermBinary t10 "mul" t13 0))
(let t15 (TermDot t14 t1 1))
(set (shape t14) (vec-of 8 6 16))
(set (dtype t14) "float32")
(set (shape t15) (vec-of 8 6 8))
(set (dtype t15) "float32")
(set (rime_root "main") (TermBundle (vec-of t15)))
"#;

        let spec = make_spec();
        let baseline_inp = RegionSaturationInput {
            region_program: prog.to_owned(),
            equations: 4,
            depth: 3,
            admitted_rulesets: vec!["identities".into(), "contracted".into(), "summed".into()],
            extra_rulesets: vec![(
                "fresh_tag".into(),
                "rs_fresh_tag".into(),
                "(ruleset rs_fresh_tag)".into(),
            )],
            saturation: DEFAULT_SATURATION,
        };
        let ExtractedRegionOutcome::Complete(baseline) =
            saturate_and_extract_region_full(&baseline_inp, &spec, Some("main"), false, false, false, None, false, 50_000, 1, 0)
                .expect("fresh baseline must succeed")
        else {
            panic!("expected Complete baseline");
        };

        for call_idx in 0..12usize {
            let inp = RegionSaturationInput {
                region_program: prog.to_owned(),
                equations: 4 + (call_idx % 3),
                depth: 3,
                admitted_rulesets: vec!["identities".into(), "contracted".into(), "summed".into()],
                extra_rulesets: Vec::new(),
                saturation: DEFAULT_SATURATION,
            };
            let ExtractedRegionOutcome::Complete(res) =
                saturate_and_extract_region_full(&inp, &spec, Some("main"), false, false, false, None, false, 50_000, 1, 0)
                    .expect("consecutive call must validate and succeed")
            else {
                panic!("expected Complete on call {call_idx}");
            };
            assert_eq!(res.arena, baseline.arena, "arena drifted at call {call_idx}");
            for node in &res.arena.nodes {
                if node.op == "TermDot" {
                    assert_ne!(node.children[0], node.children[1], "corrupted self-dot at call {call_idx}");
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `Saturation::checked_limits` never overflows or panics for ANY `(growth, depth,
    /// equations, chain_depth)` across all `usize` inputs.
    #[kani::proof]
    fn kani_saturation_checked_limits_no_overflow() {
        let growth: usize = kani::any();
        let depth: usize = kani::any();
        let equations: usize = kani::any();
        let chain_depth: usize = kani::any();
        match Saturation::new(growth, depth) {
            Err(_) => {
                assert!(growth == 0 || depth == 0);
            }
            Ok(sat) => {
                assert!(growth >= 1 && depth >= 1);
                let eq_n = if equations == 0 { 1 } else { equations };
                let dep_n = if chain_depth == 0 { 1 } else { chain_depth };
                match sat.checked_limits(equations, chain_depth) {
                    Ok((nl, il)) => {
                        assert_eq!(nl, growth.checked_mul(eq_n).unwrap());
                        assert_eq!(il, depth.checked_mul(dep_n).unwrap());
                    }
                    Err(_) => {
                        assert!(
                            growth.checked_mul(eq_n).is_none()
                                || depth.checked_mul(dep_n).is_none()
                        );
                    }
                }
            }
        }
    }
}
