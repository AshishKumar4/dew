//! PyO3 `abi3-py312` bindings for `rime-algebra` (Stage 2b):
//! - Single-source-of-truth typed rule AST, window head patterns, and SMT-LIB2 obligations
//! - Pooled in-process `egglog` saturation + `rayon` parallel multi-region batching (GIL released)
//! - Native `rime-facts` DAG pricing & extraction (`Fused`/`Walk`/`Carry`, exact + greedy + variants)
//! - Binary `RIMEDER1` derivation store (`store.rs`)
//! - Native range/sign/norm/softmax proof analyzer (`proofs.rs`, replacing `dew.algebra._proofs`)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use rime_algebra::ast::{
    Action, Expr, Fact, RuleFamilySpec, RuleSpec, RulesetSpec, compile_runtime_ruleset,
};
use rime_algebra::derive_rules;
use rime_algebra::egraph::compile::compile_runtime_native_ruleset;
use rime_algebra::engine::{
    AlgebraError, ChunkDeriveOutcome, DEFAULT_SATURATION, DerivationPlanResult, EGraphSession,
    ExtractedRegionOutcome, ExtractedRegionResult, MilpSession, MilpStepProblem, RegionExtractJob,
    RegionSaturationInput, ResolvedMilpOutcome, Saturation, SaturationReport, check_equivalences,
    derive_scan_chunk, derive_scan_token, price_traced_region, resolve_rulesets,
    run_custom_saturation, saturate_and_extract_multi_roots, saturate_and_extract_region_full,
    saturate_and_extract_regions_parallel,
};
use rime_algebra::extract::{ExtractedTermArena, MultiLevelCost};
use rime_algebra::lag::{self, LagGraph, LagLiteralInfo, LagNode};
use rime_algebra::pricing::{
    ChunkPriceSpec, LeafPriceInfo, ParamPriceInfo, PriceSchedule, ProductParamInfo,
    RegionPriceSpec, ShapedParamKind, plan_contraction_sums, product_work,
};
use rime_algebra::rules;
use rime_algebra::scan_rules::{self, ChunkSpec};
use rime_algebra::schema::Sort;
use rime_algebra::smt_cert;
use rime_algebra::store::{self, StoreError};
use rime_canon::framing::from_hex;
use rime_facts::op_work::{DotArithmeticSpec, FormsTable};

use crate::facts_py::{PyWork, extract_target};
use crate::native_algebra_py::PyCompiledRuleset;

pyo3::create_exception!(_rime, GreedyDearerError, PyValueError);
pyo3::create_exception!(_rime, StoreTornError, PyValueError);

pub(crate) fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn store_err(err: StoreError) -> PyErr {
    match err {
        StoreError::Torn(msg) => StoreTornError::new_err(msg),
        StoreError::Io(msg) => PyOSError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn alg_err(err: AlgebraError) -> PyErr {
    match err {
        AlgebraError::GreedyDearerThanExact { .. } => GreedyDearerError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_key32(hex: &str) -> PyResult<[u8; 32]> {
    from_hex(hex).ok_or_else(|| val_err(format!("expected 64-char hex key digest, got {hex:?}")))
}

// ---------------------------------------------------------------------------
// AST -> Python serialization (single source of truth for SymPy/Check-1 tests)
// ---------------------------------------------------------------------------

fn expr_to_py<'py>(py: Python<'py>, expr: &Expr) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match expr {
        Expr::Var(name) => {
            d.set_item("kind", "var")?;
            d.set_item("name", name)?;
        }
        Expr::Int(v) => {
            d.set_item("kind", "int")?;
            d.set_item("value", *v)?;
        }
        Expr::Float(v) => {
            d.set_item("kind", "float")?;
            d.set_item("value", *v)?;
        }
        Expr::Str(s) => {
            d.set_item("kind", "str")?;
            d.set_item("value", s)?;
        }
        Expr::Call { op, args } => {
            d.set_item("kind", "call")?;
            d.set_item("op", op)?;
            let py_args = PyList::empty(py);
            for arg in args {
                py_args.append(expr_to_py(py, arg)?)?;
            }
            d.set_item("args", py_args)?;
        }
    }
    Ok(d)
}

fn fact_to_py<'py>(py: Python<'py>, fact: &Fact) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match fact {
        Fact::Eq(lhs, rhs) => {
            d.set_item("kind", "eq")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Fact::Expr(e) => {
            d.set_item("kind", "expr")?;
            d.set_item("expr", expr_to_py(py, e)?)?;
        }
    }
    Ok(d)
}

fn action_to_py<'py>(py: Python<'py>, action: &Action) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match action {
        Action::Union(lhs, rhs) => {
            d.set_item("kind", "union")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Action::Set { func, args, rhs } => {
            d.set_item("kind", "set")?;
            d.set_item("func", func)?;
            let py_args = PyList::empty(py);
            for arg in args {
                py_args.append(expr_to_py(py, arg)?)?;
            }
            d.set_item("args", py_args)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Action::Expr(e) => {
            d.set_item("kind", "expr")?;
            d.set_item("expr", expr_to_py(py, e)?)?;
        }
    }
    Ok(d)
}

fn rule_to_py<'py>(py: Python<'py>, rule: &RuleSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match rule {
        RuleSpec::Rewrite { lhs, rhs, when } => {
            d.set_item("kind", "rewrite")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
            let py_when = PyList::empty(py);
            for f in when {
                py_when.append(fact_to_py(py, f)?)?;
            }
            d.set_item("when", py_when)?;
        }
        RuleSpec::BiRewrite { lhs, rhs, when } => {
            d.set_item("kind", "birewrite")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
            let py_when = PyList::empty(py);
            for f in when {
                py_when.append(fact_to_py(py, f)?)?;
            }
            d.set_item("when", py_when)?;
        }
        RuleSpec::Rule { facts, actions } => {
            d.set_item("kind", "rule")?;
            let py_facts = PyList::empty(py);
            for f in facts {
                py_facts.append(fact_to_py(py, f)?)?;
            }
            let py_actions = PyList::empty(py);
            for a in actions {
                py_actions.append(action_to_py(py, a)?)?;
            }
            d.set_item("facts", py_facts)?;
            d.set_item("actions", py_actions)?;
        }
    }
    Ok(d)
}

fn family_to_py<'py>(py: Python<'py>, fam: &RuleFamilySpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", fam.name)?;
    let py_rules = PyList::empty(py);
    for rule in &fam.rules {
        py_rules.append(rule_to_py(py, rule)?)?;
    }
    d.set_item("rules", py_rules)?;
    Ok(d)
}

fn ruleset_to_py<'py>(py: Python<'py>, rs: &RulesetSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", rs.name)?;
    d.set_item("egglog_id", rs.egglog_id)?;
    d.set_item("rounding", rs.rounding.as_str())?;
    d.set_item("dev", rs.dev)?;
    d.set_item("aid", rs.aid)?;
    d.set_item("max_lhs_depth", rs.max_lhs_depth())?;
    d.set_item("root_primitives", rs.root_primitives())?;
    let py_fams = PyList::empty(py);
    for fam in &rs.families {
        py_fams.append(family_to_py(py, fam)?)?;
    }
    d.set_item("families", py_fams)?;
    Ok(d)
}

fn py_to_expr(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Expr> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("expr AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "var" => {
            let name: String = d
                .get_item("name")?
                .ok_or_else(|| val_err("var expr missing 'name'"))?
                .extract()?;
            if let Some(sort_obj) = d.get_item("sort")?
                && !sort_obj.is_none()
            {
                let sort_name: String = sort_obj.extract()?;
                let sort = Sort::from_name(&sort_name).ok_or_else(|| {
                    val_err(format!("unknown declared sort {sort_name:?} on variable {name:?}"))
                })?;
                if let Some(&prev) = declared_sorts.get(&name)
                    && prev != sort
                {
                    return Err(val_err(format!(
                        "variable {name:?} declared with conflicting sorts {prev:?} and {sort:?}"
                    )));
                }
                declared_sorts.insert(name.clone(), sort);
            }
            Ok(Expr::Var(name))
        }
        "int" => Ok(Expr::Int(
            d.get_item("value")?
                .ok_or_else(|| val_err("int expr missing 'value'"))?
                .extract()?,
        )),
        "float" => Ok(Expr::Float(
            d.get_item("value")?
                .ok_or_else(|| val_err("float expr missing 'value'"))?
                .extract()?,
        )),
        "str" => Ok(Expr::Str(
            d.get_item("value")?
                .ok_or_else(|| val_err("str expr missing 'value'"))?
                .extract()?,
        )),
        "call" => {
            let op: String = d
                .get_item("op")?
                .ok_or_else(|| val_err("call expr missing 'op'"))?
                .extract()?;
            let py_args = d
                .get_item("args")?
                .ok_or_else(|| val_err("call expr missing 'args'"))?;
            let list = py_args.downcast::<PyList>()?;
            let mut args = Vec::with_capacity(list.len());
            for item in list.iter() {
                args.push(py_to_expr(&item, declared_sorts)?);
            }
            Ok(Expr::Call { op, args })
        }
        other => Err(val_err(format!("unknown expr AST kind {other:?}"))),
    }
}

fn py_to_fact(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Fact> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("fact AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "eq" => Ok(Fact::Eq(
            py_to_expr(
                &d.get_item("lhs")?.ok_or_else(|| val_err("eq fact missing 'lhs'"))?,
                declared_sorts,
            )?,
            py_to_expr(
                &d.get_item("rhs")?.ok_or_else(|| val_err("eq fact missing 'rhs'"))?,
                declared_sorts,
            )?,
        )),
        "expr" => Ok(Fact::Expr(py_to_expr(
            &d.get_item("expr")?.ok_or_else(|| val_err("expr fact missing 'expr'"))?,
            declared_sorts,
        )?)),
        other => Err(val_err(format!("unknown fact AST kind {other:?}"))),
    }
}

fn py_to_action(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Action> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("action AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "union" => Ok(Action::Union(
            py_to_expr(
                &d.get_item("lhs")?
                    .ok_or_else(|| val_err("union action missing 'lhs'"))?,
                declared_sorts,
            )?,
            py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("union action missing 'rhs'"))?,
                declared_sorts,
            )?,
        )),
        "set" => {
            let func: String = d
                .get_item("func")?
                .ok_or_else(|| val_err("set action missing 'func'"))?
                .extract()?;
            let py_args = d
                .get_item("args")?
                .ok_or_else(|| val_err("set action missing 'args'"))?;
            let list = py_args.downcast::<PyList>()?;
            let mut args = Vec::with_capacity(list.len());
            for item in list.iter() {
                args.push(py_to_expr(&item, declared_sorts)?);
            }
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("set action missing 'rhs'"))?,
                declared_sorts,
            )?;
            Ok(Action::Set { func, args, rhs })
        }
        "expr" => Ok(Action::Expr(py_to_expr(
            &d.get_item("expr")?
                .ok_or_else(|| val_err("expr action missing 'expr'"))?,
            declared_sorts,
        )?)),
        other => Err(val_err(format!("unknown action AST kind {other:?}"))),
    }
}

fn py_to_rule(obj: &Bound<'_, PyAny>) -> PyResult<(RuleSpec, BTreeMap<String, Sort>)> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("rule AST dict missing 'kind'"))?
        .extract()?;
    let mut declared_sorts = BTreeMap::new();
    let spec = match kind.as_str() {
        "rewrite" | "birewrite" => {
            let lhs = py_to_expr(
                &d.get_item("lhs")?
                    .ok_or_else(|| val_err("rewrite missing 'lhs'"))?,
                &mut declared_sorts,
            )?;
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("rewrite missing 'rhs'"))?,
                &mut declared_sorts,
            )?;
            let mut when = Vec::new();
            if let Some(w_obj) = d.get_item("when")?
                && !w_obj.is_none()
            {
                for item in w_obj.downcast::<PyList>()?.iter() {
                    when.push(py_to_fact(&item, &mut declared_sorts)?);
                }
            }
            if kind == "rewrite" {
                RuleSpec::Rewrite { lhs, rhs, when }
            } else {
                RuleSpec::BiRewrite { lhs, rhs, when }
            }
        }
        "rule" => {
            let mut facts = Vec::new();
            if let Some(f_obj) = d.get_item("facts")?
                && !f_obj.is_none()
            {
                for item in f_obj.downcast::<PyList>()?.iter() {
                    facts.push(py_to_fact(&item, &mut declared_sorts)?);
                }
            }
            let mut actions = Vec::new();
            if let Some(a_obj) = d.get_item("actions")?
                && !a_obj.is_none()
            {
                for item in a_obj.downcast::<PyList>()?.iter() {
                    actions.push(py_to_action(&item, &mut declared_sorts)?);
                }
            }
            RuleSpec::Rule { facts, actions }
        }
        other => return Err(val_err(format!("unknown rule AST kind {other:?}"))),
    };
    Ok((spec, declared_sorts))
}

#[pyfunction]
fn algebra_compile_runtime_ruleset<'py>(
    py: Python<'py>,
    egglog_id: &str,
    rules_ast: &Bound<'_, PyList>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed_with_sorts = Vec::with_capacity(rules_ast.len());
    let mut parsed = Vec::with_capacity(rules_ast.len());
    for item in rules_ast.iter() {
        let (spec, declared_sorts) = py_to_rule(&item)?;
        parsed.push(spec.clone());
        parsed_with_sorts.push((spec, declared_sorts));
    }
    // Statically type-check and compile every runtime rule against the closed schema BEFORE
    // installation (unknown symbols, arities, declared variable sorts, bound vars, action sorts).
    let native_ruleset = compile_runtime_native_ruleset(egglog_id, &parsed_with_sorts)
        .map_err(|(idx, err)| {
            val_err(format!("invalid runtime rule {idx} in {egglog_id:?}: {err}"))
        })?;
    let compiled = compile_runtime_ruleset(egglog_id, &parsed);
    let out = PyDict::new(py);
    out.set_item("egglog_source", compiled.egglog_source)?;
    out.set_item(
        "compiled",
        PyCompiledRuleset {
            inner: Arc::new(native_ruleset),
        },
    )?;
    let hp = PyDict::new(py);
    for (root, pats) in compiled.head_patterns {
        hp.set_item(root, pats)?;
    }
    out.set_item("head_patterns", hp)?;
    out.set_item("root_primitives", compiled.root_primitives)?;
    out.set_item("max_lhs_depth", compiled.max_lhs_depth)?;
    out.set_item("headless_rule_indices", compiled.headless_rule_indices)?;
    Ok(out)
}

#[pyfunction]
fn algebra_rulesets_ast<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let mut all = rules::sourced_rulesets();
    let (carrying, carried) = rules::carry_rulesets();
    all.push(carrying);
    all.push(carried);
    let out = PyList::empty(py);
    for rs in &all {
        out.append(ruleset_to_py(py, rs)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn algebra_facts_ruleset_ast<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    ruleset_to_py(py, &rules::facts_ruleset())
}

#[pyfunction]
#[pyo3(signature = (
    coupled=false,
    corrects=false,
    scalar=false,
    values_read=false,
    apart=0,
    across=false,
    before=false,
    erased=false,
    tokens=64,
    keys=64,
    values=64,
    readout_stride=1,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_scan_rulesets_ast<'py>(
    py: Python<'py>,
    coupled: bool,
    corrects: bool,
    scalar: bool,
    values_read: bool,
    apart: i64,
    across: bool,
    before: bool,
    erased: bool,
    tokens: i64,
    keys: i64,
    values: i64,
    readout_stride: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let token_rs = scan_rules::token_affine_ruleset(coupled);
    let spec = ChunkSpec {
        corrects,
        scalar,
        values_read,
        apart,
        across,
        before,
        erased,
        tokens,
        keys,
        values,
        readout_stride,
    };
    let (chunk_id, chunk_shapes) = scan_rules::chunk_rulesets(spec).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("token_language", scan_rules::declare_token_language())?;
    d.set_item("chunk_language", scan_rules::declare_chunk_language())?;
    d.set_item("token_affine", ruleset_to_py(py, &token_rs)?)?;
    d.set_item("chunk_identities", ruleset_to_py(py, &chunk_id)?)?;
    d.set_item("chunk_shapes", ruleset_to_py(py, &chunk_shapes)?)?;
    Ok(d)
}

#[pyfunction]
fn algebra_root_patterns<'py>(
    py: Python<'py>,
    admitted: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let sets = resolve_rulesets(&admitted).map_err(val_err)?;
    let mut merged: BTreeMap<&'static str, Vec<Vec<(&'static str, usize)>>> = BTreeMap::new();
    for rs in &sets {
        for (root, pats) in rs.head_patterns() {
            let entry = merged.entry(root).or_default();
            for pat in pats {
                if !entry.contains(&pat) {
                    entry.push(pat);
                }
            }
        }
    }
    let out = PyDict::new(py);
    for (root, mut pats) in merged {
        pats.sort();
        out.set_item(root, pats)?;
    }
    Ok(out)
}

fn audit_report_to_py<'py>(
    py: Python<'py>,
    report: smt_cert::SmtAuditReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("rulesets_audited", report.rulesets_audited)?;
    out.set_item("total_rules", report.total_rules)?;
    out.set_item("total_fact_only_rules", report.total_fact_only_rules)?;
    out.set_item("total_union_actions", report.total_union_actions)?;
    let obs = PyList::empty(py);
    for ob in report.obligations {
        let d = PyDict::new(py);
        d.set_item("ruleset", ob.ruleset)?;
        d.set_item("family", ob.family)?;
        d.set_item("rule_index", ob.rule_index)?;
        d.set_item("action_index", ob.action_index)?;
        d.set_item("lhs_smt", ob.lhs_smt)?;
        d.set_item("rhs_smt", ob.rhs_smt)?;
        d.set_item("discharged_facts", ob.discharged_facts)?;
        d.set_item("smtlib2", ob.smtlib2)?;
        obs.append(d)?;
    }
    out.set_item("obligations", obs)?;
    let non_smt = PyList::empty(py);
    for entry in report.classified_non_smt {
        let d = PyDict::new(py);
        d.set_item("ruleset", entry.ruleset)?;
        d.set_item("family", entry.family)?;
        d.set_item("rule_index", entry.rule_index)?;
        d.set_item("action_index", entry.action_index)?;
        d.set_item("reason", entry.reason.as_str())?;
        d.set_item("detail", entry.detail)?;
        non_smt.append(d)?;
    }
    out.set_item("classified_non_smt", non_smt)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (exact_only=false))]
fn algebra_smt_obligations<'py>(py: Python<'py>, exact_only: bool) -> PyResult<Bound<'py, PyList>> {
    let sets = smt_cert::all_compiler_rulesets().map_err(val_err)?;
    let obligations = if exact_only {
        smt_cert::exact_rule_obligations(&sets)
    } else {
        smt_cert::all_algebraic_obligations(&sets)
    };
    let out = PyList::empty(py);
    for ob in obligations {
        let d = PyDict::new(py);
        d.set_item("ruleset", ob.ruleset)?;
        d.set_item("family", ob.family)?;
        d.set_item("rule_index", ob.rule_index)?;
        d.set_item("action_index", ob.action_index)?;
        d.set_item("lhs_smt", ob.lhs_smt)?;
        d.set_item("rhs_smt", ob.rhs_smt)?;
        d.set_item("discharged_facts", ob.discharged_facts)?;
        d.set_item("smtlib2", ob.smtlib2)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pyfunction]
fn algebra_smt_audit<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let report = smt_cert::audit_all_compiler_rulesets().map_err(val_err)?;
    audit_report_to_py(py, report)
}

#[pyfunction]
fn algebra_smt_audit_runtime<'py>(
    py: Python<'py>,
    name: &str,
    families: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed_families: Vec<(String, Vec<RuleSpec>)> = Vec::with_capacity(families.len());
    for item in families.iter() {
        let d = item.downcast::<PyDict>()?;
        let fam_name: String = d
            .get_item("name")?
            .ok_or_else(|| val_err("runtime family missing 'name'"))?
            .extract()?;
        let py_rules = d
            .get_item("rules")?
            .ok_or_else(|| val_err("runtime family missing 'rules'"))?;
        let list = py_rules.downcast::<PyList>()?;
        let mut parsed_rules = Vec::with_capacity(list.len());
        for r in list.iter() {
            let (spec, _) = py_to_rule(&r)?;
            parsed_rules.push(spec);
        }
        parsed_families.push((fam_name, parsed_rules));
    }
    let report = smt_cert::check_runtime_ruleset(name, &parsed_families);
    audit_report_to_py(py, report)
}

#[pyfunction]
fn algebra_term_header(admitted: Vec<String>) -> PyResult<String> {
    let sets = resolve_rulesets(&admitted).map_err(val_err)?;
    let mut out = rules::declare_term_language();
    rules::facts_ruleset().write_egglog(&mut out);
    for rs in &sets {
        rs.write_egglog(&mut out);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (scaled=true, rescaling=true, include_moments=true, admitted=vec![], extra_rulesets=vec![]))]
fn algebra_derive_header(
    scaled: bool,
    rescaling: bool,
    include_moments: bool,
    admitted: Vec<String>,
    extra_rulesets: Vec<(String, String, String)>,
) -> PyResult<String> {
    let active_sets = resolve_rulesets(&admitted).map_err(val_err)?;
    let mut out = rules::declare_term_language();
    rules::facts_ruleset().write_egglog(&mut out);
    for rs in &active_sets {
        rs.write_egglog(&mut out);
    }
    for (_, _, src) in &extra_rulesets {
        out.push('\n');
        out.push_str(src);
    }
    out.push_str(&derive_rules::declare_derive_language());
    derive_rules::walking_ruleset(scaled).write_egglog(&mut out);
    derive_rules::derived_shapes_ruleset().write_egglog(&mut out);
    let (plain, floored) = derive_rules::plain_and_floored_rulesets();
    plain.write_egglog(&mut out);
    floored.write_egglog(&mut out);
    derive_rules::decoupled_ruleset(rescaling).write_egglog(&mut out);
    if include_moments {
        let (m1, m2, m3) = derive_rules::moment_rulesets();
        m1.write_egglog(&mut out);
        m2.write_egglog(&mut out);
        m3.write_egglog(&mut out);
    }
    Ok(out)
}

#[pyfunction]
fn algebra_scan_token_header(coupled: bool) -> String {
    let mut out = scan_rules::declare_token_language();
    scan_rules::token_affine_ruleset(coupled).write_egglog(&mut out);
    out
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn algebra_scan_chunk_header(
    corrects: bool,
    scalar: bool,
    values_read: bool,
    apart: i64,
    across: bool,
    before: bool,
    erased: bool,
    tokens: i64,
    keys: i64,
    values: i64,
    readout_stride: i64,
) -> PyResult<String> {
    let spec = ChunkSpec {
        corrects,
        scalar,
        values_read,
        apart,
        across,
        before,
        erased,
        tokens,
        keys,
        values,
        readout_stride,
    };
    let (ids, shapes) = scan_rules::chunk_rulesets(spec).map_err(val_err)?;
    let mut out = scan_rules::declare_chunk_language();
    ids.write_egglog(&mut out);
    shapes.write_egglog(&mut out);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Native saturation + pricing + DAG extraction + parallel rayon batch
// ---------------------------------------------------------------------------

pub(crate) fn parse_schedule(name: &str) -> PyResult<PriceSchedule> {
    match name {
        "fused" => Ok(PriceSchedule::Fused),
        "walk" => Ok(PriceSchedule::Walk),
        "carry" => Ok(PriceSchedule::Carry),
        other => Err(val_err(format!("unknown algebra price schedule {other:?}"))),
    }
}

fn parse_leaves(obj: &Bound<'_, PyDict>) -> PyResult<BTreeMap<i64, LeafPriceInfo>> {
    let mut out = BTreeMap::new();
    for (k, v) in obj.iter() {
        let idx: i64 = k.extract()?;
        let entry = v.downcast::<PyDict>()?;
        let shape: Vec<usize> = entry
            .get_item("shape")?
            .ok_or_else(|| val_err("leaf entry missing 'shape'"))?
            .extract()?;
        let dtype: String = entry
            .get_item("dtype")?
            .ok_or_else(|| val_err("leaf entry missing 'dtype'"))?
            .extract()?;
        let itemsize_override: Option<u8> = match entry.get_item("itemsize")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let outside_work = match entry.get_item("outside_work")? {
            Some(w) if !w.is_none() => Some(w.extract::<PyRef<'_, PyWork>>()?.inner.clone()),
            _ => None,
        };
        out.insert(
            idx,
            LeafPriceInfo {
                shape,
                dtype,
                itemsize_override,
                outside_work,
            },
        );
    }
    Ok(out)
}

fn parse_params(obj: &Bound<'_, PyList>) -> PyResult<Vec<ParamPriceInfo>> {
    let mut out = Vec::with_capacity(obj.len());
    for item in obj.iter() {
        let d = item.downcast::<PyDict>()?;
        let prim_name: String = d
            .get_item("prim_name")?
            .ok_or_else(|| val_err("param entry missing 'prim_name'"))?
            .extract()?;
        let (registered_op, op_checked) = match d.get_item("prim_kind")? {
            Some(kind_obj) => {
                if kind_obj.is_none() {
                    (None, true)
                } else {
                    let kind: String = kind_obj.extract()?;
                    let sym: Option<String> = match d.get_item("prim_symbol")? {
                        Some(v) if !v.is_none() => Some(v.extract()?),
                        _ => None,
                    };
                    (sym.map(|s| (kind, s)), true)
                }
            }
            None => (None, false),
        };
        let reduce_axes: Vec<usize> = match d.get_item("reduce_axes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let convert_new_dtype: Option<String> = match d.get_item("convert_new_dtype")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let reduce_precision_bits: Option<(u32, u32)> = match d.get_item("reduce_precision_bits")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_pow_exponent: Option<i64> = match d.get_item("int_pow_exponent")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let product = match d.get_item("product")? {
            Some(p) if !p.is_none() => {
                let pd = p.downcast::<PyDict>()?;
                let dot_arith = match pd.get_item("dot_arith")? {
                    Some(a) if !a.is_none() => {
                        let (tf32, lhs_bits, rhs_bits, operations): (bool, u8, u8, u32) =
                            a.extract()?;
                        Some(DotArithmeticSpec {
                            tf32,
                            lhs_bits,
                            rhs_bits,
                            operations,
                        })
                    }
                    _ => None,
                };
                Some(ProductParamInfo {
                    lhs_contracted: pd
                        .get_item("lhs_contracted")?
                        .ok_or_else(|| val_err("product missing 'lhs_contracted'"))?
                        .extract()?,
                    rhs_contracted: pd
                        .get_item("rhs_contracted")?
                        .ok_or_else(|| val_err("product missing 'rhs_contracted'"))?
                        .extract()?,
                    lhs_batch: pd
                        .get_item("lhs_batch")?
                        .ok_or_else(|| val_err("product missing 'lhs_batch'"))?
                        .extract()?,
                    rhs_batch: pd
                        .get_item("rhs_batch")?
                        .ok_or_else(|| val_err("product missing 'rhs_batch'"))?
                        .extract()?,
                    lhs_dtype: pd
                        .get_item("lhs_dtype")?
                        .ok_or_else(|| val_err("product missing 'lhs_dtype'"))?
                        .extract()?,
                    rhs_dtype: pd
                        .get_item("rhs_dtype")?
                        .ok_or_else(|| val_err("product missing 'rhs_dtype'"))?
                        .extract()?,
                    made_dtype: pd
                        .get_item("made_dtype")?
                        .ok_or_else(|| val_err("product missing 'made_dtype'"))?
                        .extract()?,
                    dot_arith,
                    dot_tpu_preset: match pd.get_item("dot_tpu_preset")? {
                        Some(v) if !v.is_none() => Some(v.extract()?),
                        _ => None,
                    },
                    precision_names: match pd.get_item("precision_names")? {
                        Some(v) if !v.is_none() => v.extract()?,
                        _ => Vec::new(),
                    },
                    asks_default: match pd.get_item("asks_default")? {
                        Some(v) if !v.is_none() => v.extract()?,
                        _ => true,
                    },
                })
            }
            _ => None,
        };
        let shaped_kind = match d.get_item("shaped_kind")? {
            Some(v) if !v.is_none() => {
                let s: String = v.extract()?;
                match s.as_str() {
                    "broadcast_in_dim" => ShapedParamKind::BroadcastInDim,
                    "transpose" => ShapedParamKind::Transpose,
                    "reshape" => ShapedParamKind::Reshape,
                    "squeeze" => ShapedParamKind::Squeeze,
                    _ => ShapedParamKind::Other,
                }
            }
            _ => ShapedParamKind::Other,
        };
        let shaped_dims: Vec<usize> = match d.get_item("shaped_dims")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let shaped_axes: Vec<usize> = match d.get_item("shaped_axes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        out.push(ParamPriceInfo {
            prim_name,
            registered_op,
            op_checked,
            reduce_axes,
            convert_new_dtype,
            reduce_precision_bits,
            int_pow_exponent,
            product,
            shaped_kind,
            shaped_dims,
            shaped_axes,
        });
    }
    Ok(out)
}

pub(crate) fn report_to_py<'py>(py: Python<'py>, rep: &SaturationReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("equations", rep.equations)?;
    d.set_item("admitted", rep.admitted.clone())?;
    let fired = PyDict::new(py);
    for (k, v) in &rep.fired {
        fired.set_item(k, *v)?;
    }
    d.set_item("fired", fired)?;
    d.set_item("node_limit", rep.node_limit)?;
    d.set_item("iter_limit", rep.iter_limit)?;
    d.set_item("iterations", rep.iterations)?;
    d.set_item("nodes", rep.nodes)?;
    d.set_item("limited", rep.limited)?;
    Ok(d)
}

pub(crate) fn cost_to_py<'py>(py: Python<'py>, cost: &MultiLevelCost) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for lvl in &cost.levels {
        let d = PyDict::new(py);
        d.set_item("summed", lvl.summed.clone())?;
        d.set_item("peak", lvl.peak)?;
        d.set_item("added", lvl.added)?;
        d.set_item("valued", lvl.valued())?;
        out.append(d)?;
    }
    Ok(out)
}

fn arena_to_py<'py>(py: Python<'py>, arena: &ExtractedTermArena) -> PyResult<Bound<'py, PyDict>> {
    let nodes = PyList::empty(py);
    for n in &arena.nodes {
        nodes.append((n.op.as_str(), n.children.clone()))?;
    }
    let d = PyDict::new(py);
    d.set_item("root", arena.root)?;
    d.set_item("nodes", nodes)?;
    Ok(d)
}

fn milp_step_to_py<'py>(py: Python<'py>, step: &MilpStepProblem) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("width", step.width)?;
    d.set_item("cost_vec", step.cost_vec.clone())?;
    d.set_item("row_data", step.row_data.clone())?;
    d.set_item("row_indices", step.row_indices.clone())?;
    d.set_item("row_indptr", step.row_indptr.clone())?;
    d.set_item("row_lower", step.row_lower.clone())?;
    d.set_item("row_upper", step.row_upper.clone())?;
    d.set_item("integrality", step.integrality.clone())?;
    d.set_item("var_lower", step.var_lower.clone())?;
    d.set_item("var_upper", step.var_upper.clone())?;
    Ok(d)
}

#[pyclass(name = "RimeMilpSession", module = "_rime")]
pub struct PyRimeMilpSession {
    inner: MilpSession,
}

#[pymethods]
impl PyRimeMilpSession {
    fn next_step<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.next_step().map_err(alg_err)? {
            Some(step) => Ok(Some(milp_step_to_py(py, &step)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (opt_value, sol, dual_bound=None))]
    fn submit_solution(
        &mut self,
        opt_value: f64,
        sol: Vec<f64>,
        dual_bound: Option<f64>,
    ) -> PyResult<()> {
        self.inner
            .submit_solution(opt_value, &sol, dual_bound)
            .map_err(alg_err)
    }

    fn is_solver_within_tol(&self) -> bool {
        self.inner.is_solver_within_tol()
    }

    fn is_certified(&self) -> bool {
        self.inner.is_certified()
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let resolved = self.inner.finish().map_err(alg_err)?;
        milp_outcome_to_py(py, resolved)
    }

    fn finish_certified<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let resolved = self.inner.finish_certified().map_err(alg_err)?;
        milp_outcome_to_py(py, resolved)
    }

    fn finish_feasible<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let resolved = self.inner.finish_feasible().map_err(alg_err)?;
        milp_outcome_to_py(py, resolved)
    }
}

fn milp_outcome_to_py<'py>(
    py: Python<'py>,
    resolved: ResolvedMilpOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("arena", arena_to_py(py, &resolved.arena)?)?;
    d.set_item("total_cost", cost_to_py(py, &resolved.total_cost)?)?;
    d.set_item("total_work", PyWork { inner: resolved.total_work })?;
    d.set_item("total_seq_work", PyWork { inner: resolved.total_seq_work })?;
    d.set_item("total_extra", resolved.total_extra)?;
    d.set_item("solver_within_tol", resolved.solver_within_tol)?;
    d.set_item("certified_global", resolved.certified_global)?;
    Ok(d)
}

fn outcome_to_py<'py>(
    py: Python<'py>,
    outcome: ExtractedRegionOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match outcome {
        ExtractedRegionOutcome::Complete(ExtractedRegionResult {
            report,
            before_cost,
            before_work,
            total_cost,
            total_work,
            total_seq_work,
            total_extra,
            arena,
            stable_arena,
            variant_arenas,
            per_root_variants,
            serialized_nodes,
            serialized_classes,
        }) => {
            d.set_item("status", "complete")?;
            d.set_item("report", report_to_py(py, &report)?)?;
            match before_cost {
                Some(ref bc) => d.set_item("before_cost", cost_to_py(py, bc)?)?,
                None => d.set_item("before_cost", py.None())?,
            }
            match before_work {
                Some(bw) => d.set_item("before_work", PyWork { inner: bw })?,
                None => d.set_item("before_work", py.None())?,
            }
            d.set_item("total_cost", cost_to_py(py, &total_cost)?)?;
            d.set_item("total_work", PyWork { inner: total_work })?;
            d.set_item(
                "total_seq_work",
                PyWork {
                    inner: total_seq_work,
                },
            )?;
            d.set_item("total_extra", total_extra)?;
            d.set_item("arena", arena_to_py(py, &arena)?)?;
            match stable_arena {
                Some((ref sa, ref sc)) => {
                    d.set_item("stable", (arena_to_py(py, sa)?, cost_to_py(py, sc)?))?;
                }
                None => d.set_item("stable", py.None())?,
            }
            let vars = PyList::empty(py);
            for (va, vc) in &variant_arenas {
                vars.append((arena_to_py(py, va)?, cost_to_py(py, vc)?))?;
            }
            d.set_item("variants", vars)?;
            let per_root = PyList::empty(py);
            for forms in &per_root_variants {
                let fl = PyList::empty(py);
                for (fa, fc) in forms {
                    fl.append((arena_to_py(py, fa)?, cost_to_py(py, fc)?))?;
                }
                per_root.append(fl)?;
            }
            d.set_item("per_root_variants", per_root)?;
            d.set_item("serialized_nodes", serialized_nodes)?;
            d.set_item("serialized_classes", serialized_classes)?;
        }
        ExtractedRegionOutcome::NeedsExternalMilp {
            report,
            before_cost,
            before_work,
            milp_session,
            serialized_nodes,
            serialized_classes,
        } => {
            d.set_item("status", "needs_external_milp")?;
            d.set_item("report", report_to_py(py, &report)?)?;
            match before_cost {
                Some(ref bc) => d.set_item("before_cost", cost_to_py(py, bc)?)?,
                None => d.set_item("before_cost", py.None())?,
            }
            match before_work {
                Some(bw) => d.set_item("before_work", PyWork { inner: bw })?,
                None => d.set_item("before_work", py.None())?,
            }
            d.set_item(
                "session",
                Py::new(py, PyRimeMilpSession { inner: *milp_session })?,
            )?;
            d.set_item("serialized_nodes", serialized_nodes)?;
            d.set_item("serialized_classes", serialized_classes)?;
        }
    }
    Ok(d)
}

#[pyfunction]
fn algebra_plan_contraction_sums<'py>(
    py: Python<'py>,
    lhs_contracted: Vec<usize>,
    rhs_contracted: Vec<usize>,
    lhs_batch: Vec<usize>,
    rhs_batch: Vec<usize>,
    left: Vec<usize>,
    right: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan_contraction_sums(
        &lhs_contracted,
        &rhs_contracted,
        &lhs_batch,
        &rhs_batch,
        &left,
        &right,
    )
    .map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("extent", plan.extent)?;
    d.set_item("axes", plan.axes)?;
    d.set_item("spreads", (plan.spreads.0, plan.spreads.1))?;
    match plan.laid {
        Some((p0, p1)) => d.set_item("laid", (p0, p1))?,
        None => d.set_item("laid", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    region_program,
    target,
    schedule,
    leaves,
    params,
    root_name=None,
    stable=false,
    forbid_derivation_markers=false,
    forms_kind=None,
    literals=None,
    expected_roots=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_price_traced_region<'py>(
    py: Python<'py>,
    region_program: String,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    root_name: Option<String>,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = build_price_spec(
        target,
        schedule,
        stable,
        forbid_derivation_markers,
        forms_kind,
        leaves,
        params,
        literals,
        expected_roots,
    )?;
    let (cost, work) = py
        .allow_threads(move || price_traced_region(&region_program, &spec, root_name.as_deref()))
        .map_err(alg_err)?;
    let d = PyDict::new(py);
    d.set_item("cost", cost_to_py(py, &cost)?)?;
    d.set_item("work", PyWork { inner: work })?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    rows,
    depth,
    columns,
    count,
    dtype,
    precision_names,
    asks_default,
    dot_arith,
    target,
    dot_tpu_preset=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_product_work(
    rows: usize,
    depth: usize,
    columns: usize,
    count: usize,
    dtype: &str,
    precision_names: Vec<String>,
    asks_default: bool,
    dot_arith: Option<(bool, u8, u8, u32)>,
    target: &Bound<'_, PyAny>,
    dot_tpu_preset: Option<&str>,
) -> PyResult<PyWork> {
    let handle = extract_target(target)?;
    let prec_refs: Vec<&str> = precision_names.iter().map(String::as_str).collect();
    let arith = dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
        tf32,
        lhs_bits,
        rhs_bits,
        operations,
    });
    let inner = product_work(
        rows,
        depth,
        columns,
        count,
        dtype,
        &prec_refs,
        asks_default,
        arith,
        dot_tpu_preset,
        handle.priced.spec(),
    )
    .map_err(val_err)?;
    Ok(PyWork { inner })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_price_spec(
    target: &Bound<'_, PyAny>,
    schedule: &str,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
) -> PyResult<RegionPriceSpec> {
    let handle = extract_target(target)?;
    Ok(RegionPriceSpec {
        target: handle.priced.clone(),
        schedule: parse_schedule(schedule)?,
        stable,
        forbid_derivation_markers,
        forms_table: FormsTable::from_name(forms_kind),
        leaves: parse_leaves(leaves)?,
        params: parse_params(params)?,
        literals,
        expected_roots,
        states: Vec::new(),
        allowed_state_sides: None,
        rescaled_ops: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_job(
    region_program: String,
    equations: usize,
    depth: usize,
    admitted_rulesets: Vec<String>,
    extra_rulesets: Vec<(String, String, String)>,
    growth: usize,
    iter_depth: usize,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
    root_name: Option<String>,
    compute_before: bool,
    also_extract_stable: bool,
    exact: bool,
    exact_if_fired: Option<String>,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    per_root_variants: usize,
) -> PyResult<RegionExtractJob> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let price_spec = build_price_spec(
        target,
        schedule,
        stable,
        forbid_derivation_markers,
        forms_kind,
        leaves,
        params,
        literals,
        expected_roots,
    )?;
    Ok(RegionExtractJob {
        input: RegionSaturationInput {
            region_program,
            equations,
            depth,
            admitted_rulesets,
            extra_rulesets,
            saturation: sat,
        },
        price_spec,
        root_name,
        compute_before,
        also_extract_stable,
        exact,
        exact_if_fired,
        checked,
        exact_step_budget,
        max_variants,
        per_root_variants,
    })
}

#[pyfunction]
#[pyo3(signature = (
    region_program,
    equations,
    depth,
    admitted_rulesets,
    target,
    schedule,
    leaves,
    params,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    stable=false,
    forbid_derivation_markers=false,
    forms_kind=None,
    exact=false,
    exact_if_fired=None,
    checked=false,
    exact_step_budget=50_000,
    max_variants=1,
    extra_rulesets=vec![],
    root_name=None,
    compute_before=false,
    also_extract_stable=false,
    per_root_variants=0,
    literals=None,
    expected_roots=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_saturate_and_extract<'py>(
    py: Python<'py>,
    region_program: String,
    equations: usize,
    depth: usize,
    admitted_rulesets: Vec<String>,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    growth: usize,
    iter_depth: usize,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    exact: bool,
    exact_if_fired: Option<String>,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    extra_rulesets: Vec<(String, String, String)>,
    root_name: Option<String>,
    compute_before: bool,
    also_extract_stable: bool,
    per_root_variants: usize,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let job = build_job(
        region_program,
        equations,
        depth,
        admitted_rulesets,
        extra_rulesets,
        growth,
        iter_depth,
        target,
        schedule,
        stable,
        forbid_derivation_markers,
        forms_kind,
        leaves,
        params,
        literals,
        expected_roots,
        root_name,
        compute_before,
        also_extract_stable,
        exact,
        exact_if_fired,
        checked,
        exact_step_budget,
        max_variants,
        per_root_variants,
    )?;
    let outcome = py
        .allow_threads(move || {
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
        .map_err(alg_err)?;
    outcome_to_py(py, outcome)
}

#[pyfunction]
fn algebra_saturate_and_extract_batch<'py>(
    py: Python<'py>,
    jobs: &Bound<'_, PyList>,
) -> PyResult<Bound<'py, PyList>> {
    let mut prepared = Vec::with_capacity(jobs.len());
    for item in jobs.iter() {
        let d = item.downcast::<PyDict>()?;
        let region_program: String = d
            .get_item("region_program")?
            .ok_or_else(|| val_err("batch item missing 'region_program'"))?
            .extract()?;
        let equations: usize = d
            .get_item("equations")?
            .ok_or_else(|| val_err("batch item missing 'equations'"))?
            .extract()?;
        let depth: usize = d
            .get_item("depth")?
            .ok_or_else(|| val_err("batch item missing 'depth'"))?
            .extract()?;
        let admitted_rulesets: Vec<String> = d
            .get_item("admitted_rulesets")?
            .ok_or_else(|| val_err("batch item missing 'admitted_rulesets'"))?
            .extract()?;
        let target = d
            .get_item("target")?
            .ok_or_else(|| val_err("batch item missing 'target'"))?;
        let schedule: String = d
            .get_item("schedule")?
            .ok_or_else(|| val_err("batch item missing 'schedule'"))?
            .extract()?;
        let leaves_obj = d
            .get_item("leaves")?
            .ok_or_else(|| val_err("batch item missing 'leaves'"))?;
        let leaves = leaves_obj.downcast::<PyDict>()?;
        let params_obj = d
            .get_item("params")?
            .ok_or_else(|| val_err("batch item missing 'params'"))?;
        let params = params_obj.downcast::<PyList>()?;
        let growth: usize = match d.get_item("growth")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => DEFAULT_SATURATION.growth,
        };
        let iter_depth: usize = match d.get_item("iter_depth")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => DEFAULT_SATURATION.depth,
        };
        let stable: bool = match d.get_item("stable")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forbid_derivation_markers: bool = match d.get_item("forbid_derivation_markers")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forms_kind: Option<String> = match d.get_item("forms_kind")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let exact: bool = match d.get_item("exact")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let exact_if_fired: Option<String> = match d.get_item("exact_if_fired")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let checked: bool = match d.get_item("checked")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let exact_step_budget: usize = match d.get_item("exact_step_budget")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 50_000,
        };
        let max_variants: usize = match d.get_item("max_variants")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 1,
        };
        let extra_rulesets: Vec<(String, String, String)> = match d.get_item("extra_rulesets")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let root_name: Option<String> = match d.get_item("root_name")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let compute_before: bool = match d.get_item("compute_before")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let also_extract_stable: bool = match d.get_item("also_extract_stable")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let per_root_variants: usize = match d.get_item("per_root_variants")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0,
        };
        let literals: Option<Vec<(Vec<usize>, String)>> = match d.get_item("literals")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>> =
            match d.get_item("expected_roots")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
        prepared.push(build_job(
            region_program,
            equations,
            depth,
            admitted_rulesets,
            extra_rulesets,
            growth,
            iter_depth,
            &target,
            &schedule,
            stable,
            forbid_derivation_markers,
            forms_kind.as_deref(),
            leaves,
            params,
            literals,
            expected_roots,
            root_name,
            compute_before,
            also_extract_stable,
            exact,
            exact_if_fired,
            checked,
            exact_step_budget,
            max_variants,
            per_root_variants,
        )?);
    }

    let results = py.allow_threads(move || saturate_and_extract_regions_parallel(&prepared));

    let out = PyList::empty(py);
    for res in results {
        let outcome = res.map_err(alg_err)?;
        out.append(outcome_to_py(py, outcome)?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    header,
    facts_schedule,
    rulesets,
    region_program,
    equations,
    depth,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_run_custom_saturation<'py>(
    py: Python<'py>,
    header: String,
    facts_schedule: String,
    rulesets: Vec<(String, String)>,
    region_program: String,
    equations: usize,
    depth: usize,
    growth: usize,
    iter_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let (serialized, report) = py
        .allow_threads(move || {
            let pairs: Vec<(&str, &str)> = rulesets
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            run_custom_saturation(
                &header,
                &facts_schedule,
                &pairs,
                &region_program,
                equations,
                depth,
                sat,
            )
        })
        .map_err(val_err)?;

    let nodes = PyDict::new(py);
    for (nid, node) in &serialized.egraph.nodes {
        let nd = PyDict::new(py);
        nd.set_item("op", node.op.as_str())?;
        nd.set_item("eclass", node.eclass.to_string())?;
        let ch: Vec<String> = node.children.iter().map(|c| c.to_string()).collect();
        nd.set_item("children", ch)?;
        nd.set_item("cost", node.cost.into_inner())?;
        nodes.set_item(nid.to_string(), nd)?;
    }
    let root_eclasses: Vec<String> = serialized
        .egraph
        .root_eclasses
        .iter()
        .map(|c| c.to_string())
        .collect();

    let out = PyDict::new(py);
    out.set_item("report", report_to_py(py, &report)?)?;
    out.set_item("nodes", nodes)?;
    out.set_item("root_eclasses", root_eclasses)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    header,
    facts_schedule,
    rulesets,
    region_program,
    equations,
    depth,
    extractions,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_saturate_and_extract_multi<'py>(
    py: Python<'py>,
    header: String,
    facts_schedule: String,
    rulesets: Vec<(String, String)>,
    region_program: String,
    equations: usize,
    depth: usize,
    extractions: &Bound<'_, PyList>,
    growth: usize,
    iter_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let mut parsed_ext = Vec::with_capacity(extractions.len());
    for item in extractions.iter() {
        let d = item.downcast::<PyDict>()?;
        let root_name: String = d
            .get_item("root_name")?
            .ok_or_else(|| val_err("extraction missing 'root_name'"))?
            .extract()?;
        let target = d
            .get_item("target")?
            .ok_or_else(|| val_err("extraction missing 'target'"))?;
        let schedule: String = d
            .get_item("schedule")?
            .ok_or_else(|| val_err("extraction missing 'schedule'"))?
            .extract()?;
        let leaves_obj = d
            .get_item("leaves")?
            .ok_or_else(|| val_err("extraction missing 'leaves'"))?;
        let params_obj = d
            .get_item("params")?
            .ok_or_else(|| val_err("extraction missing 'params'"))?;
        let stable: bool = match d.get_item("stable")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forbid_derivation_markers: bool = match d.get_item("forbid_derivation_markers")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forms_kind: Option<String> = match d.get_item("forms_kind")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let exact: bool = match d.get_item("exact")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let exact_if_fired: Option<String> = match d.get_item("exact_if_fired")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let checked: bool = match d.get_item("checked")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let budget: usize = match d.get_item("exact_step_budget")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 50_000,
        };
        let literals: Option<Vec<(Vec<usize>, String)>> = match d.get_item("literals")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>> =
            match d.get_item("expected_roots")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
        let spec = build_price_spec(
            &target,
            &schedule,
            stable,
            forbid_derivation_markers,
            forms_kind.as_deref(),
            leaves_obj.downcast::<PyDict>()?,
            params_obj.downcast::<PyList>()?,
            literals,
            expected_roots,
        )?;
        parsed_ext.push((root_name, spec, exact, exact_if_fired, checked, budget));
    }
    let (report, outcomes) = py
        .allow_threads(move || {
            let pairs: Vec<(&str, &str)> = rulesets
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            saturate_and_extract_multi_roots(
                &header,
                &facts_schedule,
                &pairs,
                &region_program,
                equations,
                depth,
                sat,
                &parsed_ext,
            )
        })
        .map_err(alg_err)?;
    let out = PyDict::new(py);
    out.set_item("report", report_to_py(py, &report)?)?;
    let outs = PyList::empty(py);
    for o in outcomes {
        outs.append(outcome_to_py(py, o)?)?;
    }
    out.set_item("outcomes", outs)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    region_program,
    equations,
    depth,
    admitted_rulesets,
    pairs,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    extra_rulesets=vec![],
))]
#[allow(clippy::too_many_arguments)]
fn algebra_check_equivalences(
    py: Python<'_>,
    region_program: String,
    equations: usize,
    depth: usize,
    admitted_rulesets: Vec<String>,
    pairs: Vec<(String, String)>,
    growth: usize,
    iter_depth: usize,
    extra_rulesets: Vec<(String, String, String)>,
) -> PyResult<Vec<bool>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let input = RegionSaturationInput {
        region_program,
        equations,
        depth,
        admitted_rulesets,
        extra_rulesets,
        saturation: sat,
    };
    py.allow_threads(move || check_equivalences(&input, &pairs))
        .map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (
    coupled,
    program,
    chain_depth,
    root_names,
    sized_hint=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_derive_scan_token<'py>(
    py: Python<'py>,
    coupled: bool,
    program: String,
    chain_depth: usize,
    root_names: Vec<String>,
    sized_hint: Option<usize>,
    growth: usize,
    iter_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let (report, arenas) = py
        .allow_threads(move || {
            derive_scan_token(coupled, &program, sized_hint, chain_depth, sat, &root_names)
        })
        .map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("report", report_to_py(py, &report)?)?;
    let list = PyList::empty(py);
    for a in &arenas {
        match a {
            Some(arena) => list.append(arena_to_py(py, arena)?)?,
            None => list.append(py.None())?,
        }
    }
    d.set_item("arenas", list)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    corrects,
    values_read,
    apart,
    across,
    before,
    erased,
    tokens,
    keys,
    values,
    decay_keys,
    readout_stride,
    target,
    schedule,
    precision_names,
    asks_default,
    dot_arith,
    program,
    root_depth,
    dot_tpu_preset=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    checked=false,
    exact_step_budget=50_000,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_derive_scan_chunk<'py>(
    py: Python<'py>,
    corrects: bool,
    values_read: bool,
    apart: usize,
    across: bool,
    before: bool,
    erased: bool,
    tokens: usize,
    keys: usize,
    values: usize,
    decay_keys: usize,
    readout_stride: usize,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    precision_names: Vec<String>,
    asks_default: bool,
    dot_arith: Option<(bool, u8, u8, u32)>,
    program: String,
    root_depth: usize,
    dot_tpu_preset: Option<String>,
    growth: usize,
    iter_depth: usize,
    checked: bool,
    exact_step_budget: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let handle = extract_target(target)?;
    let chunk_spec = ChunkSpec {
        corrects,
        scalar: decay_keys == 1,
        values_read,
        apart: apart as i64,
        across,
        before,
        erased,
        tokens: tokens as i64,
        keys: keys as i64,
        values: values as i64,
        readout_stride: readout_stride as i64,
    };
    let price_spec = ChunkPriceSpec {
        tokens,
        keys,
        values,
        decay_keys,
        apart,
        across,
        readout_stride,
        target: handle.priced.clone(),
        schedule: parse_schedule(schedule)?,
        precision_names,
        asks_default,
        dot_arith: dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
            tf32,
            lhs_bits,
            rhs_bits,
            operations,
        }),
        dot_tpu_preset,
    };
    let outcome = py
        .allow_threads(move || {
            derive_scan_chunk(
                chunk_spec,
                &price_spec,
                &program,
                root_depth,
                sat,
                checked,
                exact_step_budget,
            )
        })
        .map_err(alg_err)?;
    let d = PyDict::new(py);
    match outcome {
        ChunkDeriveOutcome::Complete {
            report,
            arena,
            critical_work,
        } => {
            d.set_item("status", "complete")?;
            d.set_item("report", report_to_py(py, &report)?)?;
            d.set_item("arena", arena_to_py(py, &arena)?)?;
            d.set_item("critical_work", PyWork { inner: critical_work })?;
        }
        ChunkDeriveOutcome::NeedsExternalMilp {
            report,
            milp_session,
        } => {
            d.set_item("status", "needs_external_milp")?;
            d.set_item("report", report_to_py(py, &report)?)?;
            d.set_item(
                "session",
                Py::new(py, PyRimeMilpSession { inner: *milp_session })?,
            )?;
        }
    }
    Ok(d)
}

#[pyclass(name = "RimeEGraph", module = "_rime", unsendable)]
pub struct PyRimeEGraph {
    inner: EGraphSession,
}

#[pymethods]
impl PyRimeEGraph {
    #[new]
    fn new(header: &str) -> PyResult<Self> {
        let inner = EGraphSession::open(header).map_err(val_err)?;
        Ok(Self { inner })
    }

    fn run(&mut self, program: &str) -> PyResult<(bool, usize)> {
        self.inner.run_program(program).map_err(val_err)
    }

    fn node_count(&mut self) -> PyResult<usize> {
        self.inner.node_count().map_err(val_err)
    }

    fn check(&mut self, fact_expr: &str) -> PyResult<bool> {
        self.inner.check(fact_expr).map_err(val_err)
    }

    fn has_value(&mut self, call_expr: &str) -> PyResult<bool> {
        self.inner.has_value(call_expr).map_err(val_err)
    }

    fn lookup_i64(&mut self, call_expr: &str) -> PyResult<Option<i64>> {
        self.inner.lookup_i64(call_expr).map_err(val_err)
    }

    #[pyo3(signature = (
        facts_schedule,
        rulesets,
        equations,
        depth,
        always_run_facts=true,
        growth=DEFAULT_SATURATION.growth,
        iter_depth=DEFAULT_SATURATION.depth,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn saturate<'py>(
        &mut self,
        py: Python<'py>,
        facts_schedule: &str,
        rulesets: Vec<(String, String)>,
        equations: usize,
        depth: usize,
        always_run_facts: bool,
        growth: usize,
        iter_depth: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
        let pairs: Vec<(&str, &str)> = rulesets
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let rep = self
            .inner
            .saturate(facts_schedule, always_run_facts, &pairs, equations, depth, sat)
            .map_err(val_err)?;
        report_to_py(py, &rep)
    }

    fn run_walking_closure(&mut self, walking_id: &str, moments: bool) -> PyResult<(bool, usize)> {
        self.inner
            .run_walking_closure(walking_id, moments)
            .map_err(val_err)
    }

    fn run_plain_walked(&mut self) -> PyResult<(bool, usize)> {
        self.inner.run_plain_walked().map_err(val_err)
    }

    #[pyo3(signature = (
        walking_id,
        decoupled_name,
        decoupled_id,
        moments,
        admitted_rulesets,
        equations,
        depth,
        root_handles,
        step_handles,
        merge_handles,
        target,
        leaves,
        params,
        growth=DEFAULT_SATURATION.growth,
        iter_depth=DEFAULT_SATURATION.depth,
        exact=false,
        checked=false,
        exact_step_budget=50_000,
        literals=None,
        states=None,
        rescaled_ops=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_derivation_plan<'py>(
        &mut self,
        py: Python<'py>,
        walking_id: &str,
        decoupled_name: &str,
        decoupled_id: &str,
        moments: bool,
        admitted_rulesets: Vec<(String, String)>,
        equations: usize,
        depth: usize,
        root_handles: Vec<String>,
        step_handles: Vec<String>,
        merge_handles: Vec<String>,
        target: &Bound<'_, PyAny>,
        leaves: &Bound<'_, PyDict>,
        params: &Bound<'_, PyList>,
        growth: usize,
        iter_depth: usize,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
        literals: Option<Vec<(Vec<usize>, String)>>,
        states: Option<Vec<(Vec<usize>, String)>>,
        rescaled_ops: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
        let mut spec = build_price_spec(
            target,
            "walk",
            false,
            true,
            None,
            leaves,
            params,
            literals,
            None,
        )?;
        if let Some(st) = states {
            spec.states = st;
        }
        if let Some(ro) = rescaled_ops {
            spec.rescaled_ops = ro;
        }
        let DerivationPlanResult {
            sat_report,
            accumulating,
            adding,
            rescaling,
            merging,
            extraction,
        } = self
            .inner
            .run_derivation_plan(
                walking_id,
                decoupled_name,
                decoupled_id,
                moments,
                &admitted_rulesets,
                equations,
                depth,
                sat,
                &root_handles,
                &step_handles,
                &merge_handles,
                &spec,
                exact,
                checked,
                exact_step_budget,
            )
            .map_err(alg_err)?;
        let d = PyDict::new(py);
        d.set_item("report", report_to_py(py, &sat_report)?)?;
        d.set_item("accumulating", accumulating)?;
        d.set_item("adding", adding)?;
        d.set_item("rescaling", rescaling)?;
        d.set_item("merging", merging)?;
        d.set_item("outcome", outcome_to_py(py, extraction)?)?;
        Ok(d)
    }

    #[pyo3(signature = (
        target,
        schedule,
        leaves,
        params,
        root_name=None,
        stable=false,
        forbid_derivation_markers=false,
        forms_kind=None,
        exact=false,
        checked=false,
        exact_step_budget=50_000,
        max_variants=1,
        also_extract_stable=false,
        per_root_variants=0,
        literals=None,
        expected_roots=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn extract_priced<'py>(
        &mut self,
        py: Python<'py>,
        target: &Bound<'_, PyAny>,
        schedule: &str,
        leaves: &Bound<'_, PyDict>,
        params: &Bound<'_, PyList>,
        root_name: Option<&str>,
        stable: bool,
        forbid_derivation_markers: bool,
        forms_kind: Option<&str>,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
        max_variants: usize,
        also_extract_stable: bool,
        per_root_variants: usize,
        literals: Option<Vec<(Vec<usize>, String)>>,
        expected_roots: Option<Vec<(Option<Vec<usize>>, Option<String>)>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let spec = build_price_spec(
            target,
            schedule,
            stable,
            forbid_derivation_markers,
            forms_kind,
            leaves,
            params,
            literals,
            expected_roots,
        )?;
        let out = self
            .inner
            .extract_priced(
                &spec,
                root_name,
                exact,
                checked,
                exact_step_budget,
                max_variants,
                also_extract_stable,
                per_root_variants,
            )
            .map_err(alg_err)?;
        outcome_to_py(py, out)
    }

    #[pyo3(signature = (root_name=None))]
    fn extract_default<'py>(
        &mut self,
        py: Python<'py>,
        root_name: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let arena = self.inner.extract_default(root_name).map_err(val_err)?;
        arena_to_py(py, &arena)
    }

    fn close(&mut self) {
        self.inner.close();
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.inner.close();
    }
}

// ---------------------------------------------------------------------------
// RIMEDER1 binary derivation store
// ---------------------------------------------------------------------------

#[pyfunction]
fn algebra_store_encode<'py>(
    py: Python<'py>,
    key_hex: &str,
    payload: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let key = parse_key32(key_hex)?;
    Ok(PyBytes::new(py, &store::encode_entry(&key, payload)))
}

#[pyfunction]
fn algebra_store_decode<'py>(
    py: Python<'py>,
    key_hex: &str,
    raw: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let key = parse_key32(key_hex)?;
    let decoded = store::decode_entry(&key, raw).map_err(store_err)?;
    Ok(PyBytes::new(py, decoded))
}

#[pyfunction]
fn algebra_store_write_file(
    py: Python<'_>,
    path: &str,
    key_hex: &str,
    payload: &[u8],
) -> PyResult<()> {
    let key = parse_key32(key_hex)?;
    let path_buf = PathBuf::from(path);
    let owned_payload = payload.to_vec();
    py.allow_threads(move || store::write_framed_file(&path_buf, &key, &owned_payload))
        .map_err(store_err)
}

#[pyfunction]
fn algebra_store_read_file<'py>(
    py: Python<'py>,
    path: &str,
    key_hex: &str,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let key = parse_key32(key_hex)?;
    let path_buf = PathBuf::from(path);
    let result = py.allow_threads(move || store::read_framed_file(&path_buf, &key));
    match result {
        Ok(bytes) => Ok(Some(PyBytes::new(py, &bytes))),
        Err(StoreError::NotFound(_)) => Ok(None),
        Err(err) => Err(store_err(err)),
    }
}

#[pyfunction]
fn algebra_store_read_from_dirs<'py>(
    py: Python<'py>,
    dirs: Vec<String>,
    filename: &str,
    key_hex: &str,
) -> PyResult<Option<(String, Bound<'py, PyBytes>)>> {
    let key = parse_key32(key_hex)?;
    let dir_bufs: Vec<PathBuf> = dirs.into_iter().map(PathBuf::from).collect();
    let fname = filename.to_owned();
    let result = py.allow_threads(move || {
        let path_refs: Vec<&Path> = dir_bufs.iter().map(PathBuf::as_path).collect();
        store::read_framed_from_dirs(&path_refs, &fname, &key)
    });
    match result {
        Ok(Some((found_path, bytes))) => Ok(Some((
            found_path.to_string_lossy().into_owned(),
            PyBytes::new(py, &bytes),
        ))),
        Ok(None) => Ok(None),
        Err(err) => Err(store_err(err)),
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prim_name,
    kind=None,
    broadcast_dimensions=None,
    permutation=None,
    squeeze_dimensions=None,
    reshape_new_sizes=None,
    reshape_dimensions=None,
    reduce_axes=None,
    dot_lhs_contracted=None,
    dot_rhs_contracted=None,
    dot_lhs_batch=None,
    dot_rhs_batch=None,
    layout=None,
))]
fn algebra_axis_moves(
    prim_name: &str,
    kind: Option<&str>,
    broadcast_dimensions: Option<Vec<usize>>,
    permutation: Option<Vec<usize>>,
    squeeze_dimensions: Option<Vec<usize>>,
    reshape_new_sizes: Option<Vec<usize>>,
    reshape_dimensions: Option<Vec<usize>>,
    reduce_axes: Option<Vec<usize>>,
    dot_lhs_contracted: Option<Vec<usize>>,
    dot_rhs_contracted: Option<Vec<usize>>,
    dot_lhs_batch: Option<Vec<usize>>,
    dot_rhs_batch: Option<Vec<usize>>,
    layout: Option<Vec<usize>>,
) -> PyResult<Option<Vec<Vec<Option<usize>>>>> {
    lag::axis_moves(
        prim_name,
        kind,
        broadcast_dimensions.as_deref(),
        permutation.as_deref(),
        squeeze_dimensions.as_deref(),
        reshape_new_sizes.as_deref(),
        reshape_dimensions.as_deref(),
        reduce_axes.as_deref(),
        dot_lhs_contracted.as_deref(),
        dot_rhs_contracted.as_deref(),
        dot_lhs_batch.as_deref(),
        dot_rhs_batch.as_deref(),
        layout.as_deref(),
    )
    .map_err(val_err)
}

#[pyfunction]
fn algebra_lag_cancels(
    nodes_py: &Bound<'_, PyList>,
    literals_py: Vec<(bool, Option<f64>)>,
    param_moves: Vec<Option<Vec<Vec<Option<usize>>>>>,
    outputs: Vec<usize>,
    maxima: Vec<usize>,
    sums: Vec<usize>,
    lag_val: f64,
) -> PyResult<bool> {
    let mut nodes = Vec::with_capacity(nodes_py.len());
    for item in nodes_py.iter() {
        let d = item.downcast::<PyDict>()?;
        let op: String = d
            .get_item("op")?
            .ok_or_else(|| val_err("lag node missing 'op'"))?
            .extract()?;
        let children: Vec<usize> = d
            .get_item("children")?
            .ok_or_else(|| val_err("lag node missing 'children'"))?
            .extract()?;
        let text_arg: Option<String> = match d.get_item("text_arg")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_arg: Option<i64> = match d.get_item("int_arg")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_vec_arg: Vec<usize> = match d.get_item("int_vec_arg")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let shape: Vec<usize> = match d.get_item("shape")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let dtype: Option<String> = match d.get_item("dtype")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        nodes.push(LagNode {
            op,
            children,
            text_arg,
            int_arg,
            int_vec_arg,
            shape,
            dtype,
        });
    }
    let literals = literals_py
        .into_iter()
        .map(|(all_zero, positive_max)| LagLiteralInfo {
            all_zero,
            positive_max,
        })
        .collect();
    let graph = LagGraph {
        nodes,
        literals,
        param_moves,
        outputs,
        maxima,
        sums,
        lag: lag_val,
    };
    lag::lag_cancels(&graph).map_err(val_err)
}

pub fn register_algebra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ALGEBRA_STORE_FORMAT_VERSION", store::STORE_FORMAT_VERSION)?;

    m.add(
        "GreedyDearerError",
        m.py().get_type::<GreedyDearerError>(),
    )?;
    m.add("StoreTornError", m.py().get_type::<StoreTornError>())?;
    m.add_class::<PyRimeEGraph>()?;
    m.add_class::<PyRimeMilpSession>()?;

    m.add_function(wrap_pyfunction!(algebra_compile_runtime_ruleset, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_rulesets_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_facts_ruleset_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_scan_rulesets_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_root_patterns, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_obligations, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_audit, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_audit_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_term_header, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_derive_header, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_scan_token_header, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_scan_chunk_header, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_product_work, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_plan_contraction_sums, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_price_traced_region, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_saturate_and_extract, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_saturate_and_extract_batch, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_saturate_and_extract_multi, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_check_equivalences, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_derive_scan_token, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_derive_scan_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_run_custom_saturation, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_encode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_decode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_write_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_from_dirs, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_axis_moves, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_lag_cancels, m)?)?;
    Ok(())
}
