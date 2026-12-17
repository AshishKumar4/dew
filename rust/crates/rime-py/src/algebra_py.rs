//! PyO3 `abi3-py312` bindings for `rime-algebra` (Stage 2b):
//! - Single-source-of-truth typed rule AST, window head patterns, and SMT-LIB2 obligations
//! - Pooled in-process `egglog` saturation + `rayon` parallel multi-region batching (GIL released)
//! - Native `rime-facts` DAG pricing & extraction (`Fused`/`Walk`/`Carry`, exact + greedy + variants)
//! - Binary `RIMEDER1` derivation store (`store.rs`)
//! - Native range/sign/norm/softmax proof analyzer (`proofs.rs`, replacing `dew.algebra._proofs`)

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList};

use rime_algebra::ast::{
    Action, Expr, Fact, RuleFamilySpec, RuleSpec, RulesetSpec, compile_runtime_ruleset,
};
use rime_algebra::derive_rules;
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
use rime_algebra::proofs::{
    self, Apart, DtypeInfo, Magnitude, NanGuardContext, NormTrack, SoftmaxTrack,
};
use rime_algebra::rules;
use rime_algebra::scan_rules::{self, ChunkSpec};
use rime_algebra::smt_cert;
use rime_algebra::store::{self, StoreError};
use rime_canon::framing::from_hex;
use rime_facts::op_work::{DotArithmeticSpec, FormsTable};

use crate::facts_py::{PyWork, extract_target};

pyo3::create_exception!(_rime, GreedyDearerError, PyValueError);
pyo3::create_exception!(_rime, StoreTornError, PyValueError);

fn val_err(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

fn store_err(err: StoreError) -> PyErr {
    match err {
        StoreError::Torn(msg) => StoreTornError::new_err(msg),
        StoreError::UnsupportedVersion { .. } | StoreError::PayloadLengthMismatch { .. } => {
            StoreTornError::new_err(err.to_string())
        }
        StoreError::Io(msg) => PyOSError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn alg_err(err: AlgebraError) -> PyErr {
    match err {
        AlgebraError::GreedyDearerThanExact { .. } => GreedyDearerError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_key32(hex: &str) -> PyResult<[u8; 32]> {
    from_hex(hex).ok_or_else(|| val_err(format!("expected 64-char hex key digest, got {hex:?}")))
}

fn parse_dtype(name: &str) -> PyResult<DtypeInfo> {
    DtypeInfo::from_name(name).ok_or_else(|| val_err(format!("unsupported dtype {name:?}")))
}

fn parse_opt_dtype(name: Option<&str>) -> PyResult<Option<DtypeInfo>> {
    match name {
        None => Ok(None),
        Some(n) => Ok(Some(parse_dtype(n)?)),
    }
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

fn py_to_expr(obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("expr AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "var" => Ok(Expr::Var(
            d.get_item("name")?
                .ok_or_else(|| val_err("var expr missing 'name'"))?
                .extract()?,
        )),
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
                args.push(py_to_expr(&item)?);
            }
            Ok(Expr::Call { op, args })
        }
        other => Err(val_err(format!("unknown expr AST kind {other:?}"))),
    }
}

fn py_to_fact(obj: &Bound<'_, PyAny>) -> PyResult<Fact> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("fact AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "eq" => Ok(Fact::Eq(
            py_to_expr(&d.get_item("lhs")?.ok_or_else(|| val_err("eq fact missing 'lhs'"))?)?,
            py_to_expr(&d.get_item("rhs")?.ok_or_else(|| val_err("eq fact missing 'rhs'"))?)?,
        )),
        "expr" => Ok(Fact::Expr(py_to_expr(
            &d.get_item("expr")?.ok_or_else(|| val_err("expr fact missing 'expr'"))?,
        )?)),
        other => Err(val_err(format!("unknown fact AST kind {other:?}"))),
    }
}

fn py_to_action(obj: &Bound<'_, PyAny>) -> PyResult<Action> {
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
            )?,
            py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("union action missing 'rhs'"))?,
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
                args.push(py_to_expr(&item)?);
            }
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("set action missing 'rhs'"))?,
            )?;
            Ok(Action::Set { func, args, rhs })
        }
        "expr" => Ok(Action::Expr(py_to_expr(
            &d.get_item("expr")?
                .ok_or_else(|| val_err("expr action missing 'expr'"))?,
        )?)),
        other => Err(val_err(format!("unknown action AST kind {other:?}"))),
    }
}

fn py_to_rule(obj: &Bound<'_, PyAny>) -> PyResult<RuleSpec> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("rule AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "rewrite" | "birewrite" => {
            let lhs = py_to_expr(
                &d.get_item("lhs")?
                    .ok_or_else(|| val_err("rewrite missing 'lhs'"))?,
            )?;
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("rewrite missing 'rhs'"))?,
            )?;
            let mut when = Vec::new();
            if let Some(w_obj) = d.get_item("when")?
                && !w_obj.is_none()
            {
                for item in w_obj.downcast::<PyList>()?.iter() {
                    when.push(py_to_fact(&item)?);
                }
            }
            Ok(if kind == "rewrite" {
                RuleSpec::Rewrite { lhs, rhs, when }
            } else {
                RuleSpec::BiRewrite { lhs, rhs, when }
            })
        }
        "rule" => {
            let mut facts = Vec::new();
            if let Some(f_obj) = d.get_item("facts")?
                && !f_obj.is_none()
            {
                for item in f_obj.downcast::<PyList>()?.iter() {
                    facts.push(py_to_fact(&item)?);
                }
            }
            let mut actions = Vec::new();
            if let Some(a_obj) = d.get_item("actions")?
                && !a_obj.is_none()
            {
                for item in a_obj.downcast::<PyList>()?.iter() {
                    actions.push(py_to_action(&item)?);
                }
            }
            Ok(RuleSpec::Rule { facts, actions })
        }
        other => Err(val_err(format!("unknown rule AST kind {other:?}"))),
    }
}

#[pyfunction]
fn algebra_compile_runtime_ruleset<'py>(
    py: Python<'py>,
    egglog_id: &str,
    rules_ast: &Bound<'_, PyList>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed = Vec::with_capacity(rules_ast.len());
    for item in rules_ast.iter() {
        parsed.push(py_to_rule(&item)?);
    }
    let compiled = compile_runtime_ruleset(egglog_id, &parsed);
    let out = PyDict::new(py);
    out.set_item("egglog_source", compiled.egglog_source)?;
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
            parsed_rules.push(py_to_rule(&r)?);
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

fn parse_schedule(name: &str) -> PyResult<PriceSchedule> {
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

fn report_to_py<'py>(py: Python<'py>, rep: &SaturationReport) -> PyResult<Bound<'py, PyDict>> {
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

fn cost_to_py<'py>(py: Python<'py>, cost: &MultiLevelCost) -> PyResult<Bound<'py, PyList>> {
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
fn build_price_spec(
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
fn algebra_store_write_file(path: &str, key_hex: &str, payload: &[u8]) -> PyResult<()> {
    let key = parse_key32(key_hex)?;
    store::write_framed_file(Path::new(path), &key, payload).map_err(store_err)
}

#[pyfunction]
fn algebra_store_read_file<'py>(
    py: Python<'py>,
    path: &str,
    key_hex: &str,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let key = parse_key32(key_hex)?;
    match store::read_framed_file(Path::new(path), &key) {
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
    let path_refs: Vec<&Path> = dirs.iter().map(Path::new).collect();
    match store::read_framed_from_dirs(&path_refs, filename, &key) {
        Ok(Some((found_path, bytes))) => Ok(Some((
            found_path.to_string_lossy().into_owned(),
            PyBytes::new(py, &bytes),
        ))),
        Ok(None) => Ok(None),
        Err(err) => Err(store_err(err)),
    }
}

static VERDICT_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn split_checked_entry_path(path: &Path) -> Result<(&Path, &std::ffi::OsStr), store::StoreError> {
    let Some(std::path::Component::Normal(file_name)) = path.components().next_back() else {
        return Err(store::StoreError::Torn("entry path has no normal file name".into()));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((parent, file_name))
}

#[cfg(unix)]
fn open_checked_parent_dir(
    parent: &Path,
    missing_display: &Path,
) -> Result<std::fs::File, store::StoreError> {
    use std::os::unix::fs::OpenOptionsExt;

    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(parent)
    {
        Ok(dir) => Ok(dir),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(store::StoreError::NotFound(missing_display.display().to_string()))
        }
        Err(err) => {
            if matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                return Err(store::StoreError::Torn(
                    "entry parent directory is a symlink or non-directory".into(),
                ));
            }
            Err(store::StoreError::Io(err.to_string()))
        }
    }
}

#[cfg(unix)]
fn ensure_checked_parent_dir(
    parent: &Path,
    missing_display: &Path,
) -> Result<std::fs::File, store::StoreError> {
    match open_checked_parent_dir(parent, missing_display) {
        Ok(dir) => return Ok(dir),
        Err(store::StoreError::NotFound(_)) => {}
        Err(err) => return Err(err),
    }
    if let Some(grandparent) = parent.parent()
        && !grandparent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(grandparent)
            .map_err(|err| store::StoreError::Io(err.to_string()))?;
    }
    match std::fs::create_dir(parent) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(err) => return Err(store::StoreError::Io(err.to_string())),
    }
    open_checked_parent_dir(parent, missing_display)
}

#[cfg(unix)]
fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, store::StoreError> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};

    let (parent, file_name) = split_checked_entry_path(path)?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| store::StoreError::Torn("entry file name contains NUL".into()))?;
    let dir = open_checked_parent_dir(parent, path)?;
    // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_name` is a valid
    // NUL-terminated C string; on success the returned descriptor is immediately owned by `File`.
    let raw_fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c_name.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if raw_fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::NotFound {
            return Err(store::StoreError::NotFound(path.display().to_string()));
        }
        if err.raw_os_error() == Some(libc::ELOOP) {
            return Err(store::StoreError::Torn(
                "entry path is a symbolic link".into(),
            ));
        }
        return Err(store::StoreError::Io(err.to_string()));
    }
    // SAFETY: `raw_fd >= 0` was returned by `openat` above and has no other owner.
    Ok(unsafe { std::fs::File::from_raw_fd(raw_fd) })
}

#[cfg(unix)]
fn write_bounded_nofollow_file(
    path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, store::StoreError> {
    use std::ffi::CString;
    use std::io::Write;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::sync::atomic::Ordering;

    let Some(frame) = store::encode_bounded_entry(key_digest, payload, max_bytes) else {
        return Ok(false);
    };
    let (parent, file_name) = split_checked_entry_path(path)?;
    let c_name = CString::new(file_name.as_bytes())
        .map_err(|_| store::StoreError::Torn("entry file name contains NUL".into()))?;
    let dir = ensure_checked_parent_dir(parent, path)?;
    let pid = std::process::id();
    let mut created: Option<(CString, std::fs::File)> = None;
    for _ in 0..64 {
        let seq = VERDICT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_bytes = Vec::with_capacity(file_name.len() + 32);
        tmp_bytes.push(b'.');
        tmp_bytes.extend_from_slice(file_name.as_bytes());
        tmp_bytes.extend_from_slice(format!(".{pid}.{seq}.tmp").as_bytes());
        let c_tmp = CString::new(tmp_bytes)
            .map_err(|_| store::StoreError::Torn("entry file name contains NUL".into()))?;
        // SAFETY: `dir.as_raw_fd()` is a live open directory descriptor and `c_tmp` is a valid
        // NUL-terminated C string; on success `tmp_fd` is owned solely by `File`.
        let tmp_fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                c_tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o666 as libc::c_uint,
            )
        };
        if tmp_fd >= 0 {
            // SAFETY: `tmp_fd >= 0` was returned by `openat` above with no other owner.
            let file = unsafe { std::fs::File::from_raw_fd(tmp_fd) };
            created = Some((c_tmp, file));
            break;
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::AlreadyExists {
            continue;
        }
        return Err(store::StoreError::Io(err.to_string()));
    }
    let (c_tmp, mut tmp_file) = created.ok_or_else(|| {
        store::StoreError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
    })?;
    if let Err(err) = tmp_file.write_all(&frame).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
        let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
        return Err(store::StoreError::Io(err.to_string()));
    }
    drop(tmp_file);
    // SAFETY: `dir` is open and both `c_tmp` and `c_name` are valid NUL-terminated C strings.
    let rc = unsafe { libc::renameat(dir.as_raw_fd(), c_tmp.as_ptr(), dir.as_raw_fd(), c_name.as_ptr()) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        // SAFETY: `dir` is open and `c_tmp` is a valid NUL-terminated C string.
        let _ = unsafe { libc::unlinkat(dir.as_raw_fd(), c_tmp.as_ptr(), 0) };
        return Err(store::StoreError::Io(err.to_string()));
    }
    Ok(true)
}

#[cfg(windows)]
mod win_store_io {
    use std::ffi::{OsStr, OsString, c_void};
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::path::Path;
    use std::ptr::null_mut;
    use std::sync::atomic::Ordering;

    use rime_algebra::store::{self, StoreError};

    use super::{VERDICT_TMP_SEQ, split_checked_entry_path};

    const FILE_ADD_FILE: u32 = 0x0000_0002;
    const FILE_TRAVERSE: u32 = 0x0000_0020;
    const FILE_DELETE_CHILD: u32 = 0x0000_0040;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const DELETE: u32 = 0x0001_0000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_GENERIC_READ: u32 = 0x0012_0089;
    const FILE_GENERIC_WRITE: u32 = 0x0012_0116;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;

    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
    const OBJ_DONT_REPARSE: u32 = 0x0000_1000;

    const FILE_OPEN: u32 = 1;
    const FILE_CREATE: u32 = 2;
    const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
    const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
    const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const FILE_RENAME_INFORMATION: u32 = 10;
    const FILE_DISPOSITION_INFORMATION: u32 = 13;
    const FILE_RENAME_INFORMATION_EX: u32 = 65;
    const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
    const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x0000_0002;

    const STATUS_STOPPED_ON_SYMLINK: i32 = 0x8000_002D_u32 as i32;
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
    const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034_u32 as i32;
    const STATUS_OBJECT_NAME_COLLISION: i32 = 0xC000_0035_u32 as i32;
    const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xC000_003A_u32 as i32;
    const STATUS_FILE_IS_A_DIRECTORY: i32 = 0xC000_00BA_u32 as i32;
    const STATUS_NOT_SUPPORTED: i32 = 0xC000_00BB_u32 as i32;
    const STATUS_REPARSE_POINT_ENCOUNTERED: i32 = 0xC000_050B_u32 as i32;

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *mut UnicodeString,
        attributes: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    #[repr(C)]
    struct IoStatusBlock {
        status_or_ptr: *mut c_void,
        information: usize,
    }

    #[repr(C)]
    struct FileDispositionInfo {
        delete_file: u8,
    }

    #[repr(C)]
    struct FileRenameInfo {
        flags_or_replace: u32,
        root_directory: *mut c_void,
        file_name_length: u32,
        file_name: [u16; 1],
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtCreateFile(
            file_handle: *mut *mut c_void,
            desired_access: u32,
            object_attributes: *mut ObjectAttributes,
            io_status_block: *mut IoStatusBlock,
            allocation_size: *mut i64,
            file_attributes: u32,
            share_access: u32,
            create_disposition: u32,
            create_options: u32,
            ea_buffer: *mut c_void,
            ea_length: u32,
        ) -> i32;

        fn NtSetInformationFile(
            file_handle: *mut c_void,
            io_status_block: *mut IoStatusBlock,
            file_information: *const c_void,
            length: u32,
            file_information_class: u32,
        ) -> i32;

        fn RtlNtStatusToDosError(status: i32) -> u32;
    }

    fn nt_status_message(status: i32) -> String {
        // SAFETY: `RtlNtStatusToDosError` is a pure status-code lookup in ntdll.
        let dos = unsafe { RtlNtStatusToDosError(status) };
        std::io::Error::from_raw_os_error(dos as i32).to_string()
    }

    fn encode_single_utf16_component(name: &OsStr) -> Result<Vec<u16>, StoreError> {
        let units: Vec<u16> = name.encode_wide().collect();
        if units.is_empty()
            || units == [u16::from(b'.')]
            || units == [u16::from(b'.'), u16::from(b'.')]
            || units.iter().any(|&u| {
                u == 0 || u == u16::from(b'\\') || u == u16::from(b'/') || u == u16::from(b':')
            })
        {
            return Err(StoreError::Torn("entry path has invalid file name".into()));
        }
        let byte_len = units
            .len()
            .checked_mul(2)
            .ok_or_else(|| StoreError::Torn("entry file name too long".into()))?;
        if byte_len > usize::from(u16::MAX) {
            return Err(StoreError::Torn("entry file name too long".into()));
        }
        Ok(units)
    }

    fn open_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
        for_write: bool,
    ) -> Result<std::fs::File, StoreError> {
        let access = if for_write {
            FILE_TRAVERSE | FILE_READ_ATTRIBUTES | FILE_ADD_FILE | FILE_DELETE_CHILD
        } else {
            FILE_TRAVERSE | FILE_READ_ATTRIBUTES
        };
        let dir = match std::fs::OpenOptions::new()
            .access_mode(access)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(parent)
        {
            Ok(dir) => dir,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(missing_display.display().to_string()));
            }
            Err(err) => return Err(StoreError::Io(err.to_string())),
        };
        let dir_meta = dir.metadata().map_err(|err| StoreError::Io(err.to_string()))?;
        if !dir_meta.is_dir() || (dir_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(StoreError::Torn(
                "entry parent directory is a reparse point or non-directory".into(),
            ));
        }
        Ok(dir)
    }

    fn ensure_checked_parent_dir(
        parent: &Path,
        missing_display: &Path,
    ) -> Result<std::fs::File, StoreError> {
        match open_checked_parent_dir(parent, missing_display, true) {
            Ok(dir) => return Ok(dir),
            Err(StoreError::NotFound(_)) => {}
            Err(err) => return Err(err),
        }
        if let Some(grandparent) = parent.parent()
            && !grandparent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(grandparent).map_err(|err| StoreError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(parent) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(StoreError::Io(err.to_string())),
        }
        open_checked_parent_dir(parent, missing_display, true)
    }

    fn nt_open_relative_file(
        dir: &std::fs::File,
        name_utf16: &mut [u16],
        desired_access: u32,
        share_access: u32,
        create_disposition: u32,
    ) -> Result<std::fs::File, i32> {
        let byte_len = (name_utf16.len() * 2) as u16;
        let mut ustr = UnicodeString {
            length: byte_len,
            maximum_length: byte_len,
            buffer: name_utf16.as_mut_ptr(),
        };
        let mut oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: dir.as_raw_handle(),
            object_name: &mut ustr,
            attributes: OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE,
            security_descriptor: null_mut(),
            security_quality_of_service: null_mut(),
        };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        let mut handle: *mut c_void = null_mut();
        // SAFETY: `dir` is a live directory handle, `ustr` points to `name_utf16` for the duration
        // of the call, and `oa`/`iosb`/`handle` are properly aligned stack structs. On NT_SUCCESS
        // (`status >= 0`), `handle` is exclusively owned and wrapped immediately in `File`.
        let status = unsafe {
            NtCreateFile(
                &mut handle,
                desired_access,
                &mut oa,
                &mut iosb,
                null_mut(),
                FILE_ATTRIBUTE_NORMAL,
                share_access,
                create_disposition,
                FILE_OPEN_REPARSE_POINT | FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT,
                null_mut(),
                0,
            )
        };
        if status < 0 || handle.is_null() {
            return Err(if status < 0 {
                status
            } else {
                STATUS_REPARSE_POINT_ENCOUNTERED
            });
        }
        // SAFETY: `NtCreateFile` returned success with a fresh owned file handle.
        Ok(unsafe { std::fs::File::from_raw_handle(handle) })
    }

    fn nt_mark_delete_on_close(file: &std::fs::File) {
        let info = FileDispositionInfo { delete_file: 1 };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `file` is an open handle with `DELETE` access and `info`/`iosb` live through the call.
        let _ = unsafe {
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                (&info as *const FileDispositionInfo).cast::<c_void>(),
                std::mem::size_of::<FileDispositionInfo>() as u32,
                FILE_DISPOSITION_INFORMATION,
            )
        };
    }

    fn nt_rename_relative_with_class(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
        flags_or_replace: u32,
        info_class: u32,
    ) -> i32 {
        let name_offset = std::mem::offset_of!(FileRenameInfo, file_name);
        let name_bytes = target_utf16.len() * 2;
        let payload_bytes = (name_offset + name_bytes).max(std::mem::size_of::<FileRenameInfo>());
        let word_len = payload_bytes.div_ceil(std::mem::size_of::<usize>());
        let mut buf = vec![0usize; word_len];
        let base_ptr = buf.as_mut_ptr().cast::<u8>();
        let header = FileRenameInfo {
            flags_or_replace,
            root_directory: dir.as_raw_handle(),
            file_name_length: name_bytes as u32,
            file_name: [0],
        };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `buf` is `usize`-aligned (matching `align_of::<FileRenameInfo>()`), has size
        // `>= payload_bytes >= size_of::<FileRenameInfo>()` and `>= name_offset + name_bytes`,
        // and both `file` and `dir` are live handles for the duration of `NtSetInformationFile`.
        unsafe {
            std::ptr::write(base_ptr.cast::<FileRenameInfo>(), header);
            std::ptr::copy_nonoverlapping(
                target_utf16.as_ptr().cast::<u8>(),
                base_ptr.add(name_offset),
                name_bytes,
            );
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                base_ptr.cast::<c_void>(),
                payload_bytes as u32,
                info_class,
            )
        }
    }

    fn nt_rename_relative(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
    ) -> Result<(), i32> {
        let ex_status = nt_rename_relative_with_class(
            file,
            dir,
            target_utf16,
            FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS,
            FILE_RENAME_INFORMATION_EX,
        );
        if ex_status >= 0 {
            return Ok(());
        }
        if matches!(
            ex_status,
            STATUS_INVALID_INFO_CLASS | STATUS_INVALID_PARAMETER | STATUS_NOT_SUPPORTED
        ) {
            let legacy_status = nt_rename_relative_with_class(
                file,
                dir,
                target_utf16,
                1,
                FILE_RENAME_INFORMATION,
            );
            return if legacy_status >= 0 {
                Ok(())
            } else {
                Err(legacy_status)
            };
        }
        Err(ex_status)
    }

    pub(super) fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, StoreError> {
        let (parent, file_name) = split_checked_entry_path(path)?;
        let mut name_utf16 = encode_single_utf16_component(file_name)?;
        let dir = open_checked_parent_dir(parent, path, false)?;
        let file = match nt_open_relative_file(
            &dir,
            &mut name_utf16,
            FILE_GENERIC_READ | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_OPEN,
        ) {
            Ok(file) => file,
            Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) => {
                return Err(StoreError::NotFound(path.display().to_string()));
            }
            Err(
                STATUS_REPARSE_POINT_ENCOUNTERED
                | STATUS_STOPPED_ON_SYMLINK
                | STATUS_FILE_IS_A_DIRECTORY,
            ) => {
                return Err(StoreError::Torn(
                    "entry path is a reparse point or non-regular file".into(),
                ));
            }
            Err(status) => return Err(StoreError::Io(nt_status_message(status))),
        };
        let file_meta = file.metadata().map_err(|err| StoreError::Io(err.to_string()))?;
        if (file_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(StoreError::Torn("entry path is a reparse point".into()));
        }
        Ok(file)
    }

    pub(super) fn write_bounded_nofollow_file(
        path: &Path,
        key_digest: &[u8; 32],
        payload: &[u8],
        max_bytes: usize,
    ) -> Result<bool, StoreError> {
        let Some(frame) = store::encode_bounded_entry(key_digest, payload, max_bytes) else {
            return Ok(false);
        };
        let (parent, file_name) = split_checked_entry_path(path)?;
        let target_utf16 = encode_single_utf16_component(file_name)?;
        let dir = ensure_checked_parent_dir(parent, path)?;
        let pid = std::process::id();
        let mut created: Option<std::fs::File> = None;
        for _ in 0..64 {
            let seq = VERDICT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut tmp_name = OsString::from(".");
            tmp_name.push(file_name);
            tmp_name.push(format!(".{pid}.{seq}.tmp"));
            let mut tmp_utf16 = encode_single_utf16_component(&tmp_name)?;
            match nt_open_relative_file(
                &dir,
                &mut tmp_utf16,
                FILE_GENERIC_WRITE | DELETE | SYNCHRONIZE,
                0,
                FILE_CREATE,
            ) {
                Ok(file) => {
                    created = Some(file);
                    break;
                }
                Err(STATUS_OBJECT_NAME_COLLISION) => continue,
                Err(STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) => {
                    return Err(StoreError::Torn(
                        "entry parent directory became a reparse point".into(),
                    ));
                }
                Err(status) => return Err(StoreError::Io(nt_status_message(status))),
            }
        }
        let mut tmp_file = created.ok_or_else(|| {
            StoreError::Io(
                "failed to allocate unique exclusive temp file after 64 attempts".into(),
            )
        })?;
        if let Err(err) = tmp_file.write_all(&frame).and_then(|()| tmp_file.flush()) {
            nt_mark_delete_on_close(&tmp_file);
            return Err(StoreError::Io(err.to_string()));
        }
        if let Err(status) = nt_rename_relative(&tmp_file, &dir, &target_utf16) {
            nt_mark_delete_on_close(&tmp_file);
            if matches!(status, STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) {
                return Err(StoreError::Torn(
                    "entry destination could not be published without reparsing".into(),
                ));
            }
            return Err(StoreError::Io(nt_status_message(status)));
        }
        Ok(true)
    }
}

#[cfg(windows)]
use win_store_io::{open_regular_nofollow, write_bounded_nofollow_file};

#[cfg(not(any(unix, windows)))]
fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, store::StoreError> {
    match std::fs::File::open(path) {
        Ok(file) => Ok(file),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Err(store::StoreError::NotFound(path.display().to_string()))
        }
        Err(err) => Err(store::StoreError::Io(err.to_string())),
    }
}

#[cfg(not(any(unix, windows)))]
fn write_bounded_nofollow_file(
    path: &Path,
    key_digest: &[u8; 32],
    payload: &[u8],
    max_bytes: usize,
) -> Result<bool, store::StoreError> {
    if store::encode_bounded_entry(key_digest, payload, max_bytes).is_none() {
        return Ok(false);
    }
    store::write_framed_file(path, key_digest, payload)?;
    Ok(true)
}

fn extract_finite_json_number(val: &Bound<'_, PyAny>) -> Option<f64> {
    if val.is_instance_of::<PyBool>() {
        return None;
    }
    if !(val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>()) {
        return None;
    }
    let num = val.extract::<f64>().ok()?;
    num.is_finite().then_some(num)
}

type ParsedVerdict = (f64, Vec<f64>, Option<f64>);

fn parse_verdict_payload_json(py: Python<'_>, payload: &[u8]) -> Option<ParsedVerdict> {
    let text = std::str::from_utf8(payload).ok()?;
    let json_mod = py.import("json").ok()?;
    let parsed = json_mod.call_method1("loads", (text,)).ok()?;
    let record = parsed.downcast::<PyDict>().ok()?;
    let format_val = record.get_item("format").ok()??;
    if format_val.is_instance_of::<PyBool>() || !format_val.is_instance_of::<PyInt>() {
        return None;
    }
    if format_val.extract::<i64>().ok() != Some(store::VERDICT_FORMAT_VERSION) {
        return None;
    }
    let optimum_obj = record.get_item("optimum").ok()??;
    let optimum = extract_finite_json_number(&optimum_obj)?;
    let chosen_obj = record.get_item("chosen").ok()??;
    let chosen_list = chosen_obj.downcast::<PyList>().ok()?;
    let mut chosen = Vec::with_capacity(chosen_list.len());
    for elem in chosen_list.iter() {
        chosen.push(extract_finite_json_number(&elem)?);
    }
    let dual_bound = match record.get_item("dual_bound").ok()? {
        Some(val) if !val.is_none() => Some(extract_finite_json_number(&val)?),
        _ => None,
    };
    Some((optimum, chosen, dual_bound))
}

#[pyfunction]
fn algebra_store_key_hex(name: &str) -> String {
    store::derive_entry_key_hex(name)
}

#[pyfunction]
fn algebra_store_verify_verdict_bytes(py: Python<'_>, name: &str, raw: &[u8]) -> bool {
    let key = store::derive_entry_key(name);
    let Ok(payload) = store::decode_bounded_entry(&key, raw, store::MAX_VERDICT_BYTES) else {
        return false;
    };
    parse_verdict_payload_json(py, payload).is_some()
}

fn read_verdict_file_inner(
    py: Python<'_>,
    name: &str,
    path: &str,
) -> Result<Option<ParsedVerdict>, store::StoreError> {
    let key = store::derive_entry_key(name);
    let path_buf = PathBuf::from(path);
    let payload = match py.allow_threads(move || {
        let file = open_regular_nofollow(&path_buf)?;
        store::read_bounded_regular_framed_file(file, &key, store::MAX_VERDICT_BYTES)
    }) {
        Ok(bytes) => bytes,
        Err(store::StoreError::NotFound(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    match parse_verdict_payload_json(py, &payload) {
        Some(parsed) => Ok(Some(parsed)),
        None => Err(store::StoreError::Torn("malformed verdict payload".into())),
    }
}

#[pyfunction]
fn algebra_store_verify_verdict_file(py: Python<'_>, name: &str, path: &str) -> bool {
    matches!(read_verdict_file_inner(py, name, path), Ok(Some(_)))
}

#[pyfunction]
fn algebra_store_read_verdict_file(
    py: Python<'_>,
    name: &str,
    path: &str,
) -> PyResult<Option<ParsedVerdict>> {
    read_verdict_file_inner(py, name, path).map_err(store_err)
}

#[pyfunction]
fn algebra_store_write_verdict_file(
    py: Python<'_>,
    name: &str,
    path: &str,
    payload: &[u8],
) -> PyResult<bool> {
    let key = store::derive_entry_key(name);
    let path_buf = PathBuf::from(path);
    let owned = payload.to_vec();
    py.allow_threads(move || {
        write_bounded_nofollow_file(&path_buf, &key, &owned, store::MAX_VERDICT_BYTES)
    })
    .map_err(store_err)
}

// ---------------------------------------------------------------------------
// Native proof analyzer (`proofs.rs` replacing `dew.algebra._proofs`)
// ---------------------------------------------------------------------------

#[pyclass(name = "Apart", module = "_rime", frozen)]
#[derive(Clone, Copy)]
pub struct PyApart {
    pub inner: Apart,
}

#[pymethods]
impl PyApart {
    #[new]
    #[pyo3(signature = (
        floor=None,
        sign=0,
        number=false,
        finite=false,
        unit_norm=false,
        dyadic_scale=false,
        nonzero_floor=None,
    ))]
    fn new(
        floor: Option<i64>,
        sign: i8,
        number: bool,
        finite: bool,
        unit_norm: bool,
        dyadic_scale: bool,
        nonzero_floor: Option<i64>,
    ) -> PyResult<Self> {
        let sign = proofs::validate_sign(sign).map_err(val_err)?;
        Ok(Self {
            inner: Apart {
                floor,
                sign,
                number,
                finite,
                unit_norm,
                dyadic_scale,
                nonzero_floor,
            },
        })
    }

    #[getter]
    fn floor(&self) -> Option<i64> {
        self.inner.floor
    }
    #[getter]
    fn sign(&self) -> i8 {
        self.inner.sign
    }
    #[getter]
    fn number(&self) -> bool {
        self.inner.number
    }
    #[getter]
    fn finite(&self) -> bool {
        self.inner.finite
    }
    #[getter]
    fn unit_norm(&self) -> bool {
        self.inner.unit_norm
    }
    #[getter]
    fn dyadic_scale(&self) -> bool {
        self.inner.dyadic_scale
    }
    #[getter]
    fn nonzero_floor(&self) -> Option<i64> {
        self.inner.nonzero_floor
    }

    #[getter]
    fn above(&self) -> Option<i64> {
        self.inner.above()
    }

    #[getter]
    fn positive(&self) -> bool {
        self.inner.positive()
    }

    #[pyo3(signature = (**kwargs))]
    fn _replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut next = self.inner;
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                match name.as_str() {
                    "floor" => next.floor = v.extract()?,
                    "sign" => {
                        let s: i8 = v.extract()?;
                        next.sign = proofs::validate_sign(s).map_err(val_err)?;
                    }
                    "number" => next.number = v.extract()?,
                    "finite" => next.finite = v.extract()?,
                    "unit_norm" => next.unit_norm = v.extract()?,
                    "dyadic_scale" => next.dyadic_scale = v.extract()?,
                    "nonzero_floor" => next.nonzero_floor = v.extract()?,
                    other => {
                        return Err(val_err(format!("Apart._replace got unknown field {other:?}")));
                    }
                }
            }
        }
        Ok(Self { inner: next })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyApart>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "Apart(floor={:?}, sign={}, number={}, finite={}, unit_norm={}, dyadic_scale={}, nonzero_floor={:?})",
            self.inner.floor,
            self.inner.sign,
            self.inner.number,
            self.inner.finite,
            self.inner.unit_norm,
            self.inner.dyadic_scale,
            self.inner.nonzero_floor
        )
    }
}

#[pyclass(name = "NormTrack", module = "_rime")]
pub struct PyNormTrack {
    inner: NormTrack,
}

#[pymethods]
impl PyNormTrack {
    #[new]
    fn new() -> Self {
        Self {
            inner: NormTrack::default(),
        }
    }

    fn record_lossless_cast(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_lossless_cast(src, out).map_err(val_err)
    }

    fn record_square(
        &mut self,
        src: usize,
        out: usize,
        minexp: i64,
        src_finite: bool,
    ) -> PyResult<()> {
        self.inner
            .record_square(src, out, minexp, src_finite)
            .map_err(val_err)
    }

    fn record_reduce_sum(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: Vec<usize>,
        out_minexp: i64,
    ) -> PyResult<()> {
        self.inner
            .record_reduce_sum(src, out, in_rank, &axes, out_minexp)
            .map_err(val_err)
    }

    #[pyo3(signature = (src, out, in_shape, out_shape, broadcast_dims=None))]
    fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: Vec<i64>,
        out_shape: Vec<i64>,
        broadcast_dims: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner
            .propagate_layout(
                src,
                out,
                &in_shape,
                &out_shape,
                broadcast_dims.as_deref(),
            )
            .map_err(val_err)
    }

    fn record_add_or_max(
        &mut self,
        is_max: bool,
        cand: usize,
        other_apart: PyRef<'_, PyApart>,
        out: usize,
    ) -> PyResult<()> {
        self.inner
            .record_add_or_max(is_max, cand, other_apart.inner, out)
            .map_err(val_err)
    }

    fn record_root(&mut self, is_rsqrt: bool, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_root(is_rsqrt, src, out).map_err(val_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_unit_scale(
        &self,
        is_mul: bool,
        scaled: usize,
        scaled_shape: Vec<i64>,
        scaled_finite: bool,
        divisor: usize,
        out_shape: Vec<i64>,
        out_dtype: &str,
    ) -> PyResult<Option<(Magnitude, PyApart)>> {
        let dt = parse_dtype(out_dtype)?;
        Ok(self
            .inner
            .check_unit_scale(
                is_mul,
                scaled,
                &scaled_shape,
                scaled_finite,
                divisor,
                &out_shape,
                dt,
            )
            .map(|(m, a)| (m, PyApart { inner: a })))
    }

    fn child(&self, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.child(&pairs).map_err(val_err)?,
        })
    }
}

#[pyclass(name = "SoftmaxTrack", module = "_rime")]
pub struct PySoftmaxTrack {
    inner: SoftmaxTrack,
}

#[pymethods]
impl PySoftmaxTrack {
    #[new]
    fn new() -> Self {
        Self {
            inner: SoftmaxTrack::default(),
        }
    }

    fn mark_neg_inf(&mut self, var: usize) -> PyResult<()> {
        self.inner.mark_neg_inf(var).map_err(val_err)
    }

    fn is_neg_inf(&self, var: usize) -> bool {
        self.inner.is_neg_inf(var)
    }

    fn passthrough(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.passthrough(src, out).map_err(val_err)
    }

    fn record_reduce_max(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: Vec<usize>,
    ) -> PyResult<()> {
        self.inner
            .record_reduce_max(src, out, in_rank, &axes)
            .map_err(val_err)
    }

    fn record_max_with_neg_inf(&mut self, cand: usize, out: usize) -> PyResult<()> {
        self.inner
            .record_max_with_neg_inf(cand, out)
            .map_err(val_err)
    }

    #[pyo3(signature = (src, out, in_shape, out_shape, broadcast_dims=None))]
    fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: Vec<i64>,
        out_shape: Vec<i64>,
        broadcast_dims: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner
            .propagate_layout(
                src,
                out,
                &in_shape,
                &out_shape,
                broadcast_dims.as_deref(),
            )
            .map_err(val_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_sub(
        &mut self,
        left: usize,
        left_shape: Vec<i64>,
        right: usize,
        out: usize,
        out_shape: Vec<i64>,
        out_dtype: &str,
        bound: Option<Magnitude>,
        proved: PyRef<'_, PyApart>,
    ) -> PyResult<(Option<Magnitude>, PyApart)> {
        let dt = parse_dtype(out_dtype)?;
        let (b, a) = self
            .inner
            .step_sub(
                left,
                &left_shape,
                right,
                out,
                &out_shape,
                dt,
                bound,
                proved.inner,
            )
            .map_err(val_err)?;
        Ok((b, PyApart { inner: a }))
    }

    fn record_exp(&mut self, src: usize, out: usize) -> PyResult<()> {
        self.inner.record_exp(src, out).map_err(val_err)
    }

    fn step_reduce_sum(
        &self,
        src: usize,
        axes: Vec<usize>,
        out_dtype: &str,
        bound: Option<Magnitude>,
        proved: PyRef<'_, PyApart>,
    ) -> PyResult<(Option<Magnitude>, PyApart)> {
        let dt = parse_dtype(out_dtype)?;
        let (b, a) = self
            .inner
            .step_reduce_sum(src, &axes, dt, bound, proved.inner);
        Ok((b, PyApart { inner: a }))
    }

    fn child(&self, pairs: Vec<(usize, usize)>) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.child(&pairs).map_err(val_err)?,
        })
    }
}

#[pyfunction]
fn algebra_log2_ceil(value: f64) -> PyResult<Magnitude> {
    proofs::log2_ceil_checked(value).map_err(val_err)
}

#[pyfunction]
fn algebra_floor_log2(value: f64) -> PyResult<i64> {
    proofs::floor_log2_checked(value).map_err(val_err)
}

#[pyfunction]
fn algebra_count_log2_ceil(n: u64) -> i64 {
    proofs::count_log2_ceil(n)
}

#[pyfunction]
fn algebra_within(bound: Option<Magnitude>, dtype: &str) -> PyResult<bool> {
    let dt = parse_dtype(dtype)?;
    Ok(proofs::within(bound, &dt))
}

#[pyfunction]
#[pyo3(signature = (apart, dtype=None))]
fn algebra_held_apart(apart: PyRef<'_, PyApart>, dtype: Option<&str>) -> PyResult<PyApart> {
    let dt = parse_opt_dtype(dtype)?;
    Ok(PyApart {
        inner: proofs::held_apart(apart.inner, dt),
    })
}

#[pyfunction]
fn algebra_declared_interval_apart(low: f64, high: f64) -> PyApart {
    PyApart {
        inner: proofs::declared_interval_apart(low, high),
    }
}

#[pyfunction]
fn algebra_constant_float_apart(values: Vec<f64>, is_scalar_f32: bool) -> PyApart {
    PyApart {
        inner: proofs::constant_float_apart(&values, is_scalar_f32),
    }
}

#[pyfunction]
fn algebra_side_matches(
    held: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
    side: i8,
) -> bool {
    proofs::side_matches(held.inner, bound, side)
}

#[pyfunction]
fn algebra_shared_sign(
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
) -> PyResult<i8> {
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    proofs::shared_sign_checked(&ops, &bounds).map_err(val_err)
}

#[pyfunction]
fn algebra_keeps_sign(given: &str, made: &str) -> PyResult<bool> {
    let g = parse_dtype(given)?;
    let m = parse_dtype(made)?;
    Ok(proofs::keeps_sign(&g, &m))
}

#[pyfunction]
fn algebra_lossless_float_cast(given: &str, made: &str) -> PyResult<bool> {
    let g = parse_dtype(given)?;
    let m = parse_dtype(made)?;
    Ok(g.lossless_float_in(&m))
}

#[pyfunction]
fn algebra_extremes(
    name: &str,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
) -> PyResult<PyApart> {
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let inner = proofs::extremes_checked(name, &ops, &bounds).map_err(val_err)?;
    Ok(PyApart { inner })
}

#[pyfunction]
fn algebra_transcendental_apart(
    name: &str,
    first: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
) -> PyApart {
    PyApart {
        inner: proofs::transcendental_apart(name, first.inner, bound),
    }
}

#[pyfunction]
fn algebra_power_apart(
    power: i64,
    operand: PyRef<'_, PyApart>,
    bound: Option<Magnitude>,
    dtype: &str,
) -> PyResult<PyApart> {
    let dt = parse_dtype(dtype)?;
    Ok(PyApart {
        inner: proofs::power_apart(power, operand.inner, bound, &dt),
    })
}

#[pyfunction]
#[pyo3(signature = (name, operands, apart, dtype, int_power=None))]
fn algebra_apart_bound(
    name: &str,
    operands: Vec<Option<Magnitude>>,
    apart: Vec<PyRef<'_, PyApart>>,
    dtype: &str,
    int_power: Option<i64>,
) -> PyResult<Option<Magnitude>> {
    let dt = parse_dtype(dtype)?;
    let ops: Vec<Apart> = apart.iter().map(|a| a.inner).collect();
    proofs::apart_bound_checked(name, &operands, &ops, &dt, int_power).map_err(val_err)
}

#[pyfunction]
#[pyo3(signature = (operands, bounds, dtype=None, keep_unit=false))]
fn algebra_concat_facts(
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    dtype: Option<&str>,
    keep_unit: bool,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    if operands.len() != bounds.len() {
        return Err(val_err("operands and bounds must have the same length"));
    }
    let dt = parse_opt_dtype(dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::concat_facts(&ops, &bounds, dt, keep_unit);
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
fn algebra_reshape_kept(
    kept: Vec<Option<usize>>,
    in_shape: Vec<i64>,
    out_shape: Vec<i64>,
) -> PyResult<Option<Vec<Option<usize>>>> {
    proofs::reshape_kept_checked(&kept, &in_shape, &out_shape).map_err(val_err)
}

#[pyfunction]
fn algebra_broadcast_kept(
    kept: Vec<Option<usize>>,
    in_shape: Vec<i64>,
    out_shape: Vec<i64>,
    dims: Vec<usize>,
) -> PyResult<Vec<Option<usize>>> {
    proofs::broadcast_kept_checked(&kept, &in_shape, &out_shape, &dims).map_err(val_err)
}

#[pyfunction]
fn algebra_aligned_unit_axes(kept: Vec<Option<usize>>, rank: usize) -> bool {
    proofs::aligned_unit_axes(&kept, rank)
}

#[pyfunction]
#[pyo3(signature = (
    name,
    out_dtype,
    operands,
    bounds,
    src_dtype=None,
    any_complex_input=false,
    reduced_count=None,
    int_power=None,
    dot_contracted_len=None,
    dot_slack=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_transfer_equation_proof(
    name: &str,
    out_dtype: &str,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    src_dtype: Option<&str>,
    any_complex_input: bool,
    reduced_count: Option<u64>,
    int_power: Option<i64>,
    dot_contracted_len: Option<u64>,
    dot_slack: Option<i64>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let out_dt = parse_dtype(out_dtype)?;
    let src_dt = parse_opt_dtype(src_dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::transfer_equation_proof(
        name,
        out_dt,
        src_dt,
        any_complex_input,
        &ops,
        &bounds,
        reduced_count,
        int_power,
        dot_contracted_len,
        dot_slack,
    )
    .map_err(val_err)?;
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
#[pyo3(signature = (
    op_tag,
    bound,
    proved,
    out_dtype=None,
    src_apart=None,
    select_false_apart=None,
    nan_guard=None,
    src_is_logistic=false,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_refine_equation_proof(
    op_tag: u8,
    bound: Option<Magnitude>,
    proved: PyRef<'_, PyApart>,
    out_dtype: Option<&str>,
    src_apart: Option<PyRef<'_, PyApart>>,
    select_false_apart: Option<PyRef<'_, PyApart>>,
    nan_guard: Option<(
        PyRef<'_, PyApart>,
        Option<Magnitude>,
        PyRef<'_, PyApart>,
        Option<Magnitude>,
        bool,
    )>,
    src_is_logistic: bool,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let op = proofs::RefineProofOp::from_tag(op_tag).map_err(val_err)?;
    let out_dt = parse_opt_dtype(out_dtype)?;
    let ng = nan_guard.map(
        |(left_a, left_b, right_a, right_b, true_matches)| NanGuardContext {
            left_apart: left_a.inner,
            left_bound: left_b,
            right_apart: right_a.inner,
            right_bound: right_b,
            true_matches_sub_operand_or_sum: true_matches,
        },
    );
    let (b, a) = proofs::refine_equation_proof(
        op,
        out_dt,
        src_apart.map(|a| a.inner),
        select_false_apart.map(|a| a.inner),
        bound,
        proved.inner,
        ng,
        src_is_logistic,
    );
    Ok((b, PyApart { inner: a }))
}

#[pyfunction]
#[pyo3(signature = (op_tag, out_dtype, out_rank, operands, bounds, concat_dim=None))]
fn algebra_transfer_nonlang_proof(
    op_tag: u8,
    out_dtype: Option<&str>,
    out_rank: usize,
    operands: Vec<PyRef<'_, PyApart>>,
    bounds: Vec<Option<Magnitude>>,
    concat_dim: Option<usize>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let op = proofs::NonLangProofOp::from_tag(op_tag).map_err(val_err)?;
    let dt = parse_opt_dtype(out_dtype)?;
    let ops: Vec<Apart> = operands.iter().map(|a| a.inner).collect();
    let (b, a) = proofs::transfer_nonlang_proof(op, dt, out_rank, concat_dim, &ops, &bounds)
        .map_err(val_err)?;
    Ok((b, PyApart { inner: a }))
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

#[pyfunction]
fn algebra_merge_proven(
    out_dtype: &str,
    local_bound: Option<Magnitude>,
    local_apart: PyRef<'_, PyApart>,
    ext_bound: Option<Magnitude>,
    ext_raw_apart: PyRef<'_, PyApart>,
) -> PyResult<(Option<Magnitude>, PyApart)> {
    let out_dt = parse_dtype(out_dtype)?;
    let (b, a) = proofs::merge_proven(
        out_dt,
        local_bound,
        local_apart.inner,
        ext_bound,
        ext_raw_apart.inner,
    );
    Ok((b, PyApart { inner: a }))
}

pub fn register_algebra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ALGEBRA_NOTHING", proofs::NOTHING)?;
    m.add("ALGEBRA_UNIT", proofs::UNIT)?;
    m.add("ALGEBRA_NOWHERE", PyApart { inner: proofs::NOWHERE })?;
    m.add("ALGEBRA_WHOLE", PyApart { inner: proofs::WHOLE })?;
    m.add("ALGEBRA_STORE_FORMAT_VERSION", store::STORE_FORMAT_VERSION)?;
    m.add("ALGEBRA_VERDICT_FORMAT", store::VERDICT_FORMAT_VERSION)?;
    m.add("ALGEBRA_MAX_VERDICT_BYTES", store::MAX_VERDICT_BYTES)?;

    m.add(
        "GreedyDearerError",
        m.py().get_type::<GreedyDearerError>(),
    )?;
    m.add("StoreTornError", m.py().get_type::<StoreTornError>())?;
    m.add_class::<PyApart>()?;
    m.add_class::<PyNormTrack>()?;
    m.add_class::<PySoftmaxTrack>()?;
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
    m.add_function(wrap_pyfunction!(algebra_store_key_hex, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_encode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_decode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_write_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_from_dirs, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_verify_verdict_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_verify_verdict_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_verdict_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_write_verdict_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_log2_ceil, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_floor_log2, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_count_log2_ceil, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_within, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_held_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_declared_interval_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_constant_float_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_side_matches, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_shared_sign, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_keeps_sign, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_lossless_float_cast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_extremes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transcendental_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_power_apart, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_apart_bound, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_concat_facts, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_reshape_kept, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_broadcast_kept, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_aligned_unit_axes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transfer_equation_proof, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_transfer_nonlang_proof, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_refine_equation_proof, m)?)?;
    m.add("NONLANG_OP_SLICE", proofs::NonLangProofOp::Slice as u8)?;
    m.add(
        "NONLANG_OP_DYNAMIC_SLICE",
        proofs::NonLangProofOp::DynamicSlice as u8,
    )?;
    m.add(
        "NONLANG_OP_STOP_GRADIENT",
        proofs::NonLangProofOp::StopGradient as u8,
    )?;
    m.add(
        "NONLANG_OP_CONCATENATE",
        proofs::NonLangProofOp::Concatenate as u8,
    )?;
    m.add("REFINE_OP_OTHER", proofs::RefineProofOp::Other as u8)?;
    m.add(
        "REFINE_OP_CONVERT",
        proofs::RefineProofOp::ConvertElementType as u8,
    )?;
    m.add("REFINE_OP_SELECT_N", proofs::RefineProofOp::SelectN as u8)?;
    m.add("REFINE_OP_LOG", proofs::RefineProofOp::Log as u8)?;
    m.add_function(wrap_pyfunction!(algebra_merge_proven, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_axis_moves, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_lag_cancels, m)?)?;
    Ok(())
}
