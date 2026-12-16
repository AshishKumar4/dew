//! Single-source-of-truth SMT-LIB2 equivalence certificate generator & audit for `rime-algebra`.
//!
//! Consumes the exact same `RulesetSpec` / `RuleFamilySpec` / `RuleSpec` AST (`crate::ast`) that
//! emits egglog rules and accounts for **100% of every `Action::Union` across all rulesets**:
//! - Real-arithmetic equivalences whose domain preconditions (including nonzero divisors) are
//!   discharged strictly by the rule's own `when` / `facts` and whose lowered `lhs_smt != rhs_smt`
//!   become standalone `QF_NRA` SMT-LIB2 refutation obligations (`(check-sat)` -> `unsat`).
//! - Every remaining `Action::Union` is explicitly classified in `SmtAuditReport.classified_non_smt`
//!   with its exact `NonSmtReason` (zero silently dropped actions, zero reflexivity `E = E`
//!   tautologies, zero unbacked divisor guards invented outside the rule's preconditions).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleSpec, RulesetSpec};
use crate::derive_rules;
use crate::rules::{self, bound_as};
use crate::scan_rules::{self, ChunkSpec};

/// Explicit classification for any `Action::Union` that is NOT lowered into a `QF_NRA` obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonSmtReason {
    /// Lowering through `bound_as` erases codegen markers (e.g. FMA `mul_contracted`/`add_contracted`)
    /// so both sides denote the syntactically identical real expression (`E = E`). Verified against
    /// lowering/evaluator semantics, never counted as an SMT refutation obligation.
    MarkerErasureIdentity,
    /// Rule contains real division whose denominator is NOT proven nonzero by the rule's own
    /// `when` / `facts` (e.g. IEEE-754 float identities covering `±0.0`/`±inf`/`NaN`). Never given
    /// an unbacked `(not (= denom 0.0))` guard; certified on IEEE-754 floats by rule soundness tests.
    UnprovenDivisorDomain,
    /// Rule operates on structural/tensor constructors (`TermDot`, `TermReduce`, `TermShaped`,
    /// `TermConvert`, `TermSelect`, `TermClamp`, etc.) outside scalar `QF_NRA`.
    StructuralOrTensorTerm,
    /// Rule uses transcendental or non-`QF_NRA` scalar operators (`exp`, `log`, `sqrt`, `rsqrt`,
    /// `tanh`, `erf`, `integer_pow`, `max`, `min`, etc.).
    NonAlgebraicOrTranscendentalOp,
    /// Rule uses a symbolic operator variable or unsupported literal form.
    SymbolicOperatorOrLiteral,
}

impl NonSmtReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MarkerErasureIdentity => "marker_erasure_identity",
            Self::UnprovenDivisorDomain => "unproven_divisor_domain",
            Self::StructuralOrTensorTerm => "structural_or_tensor_term",
            Self::NonAlgebraicOrTranscendentalOp => "non_algebraic_or_transcendental_op",
            Self::SymbolicOperatorOrLiteral => "symbolic_operator_or_literal",
        }
    }
}

/// One generated non-reflexive SMT-LIB2 proof obligation whose preconditions come strictly from
/// the rule's own `when` / `facts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtObligation {
    pub ruleset: String,
    pub family: String,
    pub rule_index: usize,
    pub action_index: usize,
    pub lhs_smt: String,
    pub rhs_smt: String,
    pub discharged_facts: Vec<String>,
    pub smtlib2: String,
}

/// One accounted non-SMT union action in `SmtAuditReport`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonSmtAuditEntry {
    pub ruleset: String,
    pub family: String,
    pub rule_index: usize,
    pub action_index: usize,
    pub reason: NonSmtReason,
    pub detail: String,
}

/// Complete audit accounting for 100% of every rule and `Action::Union` in a set of rulesets.
/// Invariant: `obligations.len() + classified_non_smt.len() == total_union_actions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtAuditReport {
    pub rulesets_audited: Vec<String>,
    pub total_rules: usize,
    pub total_fact_only_rules: usize,
    pub total_union_actions: usize,
    pub obligations: Vec<SmtObligation>,
    pub classified_non_smt: Vec<NonSmtAuditEntry>,
}

/// Exhaustively enumerates all 104 legal structural flag combinations of `ChunkSpec` passing
/// `scan_rules::chunk_rulesets` (`corrects`, `scalar`, `values_read`, `apart ∈ {0, 1, 2}`, `across`,
/// `before`, `erased`, `readout_stride ∈ {1, 4}` at representative sizes `tokens=keys=values=64`).
///
/// Including `apart = 2` covers the grouped-apart `ChunkGram(..., 2, ...)` third shape rule emitted
/// when `apart > 1` (`scan_rules::chunk_rulesets`). The remaining 280 of the 384 structural
/// combinations violate `scan_rules::chunk_rulesets` preconditions (`readout_stride > 1` beside
/// `values_read`/`across`/`apart != 0`, `values_read` beside `apart != 0`, or `across` beside
/// `corrects`/`values_read`).
pub fn legal_chunk_audit_specs() -> Vec<(String, String, ChunkSpec)> {
    let mut out = Vec::with_capacity(104);
    for corrects in [false, true] {
        for scalar in [false, true] {
            for values_read in [false, true] {
                for apart in [0i64, 1i64, 2i64] {
                    for across in [false, true] {
                        for before in [false, true] {
                            for erased in [false, true] {
                                for readout_stride in [1i64, 4i64] {
                                    if readout_stride > 1 && (values_read || across || apart != 0) {
                                        continue;
                                    }
                                    if values_read && apart != 0 {
                                        continue;
                                    }
                                    if across && (corrects || values_read) {
                                        continue;
                                    }
                                    let tag = format!(
                                        "[c={},s={},vr={},ap={},ac={},bf={},er={},st={}]",
                                        u8::from(corrects),
                                        u8::from(scalar),
                                        u8::from(values_read),
                                        apart,
                                        u8::from(across),
                                        u8::from(before),
                                        u8::from(erased),
                                        readout_stride
                                    );
                                    out.push((
                                        format!("a scan's chunk {tag}"),
                                        format!("chunk shapes {tag}"),
                                        ChunkSpec {
                                            corrects,
                                            scalar,
                                            values_read,
                                            apart,
                                            across,
                                            before,
                                            erased,
                                            tokens: 64,
                                            keys: 64,
                                            values: 64,
                                            readout_stride,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Collects EVERY built-in compiler ruleset across `rules`, `carry`, `derive_rules` (including
/// moments), and `scan_rules` (token + ALL 104 legal structural flag combinations of `ChunkSpec`
/// including grouped-apart `apart = 2`, 232 labeled rulesets total). Fails hard on any construction
/// error instead of silently dropping rulesets via `if let Ok`.
pub fn all_compiler_rulesets_labeled() -> Result<Vec<(String, RulesetSpec)>, &'static str> {
    let mut all: Vec<(String, RulesetSpec)> = Vec::with_capacity(232);
    let mut push_named = |rs: RulesetSpec| {
        let label = rs.name.to_string();
        all.push((label, rs));
    };
    push_named(rules::facts_ruleset());
    for rs in rules::sourced_rulesets() {
        push_named(rs);
    }
    let (carrying, carried) = rules::carry_rulesets();
    push_named(carrying);
    push_named(carried);

    push_named(derive_rules::walking_ruleset(true));
    push_named(derive_rules::walking_ruleset(false));
    push_named(derive_rules::derived_shapes_ruleset());
    let (plain, floored) = derive_rules::plain_and_floored_rulesets();
    push_named(plain);
    push_named(floored);
    push_named(derive_rules::decoupled_ruleset(true));
    push_named(derive_rules::decoupled_ruleset(false));
    let (m1, m2, m3) = derive_rules::moment_rulesets();
    push_named(m1);
    push_named(m2);
    push_named(m3);

    push_named(scan_rules::token_affine_ruleset(true));
    push_named(scan_rules::token_affine_ruleset(false));
    push_named(scan_rules::chunk_stateful_ruleset());
    for (id_label, sh_label, spec) in legal_chunk_audit_specs() {
        let (c_id, c_sh) = scan_rules::chunk_rulesets(spec)?;
        all.push((id_label, c_id));
        all.push((sh_label, c_sh));
    }
    Ok(all)
}

/// Collects all built-in compiler `RulesetSpec`s across `rules`, `carry`, `derive_rules`, and
/// `scan_rules` (including all 104 legal structural `ChunkSpec` flag combinations with `apart = 2`).
pub fn all_compiler_rulesets() -> Result<Vec<RulesetSpec>, &'static str> {
    Ok(all_compiler_rulesets_labeled()?
        .into_iter()
        .map(|(_, rs)| rs)
        .collect())
}

/// Outcome of attempting to lower a single equivalence into `QF_NRA` SMT-LIB2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtLowering {
    Obligation(SmtObligation),
    NonSmt(NonSmtReason, &'static str),
}

fn collect_real_vars(
    expr: &Expr,
    vars: &mut BTreeSet<String>,
) -> Result<(), (NonSmtReason, &'static str)> {
    match expr {
        Expr::Var(name) => {
            vars.insert(name.clone());
            Ok(())
        }
        Expr::Int(_) | Expr::Float(_) => Ok(()),
        Expr::Str(_) => Err((NonSmtReason::SymbolicOperatorOrLiteral, "bare string literal")),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                if args.len() != 4 {
                    return Err((
                        NonSmtReason::StructuralOrTensorTerm,
                        "unexpected TermBinary arity",
                    ));
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err((
                        NonSmtReason::SymbolicOperatorOrLiteral,
                        "symbolic binary op",
                    ));
                };
                match bound_as(op_name.as_str()) {
                    "add" | "sub" | "mul" | "div" => {
                        collect_real_vars(&args[0], vars)?;
                        collect_real_vars(&args[2], vars)
                    }
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "non-algebraic binary op",
                    )),
                }
            }
            "TermUnary" => {
                if args.len() != 3 {
                    return Err((
                        NonSmtReason::StructuralOrTensorTerm,
                        "unexpected TermUnary arity",
                    ));
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err((NonSmtReason::SymbolicOperatorOrLiteral, "symbolic unary op"));
                };
                match op_name.as_str() {
                    "neg" | "abs" | "square" => collect_real_vars(&args[0], vars),
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "transcendental or non-QF_NRA unary op",
                    )),
                }
            }
            _ => Err((
                NonSmtReason::StructuralOrTensorTerm,
                "structural or tensor term constructor",
            )),
        },
    }
}

/// Derives real-arithmetic assumptions AND proven-nonzero variables STRICTLY from the rule's own
/// `when` / `facts` clauses (never inventing unbacked assumptions).
fn extract_discharged_facts(
    facts: &[Fact],
    vars: &BTreeSet<String>,
) -> (Vec<String>, BTreeSet<String>) {
    let mut guards = Vec::new();
    let mut proven_nonzero = BTreeSet::new();
    let mut floor_var_to_term: BTreeMap<String, String> = BTreeMap::new();

    // Pass 1: record `(= floor (log2_floor v))` bindings — existence of `log2_floor(v)` in Dew's
    // proof system means `|v| >= 2^floor > 0`, which directly discharges `(not (= v 0.0))`.
    for fact in facts {
        if let Fact::Eq(lhs, rhs) = fact {
            let pair = match (lhs, rhs) {
                (Expr::Var(fv), Expr::Call { op, args })
                    if op == "log2_floor" && args.len() == 1 =>
                {
                    if let Expr::Var(tv) = &args[0] {
                        Some((fv, tv))
                    } else {
                        None
                    }
                }
                (Expr::Call { op, args }, Expr::Var(fv))
                    if op == "log2_floor" && args.len() == 1 =>
                {
                    if let Expr::Var(tv) = &args[0] {
                        Some((fv, tv))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((fv, tv)) = pair
                && vars.contains(tv)
            {
                floor_var_to_term.insert(fv.clone(), tv.clone());
                proven_nonzero.insert(tv.clone());
                guards.push(format!("(not (= {tv} 0.0))"));
            }
        }
    }

    // Pass 2: record `(<= 0 floor)` bounds -> `|v| >= 2^0 = 1.0`, distinguishing `reuse`
    // dividend guards faithfully in SMT-LIB2.
    for fact in facts {
        if let Fact::Expr(Expr::Call { op, args }) = fact
            && op == "<="
            && args.len() == 2
            && matches!(args[0], Expr::Int(0))
            && let Expr::Var(fv) = &args[1]
            && let Some(tv) = floor_var_to_term.get(fv)
        {
            guards.push(format!("(or (>= {tv} 1.0) (<= {tv} (- 1.0)))"));
        }
    }

    // Pass 3: unary algebraic facts on real variables.
    for fact in facts {
        if let Fact::Expr(Expr::Call { op, args }) = fact
            && args.len() == 1
            && let Expr::Var(v) = &args[0]
            && vars.contains(v)
        {
            match op.as_str() {
                "positive" | "positive_scale" | "normal_scale" => {
                    proven_nonzero.insert(v.clone());
                    guards.push(format!("(> {v} 0.0)"));
                }
                "nonnegative" => guards.push(format!("(>= {v} 0.0)")),
                "unit" | "is_one" => {
                    proven_nonzero.insert(v.clone());
                    guards.push(format!("(= {v} 1.0)"));
                }
                "zero" | "is_zero" => guards.push(format!("(= {v} 0.0)")),
                _ => {}
            }
        }
    }

    guards.sort();
    guards.dedup();
    (guards, proven_nonzero)
}

/// Returns `true` ONLY when `expr` is proven nonzero strictly from `proven_nonzero` and nonzero
/// numeric literals.
fn expr_proven_nonzero(expr: &Expr, proven_nonzero: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Var(v) => proven_nonzero.contains(v),
        Expr::Int(k) => *k != 0,
        Expr::Float(f) => f.is_finite() && *f != 0.0,
        Expr::Str(_) => false,
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" if args.len() == 4 => {
                if let Expr::Str(op_name) = &args[1]
                    && bound_as(op_name.as_str()) == "mul"
                {
                    expr_proven_nonzero(&args[0], proven_nonzero)
                        && expr_proven_nonzero(&args[2], proven_nonzero)
                } else {
                    false
                }
            }
            "TermUnary" if args.len() == 3 => {
                if let Expr::Str(op_name) = &args[1]
                    && matches!(op_name.as_str(), "neg" | "abs" | "square")
                {
                    expr_proven_nonzero(&args[0], proven_nonzero)
                } else {
                    false
                }
            }
            _ => false,
        },
    }
}

fn emit_real_expr(
    expr: &Expr,
    proven_nonzero: &BTreeSet<String>,
    out: &mut String,
) -> Result<(), (NonSmtReason, &'static str)> {
    match expr {
        Expr::Var(name) => {
            out.push_str(name);
            Ok(())
        }
        Expr::Int(v) => {
            if *v < 0 {
                let _ = write!(out, "(- {}.0)", v.unsigned_abs());
            } else {
                let _ = write!(out, "{v}.0");
            }
            Ok(())
        }
        Expr::Float(v) => {
            if !v.is_finite() {
                return Err((
                    NonSmtReason::SymbolicOperatorOrLiteral,
                    "non-finite float literal",
                ));
            }
            let mag = v.abs();
            let text = format!("{mag}");
            if text.contains('e') || text.contains('E') {
                return Err((
                    NonSmtReason::SymbolicOperatorOrLiteral,
                    "scientific-notation float literal",
                ));
            }
            let dec = if text.contains('.') {
                text
            } else {
                format!("{text}.0")
            };
            if v.is_sign_negative() && mag != 0.0 {
                let _ = write!(out, "(- {dec})");
            } else {
                out.push_str(&dec);
            }
            Ok(())
        }
        Expr::Str(_) => Err((NonSmtReason::SymbolicOperatorOrLiteral, "bare string literal")),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err((
                        NonSmtReason::SymbolicOperatorOrLiteral,
                        "symbolic binary op",
                    ));
                };
                let canon = bound_as(op_name.as_str());
                let smt_op = match canon {
                    "add" => "+",
                    "sub" => "-",
                    "mul" => "*",
                    "div" => {
                        if !expr_proven_nonzero(&args[2], proven_nonzero) {
                            return Err((
                                NonSmtReason::UnprovenDivisorDomain,
                                "divisor not proven nonzero by rule preconditions",
                            ));
                        }
                        "/"
                    }
                    _ => {
                        return Err((
                            NonSmtReason::NonAlgebraicOrTranscendentalOp,
                            "non-algebraic binary op",
                        ));
                    }
                };
                out.push('(');
                out.push_str(smt_op);
                out.push(' ');
                emit_real_expr(&args[0], proven_nonzero, out)?;
                out.push(' ');
                emit_real_expr(&args[2], proven_nonzero, out)?;
                out.push(')');
                Ok(())
            }
            "TermUnary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err((NonSmtReason::SymbolicOperatorOrLiteral, "symbolic unary op"));
                };
                match op_name.as_str() {
                    "neg" => {
                        out.push_str("(- ");
                        emit_real_expr(&args[0], proven_nonzero, out)?;
                        out.push(')');
                        Ok(())
                    }
                    "abs" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], proven_nonzero, &mut inner)?;
                        let _ = write!(out, "(ite (>= {inner} 0.0) {inner} (- {inner}))");
                        Ok(())
                    }
                    "square" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], proven_nonzero, &mut inner)?;
                        let _ = write!(out, "(* {inner} {inner})");
                        Ok(())
                    }
                    _ => Err((
                        NonSmtReason::NonAlgebraicOrTranscendentalOp,
                        "transcendental or non-QF_NRA unary op",
                    )),
                }
            }
            _ => Err((
                NonSmtReason::StructuralOrTensorTerm,
                "structural or tensor term constructor",
            )),
        },
    }
}

/// Substitutes `Fact::Eq(Var(v), expr)` bindings (e.g. `eq(t).to(TermBinary(...))`) up to
/// a bounded depth so `RuleSpec::Rule` equivalences expand to their algebraic term trees.
fn expand_term_bindings(expr: &Expr, bindings: &BTreeMap<String, &Expr>, depth: usize) -> Expr {
    if depth == 0 {
        return expr.clone();
    }
    match expr {
        Expr::Var(name) => {
            if let Some(&bound) = bindings.get(name) {
                expand_term_bindings(bound, bindings, depth - 1)
            } else {
                expr.clone()
            }
        }
        Expr::Call { op, args } => Expr::Call {
            op: op.clone(),
            args: args
                .iter()
                .map(|a| expand_term_bindings(a, bindings, depth - 1))
                .collect(),
        },
        _ => expr.clone(),
    }
}

fn is_term_call(expr: &Expr) -> bool {
    matches!(expr, Expr::Call { op, .. } if op.starts_with("Term"))
}

fn extract_equivalences(rule: &RuleSpec) -> Vec<(usize, Expr, Expr, &[Fact])> {
    match rule {
        RuleSpec::Rewrite { lhs, rhs, when } | RuleSpec::BiRewrite { lhs, rhs, when } => {
            vec![(0, lhs.clone(), rhs.clone(), when.as_slice())]
        }
        RuleSpec::Rule { facts, actions } => {
            let mut bindings: BTreeMap<String, &Expr> = BTreeMap::new();
            for fact in facts {
                if let Fact::Eq(a, b) = fact {
                    if let Expr::Var(v) = a
                        && is_term_call(b)
                    {
                        bindings.entry(v.clone()).or_insert(b);
                    } else if let Expr::Var(v) = b
                        && is_term_call(a)
                    {
                        bindings.entry(v.clone()).or_insert(a);
                    }
                }
            }
            actions
                .iter()
                .enumerate()
                .filter_map(|(act_idx, act)| match act {
                    Action::Union(raw_lhs, raw_rhs) => Some((
                        act_idx,
                        expand_term_bindings(raw_lhs, &bindings, 8),
                        expand_term_bindings(raw_rhs, &bindings, 8),
                        facts.as_slice(),
                    )),
                    _ => None,
                })
                .collect()
        }
    }
}

fn lower_equivalence_to_smt(
    ruleset: &str,
    family: &str,
    rule_index: usize,
    action_index: usize,
    lhs: &Expr,
    rhs: &Expr,
    facts: &[Fact],
) -> SmtLowering {
    let mut vars = BTreeSet::new();
    if let Err((reason, detail)) = collect_real_vars(lhs, &mut vars) {
        return SmtLowering::NonSmt(reason, detail);
    }
    if let Err((reason, detail)) = collect_real_vars(rhs, &mut vars) {
        return SmtLowering::NonSmt(reason, detail);
    }

    let (discharged_facts, proven_nonzero) = extract_discharged_facts(facts, &vars);

    let mut lhs_smt = String::new();
    let mut rhs_smt = String::new();
    if let Err((reason, detail)) = emit_real_expr(lhs, &proven_nonzero, &mut lhs_smt) {
        return SmtLowering::NonSmt(reason, detail);
    }
    if let Err((reason, detail)) = emit_real_expr(rhs, &proven_nonzero, &mut rhs_smt) {
        return SmtLowering::NonSmt(reason, detail);
    }

    // Never emit a vacuous syntactic reflexivity obligation `(assert (not (= E E)))`.
    if lhs_smt == rhs_smt {
        return SmtLowering::NonSmt(
            NonSmtReason::MarkerErasureIdentity,
            "identical real expression after marker erasure",
        );
    }

    let mut smt = String::new();
    let _ = writeln!(smt, "; Rule: {ruleset}::{family}[{rule_index}]#{action_index}");
    let _ = writeln!(smt, "(set-logic QF_NRA)");
    for v in &vars {
        let _ = writeln!(smt, "(declare-const {v} Real)");
    }
    for g in &discharged_facts {
        let _ = writeln!(smt, "(assert {g})");
    }
    let _ = writeln!(smt, "(assert (not (= {lhs_smt} {rhs_smt})))");
    let _ = writeln!(smt, "(check-sat)");

    SmtLowering::Obligation(SmtObligation {
        ruleset: ruleset.to_string(),
        family: family.to_string(),
        rule_index,
        action_index,
        lhs_smt,
        rhs_smt,
        discharged_facts,
        smtlib2: smt,
    })
}

fn audit_family_rules(
    rs_name: &str,
    fam_name: &str,
    rules: &[RuleSpec],
    total_rules: &mut usize,
    total_fact_only_rules: &mut usize,
    total_union_actions: &mut usize,
    obligations: &mut Vec<SmtObligation>,
    classified_non_smt: &mut Vec<NonSmtAuditEntry>,
) {
    for (idx, rule) in rules.iter().enumerate() {
        *total_rules += 1;
        let eqs = extract_equivalences(rule);
        if eqs.is_empty() {
            *total_fact_only_rules += 1;
            continue;
        }
        for (act_idx, lhs, rhs, facts) in eqs {
            *total_union_actions += 1;
            match lower_equivalence_to_smt(rs_name, fam_name, idx, act_idx, &lhs, &rhs, facts) {
                SmtLowering::Obligation(ob) => obligations.push(ob),
                SmtLowering::NonSmt(reason, detail) => {
                    classified_non_smt.push(NonSmtAuditEntry {
                        ruleset: rs_name.to_string(),
                        family: fam_name.to_string(),
                        rule_index: idx,
                        action_index: act_idx,
                        reason,
                        detail: detail.to_string(),
                    });
                }
            }
        }
    }
}

/// Audits 100% of every rule and `Action::Union` across labeled `(label, RulesetSpec)` entries
/// with zero silently dropped actions, zero reflexivity tautologies, and zero unbacked divisor guards.
pub fn audit_rulesets_labeled(rulesets: &[(String, RulesetSpec)]) -> SmtAuditReport {
    let mut rulesets_audited = Vec::with_capacity(rulesets.len());
    let mut total_rules = 0usize;
    let mut total_fact_only_rules = 0usize;
    let mut total_union_actions = 0usize;
    let mut obligations = Vec::new();
    let mut classified_non_smt = Vec::new();

    for (label, rs) in rulesets {
        rulesets_audited.push(label.clone());
        for fam in &rs.families {
            audit_family_rules(
                label.as_str(),
                fam.name,
                &fam.rules,
                &mut total_rules,
                &mut total_fact_only_rules,
                &mut total_union_actions,
                &mut obligations,
                &mut classified_non_smt,
            );
        }
    }

    SmtAuditReport {
        rulesets_audited,
        total_rules,
        total_fact_only_rules,
        total_union_actions,
        obligations,
        classified_non_smt,
    }
}

/// Audits all built-in compiler rulesets (24 fixed compiler rulesets + all 104 legal structural
/// `ChunkSpec` flag combinations × 2 = 232 labeled rulesets).
pub fn audit_all_compiler_rulesets() -> Result<SmtAuditReport, &'static str> {
    let sets = all_compiler_rulesets_labeled()?;
    Ok(audit_rulesets_labeled(&sets))
}

/// Audits 100% of every rule and `Action::Union` across `rulesets` with zero silently dropped
/// actions, zero reflexivity tautologies, and zero unbacked divisor guards.
pub fn audit_rulesets(rulesets: &[RulesetSpec]) -> SmtAuditReport {
    let mut rulesets_audited = Vec::with_capacity(rulesets.len());
    let mut total_rules = 0usize;
    let mut total_fact_only_rules = 0usize;
    let mut total_union_actions = 0usize;
    let mut obligations = Vec::new();
    let mut classified_non_smt = Vec::new();

    for rs in rulesets {
        rulesets_audited.push(rs.name.to_string());
        for fam in &rs.families {
            audit_family_rules(
                rs.name,
                fam.name,
                &fam.rules,
                &mut total_rules,
                &mut total_fact_only_rules,
                &mut total_union_actions,
                &mut obligations,
                &mut classified_non_smt,
            );
        }
    }

    SmtAuditReport {
        rulesets_audited,
        total_rules,
        total_fact_only_rules,
        total_union_actions,
        obligations,
        classified_non_smt,
    }
}

/// Checks one runtime-declared ruleset `(ruleset_name, [(family_name, rules)])` through the
/// exact same SMT-LIB2 lowering and non-SMT accounting pipeline as built-in compiler rulesets.
pub fn check_runtime_ruleset(
    ruleset_name: &str,
    families: &[(String, Vec<RuleSpec>)],
) -> SmtAuditReport {
    let mut total_rules = 0usize;
    let mut total_fact_only_rules = 0usize;
    let mut total_union_actions = 0usize;
    let mut obligations = Vec::new();
    let mut classified_non_smt = Vec::new();
    for (fam_name, rules) in families {
        audit_family_rules(
            ruleset_name,
            fam_name,
            rules,
            &mut total_rules,
            &mut total_fact_only_rules,
            &mut total_union_actions,
            &mut obligations,
            &mut classified_non_smt,
        );
    }
    SmtAuditReport {
        rulesets_audited: vec![ruleset_name.to_string()],
        total_rules,
        total_fact_only_rules,
        total_union_actions,
        obligations,
        classified_non_smt,
    }
}

/// Lowers every `Action::Union` equivalence in `rule` independently into SMT-LIB2 `QF_NRA`
/// refutation obligations or explicit non-SMT classifications (never dropping secondary actions).
pub fn lower_rule_actions_to_smt(
    ruleset: &str,
    family: &str,
    rule_index: usize,
    rule: &RuleSpec,
) -> Vec<SmtLowering> {
    let eqs = extract_equivalences(rule);
    if eqs.is_empty() {
        return vec![SmtLowering::NonSmt(
            NonSmtReason::StructuralOrTensorTerm,
            "fact-only rule with no union action",
        )];
    }
    eqs.iter()
        .map(|(act_idx, lhs, rhs, facts)| {
            lower_equivalence_to_smt(ruleset, family, rule_index, *act_idx, lhs, rhs, facts)
        })
        .collect()
}

/// Generates SMT-LIB2 verification obligations for every `RoundingClass::Exact` ruleset.
pub fn exact_rule_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    let exact_sets: Vec<RulesetSpec> = rulesets
        .iter()
        .filter(|rs| rs.rounding == RoundingClass::Exact)
        .cloned()
        .collect();
    audit_rulesets(&exact_sets).obligations
}

/// Generates SMT-LIB2 real-arithmetic verification obligations across all rulesets.
pub fn all_algebraic_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    audit_rulesets(rulesets).obligations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{RoundingClass, RuleFamilySpec};

    #[test]
    fn audit_accounts_for_every_union_across_all_compiler_and_runtime_rulesets() {
        // Exhaustively verify that `legal_chunk_audit_specs` partitions the entire 384-state
        // structural `ChunkSpec` flag space (`apart ∈ {0, 1, 2}`) into exactly 104 legal (`Ok`)
        // and 280 illegal (`Err`), including the grouped-apart `apart = 2` third `ChunkGram` rule.
        let legal_specs = legal_chunk_audit_specs();
        assert_eq!(legal_specs.len(), 104);
        let mut ok_count = 0usize;
        let mut err_count = 0usize;
        for corrects in [false, true] {
            for scalar in [false, true] {
                for values_read in [false, true] {
                    for apart in [0i64, 1i64, 2i64] {
                        for across in [false, true] {
                            for before in [false, true] {
                                for erased in [false, true] {
                                    for readout_stride in [1i64, 4i64] {
                                        let spec = ChunkSpec {
                                            corrects,
                                            scalar,
                                            values_read,
                                            apart,
                                            across,
                                            before,
                                            erased,
                                            tokens: 64,
                                            keys: 64,
                                            values: 64,
                                            readout_stride,
                                        };
                                        if scan_rules::chunk_rulesets(spec).is_ok() {
                                            ok_count += 1;
                                        } else {
                                            err_count += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(ok_count, 104);
        assert_eq!(err_count, 280);

        // Verify grouped-apart (`apart = 2`) emits the extra `ChunkGram(..., 2, ...)` shape rule.
        let (_, shapes_ap1) = scan_rules::chunk_rulesets(ChunkSpec {
            corrects: false,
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
        })
        .unwrap();
        let (_, shapes_ap2) = scan_rules::chunk_rulesets(ChunkSpec {
            corrects: false,
            scalar: false,
            values_read: false,
            apart: 2,
            across: false,
            before: false,
            erased: false,
            tokens: 64,
            keys: 64,
            values: 64,
            readout_stride: 1,
        })
        .unwrap();
        let count_rules = |rs: &RulesetSpec| -> usize {
            rs.families.iter().map(|f| f.rules.len()).sum()
        };
        assert_eq!(count_rules(&shapes_ap2), count_rules(&shapes_ap1) + 1);

        let mut sets =
            all_compiler_rulesets_labeled().expect("all compiler audit rulesets must be legal");
        assert_eq!(sets.len(), 232);
        // Verify multi-action rules lower every `Action::Union` independently.
        let x = Expr::var("x");
        let p = Expr::var("p");
        let multi_action_rule = RuleSpec::Rule {
            facts: vec![],
            actions: vec![
                Action::Union(
                    x.clone()
                        .term_unary(Expr::str_lit("neg"), p.clone())
                        .term_unary(Expr::str_lit("neg"), p.clone()),
                    x.clone(),
                ),
                Action::Union(
                    x.clone()
                        .term_binary(Expr::str_lit("add"), x.clone(), p.clone()),
                    x.clone()
                        .term_binary(Expr::str_lit("add"), x.clone(), p),
                ),
            ],
        };
        let lowered_multi = lower_rule_actions_to_smt("rt_multi", "f", 0, &multi_action_rule);
        assert_eq!(lowered_multi.len(), 2);
        assert!(matches!(lowered_multi[0], SmtLowering::Obligation(_)));
        assert!(matches!(
            lowered_multi[1],
            SmtLowering::NonSmt(NonSmtReason::MarkerErasureIdentity, _)
        ));

        // Also verify runtime-declared rulesets flow through the exact same SMT audit!
        let p = Expr::var("p");
        let runtime_rs = RulesetSpec {
            name: "runtime_double_neg",
            egglog_id: "rs_runtime_double_neg",
            rounding: RoundingClass::Exact,
            dev: false,
            aid: false,
            families: vec![RuleFamilySpec {
                name: "double negation",
                rules: vec![RuleSpec::rewrite(
                    x.clone()
                        .term_unary(Expr::str_lit("neg"), p.clone())
                        .term_unary(Expr::str_lit("neg"), p),
                    x,
                    vec![],
                )],
            }],
        };
        sets.push(("runtime_double_neg".to_string(), runtime_rs));
        let report = audit_rulesets_labeled(&sets);

        // Every compiler subsystem (sourced + carry + derive + moments + ALL 104 legal structural
        // `ChunkSpec` flag combinations including `scalar=true, across=true, apart=2` + runtime) is audited.
        for expected_rs in [
            "identities",
            "contracted",
            "stable",
            "linear",
            "reuse",
            "joined",
            "summed",
            "undifferentiated extrema",
            "carrying",
            "carried",
            "a scan's chunk [c=0,s=1,vr=0,ap=0,ac=0,bf=0,er=0,st=1]",
            "a scan's chunk [c=0,s=1,vr=0,ap=0,ac=1,bf=0,er=0,st=1]",
            "a scan's chunk [c=1,s=0,vr=0,ap=1,ac=0,bf=1,er=1,st=1]",
            "a scan's chunk [c=0,s=0,vr=0,ap=2,ac=0,bf=0,er=0,st=1]",
            "chunk shapes [c=0,s=0,vr=0,ap=2,ac=0,bf=0,er=0,st=1]",
            "a scan's chunk [c=0,s=0,vr=1,ap=0,ac=0,bf=0,er=0,st=1]",
            "a scan's chunk [c=1,s=0,vr=0,ap=0,ac=0,bf=0,er=0,st=4]",
            "runtime_double_neg",
        ] {
            assert!(
                report.rulesets_audited.iter().any(|r| r == expected_rs),
                "missing audited ruleset {expected_rs:?} in {:?}",
                report.rulesets_audited
            );
        }

        // 100% accounting invariant: zero silently dropped actions!
        assert_eq!(
            report.obligations.len() + report.classified_non_smt.len(),
            report.total_union_actions
        );
        assert!(report.total_union_actions > 0);
        assert!(report.obligations.iter().any(|ob| ob.ruleset == "runtime_double_neg"));

        // ZERO reflexivity tautologies (`lhs_smt == rhs_smt`).
        for ob in &report.obligations {
            assert_ne!(ob.lhs_smt, ob.rhs_smt, "vacuous reflexivity in {ob:?}");
            assert!(ob.smtlib2.contains("(set-logic QF_NRA)"));
            assert!(ob.smtlib2.contains("(check-sat)"));
            assert!(ob.smtlib2.contains("(assert (not (= "));
        }

        // Contracted FMA marker-only rules (`x*y+z` and `x*y-z`) MUST be classified as
        // `MarkerErasureIdentity` rather than vacuous SMT obligations!
        let marker_erased: Vec<_> = report
            .classified_non_smt
            .iter()
            .filter(|e| e.ruleset == "contracted" && e.reason == NonSmtReason::MarkerErasureIdentity)
            .collect();
        assert_eq!(marker_erased.len(), 2);

        // `z + x*y -> x*c y +c z` is genuine commutativity (`lhs_smt != rhs_smt`), NOT reflexive.
        let contracted_obs: Vec<_> = report
            .obligations
            .iter()
            .filter(|ob| ob.ruleset == "contracted")
            .collect();
        assert_eq!(contracted_obs.len(), 1);

        // `stable`'s unguarded division rules (`a*b/c` and `a/(b*c)`) MUST be classified as
        // `UnprovenDivisorDomain` instead of getting invented `(not (= c 0.0))` guards!
        let unproven_div: Vec<_> = report
            .classified_non_smt
            .iter()
            .filter(|e| e.ruleset == "stable" && e.reason == NonSmtReason::UnprovenDivisorDomain)
            .collect();
        assert_eq!(unproven_div.len(), 2);

        // `reuse`'s two `a/y -> a*(1/y)` rules MUST discharge `(not (= y 0.0))` strictly from
        // `log2_floor(y)`, and the second guard must additionally carry `(or (>= y 1.0) (<= y (- 1.0)))`.
        let reuse_obs: Vec<_> = report
            .obligations
            .iter()
            .filter(|ob| ob.ruleset == "reuse")
            .collect();
        assert_eq!(reuse_obs.len(), 2);
        assert!(reuse_obs
            .iter()
            .all(|ob| ob.discharged_facts.iter().any(|g| g == "(not (= y 0.0))")));
        assert_ne!(
            reuse_obs[0].discharged_facts, reuse_obs[1].discharged_facts,
            "the two reuse source guards must preserve distinct discharged preconditions"
        );
    }
}
