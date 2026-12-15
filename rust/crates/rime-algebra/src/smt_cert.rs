//! Single-source-of-truth SMT-LIB2 equivalence certificate generator for `rime-algebra` rules.
//!
//! Consumes the exact same `RulesetSpec` / `RuleFamilySpec` / `RuleSpec` AST (`crate::ast`) that
//! emits egglog rules and translates algebraic rules into standalone SMT-LIB2 (`QF_NRA`)
//! verification conditions (`(assert (not (= lhs rhs)))` + `(check-sat)` -> `unsat`) for Z3.
//! Zero duplicate rule definitions: every new algebraic rule automatically generates an SMT check.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ast::{Action, Expr, Fact, RoundingClass, RuleSpec, RulesetSpec};
use crate::rules::bound_as;

/// One generated SMT-LIB2 proof obligation for an algebraic rewrite rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtObligation {
    pub ruleset: String,
    pub family: String,
    pub rule_index: usize,
    pub smtlib2: String,
}

/// Outcome of attempting to lower a `RuleSpec` into `QF_NRA` SMT-LIB2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmtLowering {
    Obligation(SmtObligation),
    /// Rule operates on structural/tensor/non-real-scalar terms (broadcast/dot/reduce/transcendental)
    /// that are certified by domain-specific / numerical / Lean 4 proofs rather than `QF_NRA`.
    Skipped(&'static str),
}

fn collect_real_vars(expr: &Expr, vars: &mut BTreeSet<String>) -> Result<(), &'static str> {
    match expr {
        Expr::Var(name) => {
            vars.insert(name.clone());
            Ok(())
        }
        Expr::Int(_) | Expr::Float(_) => Ok(()),
        Expr::Str(_) => Err("bare string literal"),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                if args.len() != 4 {
                    return Err("unexpected TermBinary arity");
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err("symbolic binary op");
                };
                match bound_as(op_name.as_str()) {
                    "add" | "sub" | "mul" | "div" => {
                        collect_real_vars(&args[0], vars)?;
                        collect_real_vars(&args[2], vars)
                    }
                    _ => Err("non-algebraic binary op"),
                }
            }
            "TermUnary" => {
                if args.len() != 3 {
                    return Err("unexpected TermUnary arity");
                }
                let Expr::Str(op_name) = &args[1] else {
                    return Err("symbolic unary op");
                };
                match op_name.as_str() {
                    "neg" | "abs" | "square" => collect_real_vars(&args[0], vars),
                    _ => Err("transcendental or non-QF_NRA unary op"),
                }
            }
            _ => Err("structural or tensor term constructor"),
        },
    }
}

fn emit_real_expr(
    expr: &Expr,
    guards: &mut Vec<String>,
    out: &mut String,
) -> Result<(), &'static str> {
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
                return Err("non-finite float literal");
            }
            let mag = v.abs();
            let text = format!("{mag}");
            if text.contains('e') || text.contains('E') {
                return Err("scientific-notation float literal");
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
        Expr::Str(_) => Err("bare string literal"),
        Expr::Call { op, args } => match op.as_str() {
            "TermBinary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err("symbolic binary op");
                };
                let canon = bound_as(op_name.as_str());
                let smt_op = match canon {
                    "add" => "+",
                    "sub" => "-",
                    "mul" => "*",
                    "div" => "/",
                    _ => return Err("non-algebraic binary op"),
                };
                if canon == "div" {
                    let mut denom = String::new();
                    emit_real_expr(&args[2], guards, &mut denom)?;
                    guards.push(format!("(not (= {denom} 0.0))"));
                }
                out.push('(');
                out.push_str(smt_op);
                out.push(' ');
                emit_real_expr(&args[0], guards, out)?;
                out.push(' ');
                emit_real_expr(&args[2], guards, out)?;
                out.push(')');
                Ok(())
            }
            "TermUnary" => {
                let Expr::Str(op_name) = &args[1] else {
                    return Err("symbolic unary op");
                };
                match op_name.as_str() {
                    "neg" => {
                        out.push_str("(- ");
                        emit_real_expr(&args[0], guards, out)?;
                        out.push(')');
                        Ok(())
                    }
                    "abs" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], guards, &mut inner)?;
                        let _ = write!(out, "(ite (>= {inner} 0.0) {inner} (- {inner}))");
                        Ok(())
                    }
                    "square" => {
                        let mut inner = String::new();
                        emit_real_expr(&args[0], guards, &mut inner)?;
                        let _ = write!(out, "(* {inner} {inner})");
                        Ok(())
                    }
                    _ => Err("transcendental or non-QF_NRA unary op"),
                }
            }
            _ => Err("structural or tensor term constructor"),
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

fn extract_equivalences(rule: &RuleSpec) -> Vec<(Expr, Expr, &[Fact])> {
    match rule {
        RuleSpec::Rewrite { lhs, rhs, when } | RuleSpec::BiRewrite { lhs, rhs, when } => {
            vec![(lhs.clone(), rhs.clone(), when.as_slice())]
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
                .filter_map(|act| match act {
                    Action::Union(raw_lhs, raw_rhs) => Some((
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
    lhs: &Expr,
    rhs: &Expr,
    facts: &[Fact],
) -> SmtLowering {
    let mut vars = BTreeSet::new();
    if let Err(reason) = collect_real_vars(lhs, &mut vars) {
        return SmtLowering::Skipped(reason);
    }
    if let Err(reason) = collect_real_vars(rhs, &mut vars) {
        return SmtLowering::Skipped(reason);
    }

    let mut guards = Vec::new();
    for fact in facts {
        if let Fact::Expr(Expr::Call { op, args }) = fact
            && args.len() == 1
            && let Expr::Var(v) = &args[0]
            && vars.contains(v)
        {
            match op.as_str() {
                "positive" | "positive_scale" | "normal_scale" => {
                    guards.push(format!("(> {v} 0.0)"))
                }
                "nonnegative" => guards.push(format!("(>= {v} 0.0)")),
                "unit" | "is_one" => guards.push(format!("(= {v} 1.0)")),
                "zero" | "is_zero" => guards.push(format!("(= {v} 0.0)")),
                _ => {}
            }
        }
    }

    let mut lhs_smt = String::new();
    let mut rhs_smt = String::new();
    if let Err(reason) = emit_real_expr(lhs, &mut guards, &mut lhs_smt) {
        return SmtLowering::Skipped(reason);
    }
    if let Err(reason) = emit_real_expr(rhs, &mut guards, &mut rhs_smt) {
        return SmtLowering::Skipped(reason);
    }

    let mut smt = String::new();
    let _ = writeln!(smt, "; Rule: {ruleset}::{family}[{rule_index}]");
    let _ = writeln!(smt, "(set-logic QF_NRA)");
    for v in &vars {
        let _ = writeln!(smt, "(declare-const {v} Real)");
    }
    guards.sort();
    guards.dedup();
    for g in &guards {
        let _ = writeln!(smt, "(assert {g})");
    }
    let _ = writeln!(smt, "(assert (not (= {lhs_smt} {rhs_smt})))");
    let _ = writeln!(smt, "(check-sat)");

    SmtLowering::Obligation(SmtObligation {
        ruleset: ruleset.to_string(),
        family: family.to_string(),
        rule_index,
        smtlib2: smt,
    })
}

/// Lowers one `RuleSpec` into an SMT-LIB2 `QF_NRA` refutation script when it expresses an
/// algebraic equivalence over real arithmetic terms.
pub fn lower_rule_to_smt(
    ruleset: &str,
    family: &str,
    rule_index: usize,
    rule: &RuleSpec,
) -> SmtLowering {
    let eqs = extract_equivalences(rule);
    let Some((lhs, rhs, facts)) = eqs.first() else {
        return SmtLowering::Skipped("no equivalence action");
    };
    lower_equivalence_to_smt(ruleset, family, rule_index, lhs, rhs, facts)
}

/// Generates SMT-LIB2 verification obligations for every `RoundingClass::Exact` ruleset.
pub fn exact_rule_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    let mut out = Vec::new();
    for rs in rulesets {
        if rs.rounding != RoundingClass::Exact {
            continue;
        }
        for fam in &rs.families {
            for (idx, rule) in fam.rules.iter().enumerate() {
                for (lhs, rhs, facts) in extract_equivalences(rule) {
                    if let SmtLowering::Obligation(ob) =
                        lower_equivalence_to_smt(rs.name, fam.name, idx, &lhs, &rhs, facts)
                    {
                        out.push(ob);
                    }
                }
            }
        }
    }
    out
}

/// Generates SMT-LIB2 real-arithmetic verification obligations across all rulesets
/// (`Exact`, `Reorders`, and `Bounded` real identities).
pub fn all_algebraic_obligations(rulesets: &[RulesetSpec]) -> Vec<SmtObligation> {
    let mut out = Vec::new();
    for rs in rulesets {
        for fam in &rs.families {
            for (idx, rule) in fam.rules.iter().enumerate() {
                for (lhs, rhs, facts) in extract_equivalences(rule) {
                    if let SmtLowering::Obligation(ob) =
                        lower_equivalence_to_smt(rs.name, fam.name, idx, &lhs, &rhs, facts)
                    {
                        out.push(ob);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::registered_rulesets;

    #[test]
    fn generates_smtlib2_obligations_for_exact_and_reordering_algebraic_rules() {
        let sets = registered_rulesets();
        let exact = exact_rule_obligations(&sets);
        assert!(
            exact.len() >= 5,
            "expected QF_NRA obligations for identities + contracted rules, got {}",
            exact.len()
        );
        assert!(
            exact.iter().any(|ob| ob.ruleset == "contracted"),
            "expected contracted FMA rules to lower cleanly via bound_as"
        );
        assert!(
            exact
                .iter()
                .any(|ob| ob.ruleset == "identities" && ob.smtlib2.contains("(= ")),
            "expected identities RuleSpec::Rule bindings to expand cleanly"
        );
        for ob in &exact {
            assert!(ob.smtlib2.contains("(set-logic QF_NRA)"));
            assert!(ob.smtlib2.contains("(check-sat)"));
            assert!(ob.smtlib2.contains("(assert (not (= "));
        }
        let all = all_algebraic_obligations(&sets);
        assert!(all.len() > exact.len());
    }
}
