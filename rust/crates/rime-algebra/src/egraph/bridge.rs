//! Zero-string-parsing `NativeEGraph` -> dense `PricingFactView` -> `ExtractGraph` -> `CheckedDag`
//! bridge (`egraph/bridge.rs`).
//!
//! Replaces `egraph_serialize::EGraph`, `extract_fact_tables` string-keyed `HashMap`s,
//! `ExtractedTermArena`, and `parse_checked_op` completely.
//!
//! Invariants:
//! - Read-only over `NativeEGraph` (pricing-only shape completion NEVER mutates
//!   `egraph.funcs[FuncId::Shape]` or triggers any rule).
//! - Excludes `CtorId::FormOf` (`sig.extractable == false`) from `ExtractGraph` and `CheckedDag`
//!   .
//! - Records exact `(CtorId, row_idx, witness_enode_id)` per extractable node so after extraction
//!   we emit `CheckedDag` directly AND hand `(input_root_enode, chosen_root_enode)` straight to
//!   `egraph/proof.rs` (`CertEmitter`) for concrete-term `EquationalCert` generation .

use crate::egraph::NativeEGraph;
use crate::schema::{ALL_CTORS, CTOR_COUNT, CtorId, FuncId, Sort};

/// Dense `u32`-indexed read-only pricing facts extracted in O(V+E) directly from `NativeEGraph`.
#[derive(Debug, Default)]
pub struct NativePricingFacts {
    /// Indexed by `Term` e-class ID (`0..egraph.uf[0].len()`).
    pub term_shapes: Vec<Option<Vec<usize>>>,
    pub term_dtypes: Vec<Option<u32>>, // interned `StrId`
    pub term_reads: Vec<bool>,
    /// Indexed by `param_idx: i64` (small dense map via `Vec` or `HashMap<i64, u32>`).
    pub param_dtypes: std::collections::HashMap<i64, u32>,
    /// Indexed by `Chunk` e-class ID (`0..egraph.uf[3].len()`).
    pub chunk_rows: Vec<Option<i64>>,
    pub chunk_cols: Vec<Option<i64>>,
    pub chunk_stateful: Vec<bool>,
}

impl NativePricingFacts {
    /// Reads live canonical rows from `NativeEGraph` function tables in O(rows) with zero string
    /// allocation, then runs read-only pricing-only shape completion .
    pub fn from_egraph(egraph: &NativeEGraph) -> Self {
        let term_classes = egraph.uf[0].len();
        let chunk_classes = egraph.uf[3].len();
        let mut facts = Self {
            term_shapes: vec![None; term_classes],
            term_dtypes: vec![None; term_classes],
            term_reads: vec![false; term_classes],
            param_dtypes: std::collections::HashMap::new(),
            chunk_rows: vec![None; chunk_classes],
            chunk_cols: vec![None; chunk_classes],
            chunk_stateful: vec![false; chunk_classes],
        };

        for row in &egraph.funcs[FuncId::Shape as usize].rows {
            if row.alive {
                let cls = egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize;
                let vec_id = row.out as usize;
                let dims = egraph.i64_vecs[vec_id]
                    .iter()
                    .map(|&d| if d < 0 { 0 } else { d as usize })
                    .collect();
                facts.term_shapes[cls] = Some(dims);
            }
        }
        for row in &egraph.funcs[FuncId::Dtype as usize].rows {
            if row.alive {
                let cls = egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize;
                facts.term_dtypes[cls] = Some(row.out as u32);
            }
        }
        for row in &egraph.funcs[FuncId::ParamDtype as usize].rows {
            if row.alive {
                facts
                    .param_dtypes
                    .insert(row.cols.vals[0] as i64, row.out as u32);
            }
        }
        for row in &egraph.funcs[FuncId::Reads as usize].rows {
            if row.alive && (row.out as i64) == 1 {
                let cls = egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize;
                facts.term_reads[cls] = true;
            }
        }
        for row in &egraph.funcs[FuncId::RowsOf as usize].rows {
            if row.alive {
                let cls = egraph.uf[3].find_const(row.cols.vals[0] as u32) as usize;
                facts.chunk_rows[cls] = Some(row.out as i64);
            }
        }
        for row in &egraph.funcs[FuncId::ColumnsOf as usize].rows {
            if row.alive {
                let cls = egraph.uf[3].find_const(row.cols.vals[0] as u32) as usize;
                facts.chunk_cols[cls] = Some(row.out as i64);
            }
        }
        for row in &egraph.funcs[FuncId::Stateful as usize].rows {
            if row.alive && (row.out as i64) == 1 {
                let cls = egraph.uf[3].find_const(row.cols.vals[0] as u32) as usize;
                facts.chunk_stateful[cls] = true;
            }
        }

        // Read-only pricing-only O(V+E) worklist shape completion over `Term` constructors
        // (multi-axis `TermReduce`, broadcasted `TermBinary`/`TermCompare`/`TermSelect`/`TermClamp`,
        // `TermUnary`, `TermConvert`), never mutating `egraph` .
        facts.propagate_missing_term_shapes_readonly(egraph);
        facts
    }

    fn propagate_missing_term_shapes_readonly(&mut self, egraph: &NativeEGraph) {
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); self.term_shapes.len()];
        struct Pending {
            out_cls: usize,
            ctor: CtorId,
            operands: [usize; 3],
            n_operands: u8,
            reduce_vec_id: usize,
        }
        let mut pending: Vec<Pending> = Vec::new();
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();

        for ctor in [
            CtorId::TermUnary,
            CtorId::TermConvert,
            CtorId::TermBinary,
            CtorId::TermCompare,
            CtorId::TermSelect,
            CtorId::TermClamp,
            CtorId::TermReduce,
        ] {
            for row in &egraph.ctors[ctor as usize].rows {
                if !row.alive {
                    continue;
                }
                let out_cls = egraph.uf[0].find_const(row.out as u32) as usize;
                if self.term_shapes[out_cls].is_some() {
                    continue;
                }
                let (operands, n_operands, reduce_vec_id) = match ctor {
                    CtorId::TermUnary | CtorId::TermConvert => (
                        [egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize, 0, 0],
                        1,
                        0,
                    ),
                    CtorId::TermBinary | CtorId::TermCompare => (
                        [
                            egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize,
                            egraph.uf[0].find_const(row.cols.vals[2] as u32) as usize,
                            0,
                        ],
                        2,
                        0,
                    ),
                    CtorId::TermSelect | CtorId::TermClamp => (
                        [
                            egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize,
                            egraph.uf[0].find_const(row.cols.vals[1] as u32) as usize,
                            egraph.uf[0].find_const(row.cols.vals[2] as u32) as usize,
                        ],
                        3,
                        0,
                    ),
                    CtorId::TermReduce => (
                        [egraph.uf[0].find_const(row.cols.vals[0] as u32) as usize, 0, 0],
                        1,
                        row.cols.vals[2] as usize,
                    ),
                    _ => unreachable!(),
                };
                let pid = pending.len();
                let mut all_ready = true;
                for &op_cls in &operands[..n_operands as usize] {
                    deps[op_cls].push(pid);
                    if self.term_shapes[op_cls].is_none() {
                        all_ready = false;
                    }
                }
                pending.push(Pending {
                    out_cls,
                    ctor,
                    operands,
                    n_operands,
                    reduce_vec_id,
                });
                if all_ready {
                    queue.push_back(pid);
                }
            }
        }

        while let Some(pid) = queue.pop_front() {
            let p = &pending[pid];
            if self.term_shapes[p.out_cls].is_some() {
                continue;
            }
            let derived: Option<Vec<usize>> = match p.ctor {
                CtorId::TermUnary | CtorId::TermConvert => self.term_shapes[p.operands[0]].clone(),
                CtorId::TermBinary | CtorId::TermCompare => {
                    match (&self.term_shapes[p.operands[0]], &self.term_shapes[p.operands[1]]) {
                        (Some(a), Some(b)) => broadcast_pricing_pair(a, b),
                        _ => None,
                    }
                }
                CtorId::TermSelect => {
                    match (
                        &self.term_shapes[p.operands[0]],
                        &self.term_shapes[p.operands[1]],
                        &self.term_shapes[p.operands[2]],
                    ) {
                        (Some(c), Some(x), Some(y)) => {
                            if x == y && (c.is_empty() || c == x) {
                                Some(x.clone())
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                CtorId::TermClamp => {
                    match (
                        &self.term_shapes[p.operands[0]],
                        &self.term_shapes[p.operands[1]],
                        &self.term_shapes[p.operands[2]],
                    ) {
                        (Some(lo), Some(x), Some(hi)) => {
                            if (lo.is_empty() || lo == x) && (hi.is_empty() || hi == x) {
                                Some(x.clone())
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                CtorId::TermReduce => self.term_shapes[p.operands[0]].as_ref().and_then(|xs| {
                    let axes = &egraph.i64_vecs[p.reduce_vec_id];
                    let mut dropped = vec![false; xs.len()];
                    for &raw in axes {
                        let ax = usize::try_from(raw).ok()?;
                        if ax >= xs.len() || dropped[ax] {
                            return None;
                        }
                        dropped[ax] = true;
                    }
                    Some(
                        xs.iter()
                            .enumerate()
                            .filter_map(|(i, &d)| if dropped[i] { None } else { Some(d) })
                            .collect(),
                    )
                }),
                _ => None,
            };
            if let Some(shape) = derived {
                let out_cls = p.out_cls;
                self.term_shapes[out_cls] = Some(shape);
                for &dep_pid in &deps[out_cls] {
                    let dp = &pending[dep_pid];
                    if self.term_shapes[dp.out_cls].is_none()
                        && dp.operands[..dp.n_operands as usize]
                            .iter()
                            .all(|&c| self.term_shapes[c].is_some())
                    {
                        queue.push_back(dep_pid);
                    }
                }
            }
        }
    }
}

fn broadcast_pricing_pair(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    if !a.is_empty() && !b.is_empty() && a.len() != b.len() {
        return None;
    }
    let rank = a.len().max(b.len());
    let a_off = rank - a.len();
    let b_off = rank - b.len();
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i >= a_off { a[i - a_off] } else { 1 };
        let db = if i >= b_off { b[i - b_off] } else { 1 };
        if da == db || da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return None;
        }
    }
    Some(out)
}

/// Metadata retained for each extractable node in `ExtractGraph` so extraction emits `CheckedDag`
/// directly and links chosen nodes to their immutable `OrigENode` proof endpoints .
#[derive(Debug, Clone, Copy)]
pub struct ExtractNodeRef {
    pub ctor: CtorId,
    pub row_idx: usize,
    pub orig_enode: u32,
}

/// Looks up a named root (`rime_root`, `rime_token_root`, `rime_chunk_root`) directly in O(1).
pub fn lookup_named_root(egraph: &NativeEGraph, func: FuncId, name: &str) -> Option<u32> {
    let &str_id = egraph.str_index.get(name)?;
    let key = crate::egraph::TupleKey::from_slice(&[str_id as u64]);
    let &row_idx = egraph.funcs[func as usize].key_to_row.get(&key)?;
    let row = &egraph.funcs[func as usize].rows[row_idx];
    if !row.alive {
        return None;
    }
    let si = func.sig().ret.eq_sort_index()?;
    Some(egraph.uf[si].find_const(row.out as u32))
}

/// Counts live extractable constructor rows for a target EQ-sort (excluding non-extractable `FormOf`).
pub fn count_extractable_nodes(egraph: &NativeEGraph, sort: Sort) -> usize {
    let mut count = 0usize;
    for i in 0..CTOR_COUNT {
        let sig = ALL_CTORS[i].sig();
        if sig.extractable && sig.ret == sort {
            count += egraph.ctors[i].alive_count;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::Instant;

    use super::*;
    use crate::ast::{Action, Expr, Fact, RuleSpec};
    use crate::egraph::FactWitness;
    use crate::egraph::compile::{
        CompileError, builtin_derive_rulesets, builtin_scan_static_rulesets,
        builtin_term_rulesets, cached_chunk_rulesets, compile_rule_spec,
    };
    use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
    use crate::egraph::proof::{CertEmitter, JudgmentKind};
    use crate::scan_rules::ChunkSpec;
    use crate::schema::{FuncId, RelId};

    #[test]
    fn compiles_all_builtin_term_derive_and_scan_rulesets_against_closed_schema() {
        let term = builtin_term_rulesets();
        let derive = builtin_derive_rulesets();
        let scan_static = builtin_scan_static_rulesets();

        let term_rules: usize = term.values().map(|rs| rs.rules.len()).sum();
        let derive_rules: usize = derive.values().map(|rs| rs.rules.len()).sum();
        let scan_static_rules: usize = scan_static.values().map(|rs| rs.rules.len()).sum();

        assert!(term.contains_key("rs_facts"));
        assert!(term.contains_key("rs_identities"));
        assert!(term.contains_key("rs_linear"));
        assert!(term.contains_key("rs_stable"));
        assert!(term.contains_key("rs_reuse"));
        assert!(term.contains_key("rs_summed"));
        assert!(term_rules >= 100, "expected >=100 compiled term rules, got {term_rules}");
        assert!(derive_rules >= 50, "expected >=50 compiled derive rules, got {derive_rules}");
        assert!(scan_static_rules >= 10, "expected >=10 compiled scan static rules, got {scan_static_rules}");

        for spec in [
            ChunkSpec::default(),
            ChunkSpec {
                corrects: true,
                scalar: true,
                values_read: true,
                apart: 2,
                across: true,
                before: true,
                erased: true,
                tokens: 64,
                keys: 64,
                values: 64,
                readout_stride: 1,
            },
        ] {
            let pair = cached_chunk_rulesets(spec).expect("chunk spec must compile cleanly");
            assert!(!pair.0.rules.is_empty() || !pair.1.rules.is_empty());
        }
    }

    #[test]
    fn runtime_rule_type_checker_rejects_bad_arity_sort_symbol_and_unbound_vars() {
        let mut declared = BTreeMap::new();
        declared.insert("x".to_owned(), Sort::Term);
        declared.insert("n".to_owned(), Sort::I64);

        // 1. Unknown symbol rejected.
        let bad_sym = RuleSpec::Rewrite {
            lhs: Expr::call("NoSuchOp", vec![Expr::var("x")]),
            rhs: Expr::var("x"),
            conditions: vec![],
        };
        assert!(matches!(
            compile_rule_spec(1, &bad_sym, &declared, true, false),
            Err(CompileError::UnknownSymbol(_))
        ));

        // 2. Arity mismatch rejected.
        let bad_arity = RuleSpec::Rewrite {
            lhs: Expr::call("TermLeaf", vec![Expr::var("n"), Expr::var("n")]),
            rhs: Expr::var("x"),
            conditions: vec![],
        };
        assert!(matches!(
            compile_rule_spec(2, &bad_arity, &declared, true, false),
            Err(CompileError::ArityMismatch { .. })
        ));

        // 3. Declared sort mismatch rejected (`x` declared Term used as I64 index in TermLeaf).
        let bad_sort = RuleSpec::Rewrite {
            lhs: Expr::term_leaf(Expr::var("x")),
            rhs: Expr::var("x"),
            conditions: vec![],
        };
        assert!(matches!(
            compile_rule_spec(3, &bad_sort, &declared, true, false),
            Err(CompileError::SortMismatch { .. })
        ));

        // 4. Unbound RHS variable rejected in Rewrite and in reverse BiRewrite.
        let bad_unbound = RuleSpec::Rewrite {
            lhs: Expr::term_leaf(Expr::var("n")),
            rhs: Expr::var("y"),
            conditions: vec![],
        };
        assert!(matches!(
            compile_rule_spec(4, &bad_unbound, &declared, true, false),
            Err(CompileError::UnboundActionVar(_))
        ));

        let bad_action = RuleSpec::Rule {
            facts: vec![Fact::eq(Expr::var("x"), Expr::term_leaf(Expr::var("n")))],
            actions: vec![Action::union(Expr::var("n"), Expr::var("n"))],
        };
        assert!(matches!(
            compile_rule_spec(5, &bad_action, &declared, true, false),
            Err(CompileError::UnionNonEqSort(Sort::I64))
        ));
    }

    #[test]
    fn native_egraph_matches_egglog_on_distributivity_emits_forward_cert_and_benchmarks_faster() {
        // Real Term distributivity & factoring workload: `(a*b) + (a*c) <=> a * (b + c)`.
        let run_native = || -> (NativeEGraph, u32, u32, u32, u32) {
            let mut eg = NativeEGraph::new();
            let s_mul = eg.intern_str("mul") as u64;
            let s_add = eg.intern_str("add") as u64;
            let s_f32 = eg.intern_str("float32") as u64;
            let shp = eg.intern_i64_vec(vec![64, 64]) as u64;

            let (a, ae, _) = eg.add_ctor(CtorId::TermLeaf, &[0], &[0]);
            let (b, be, _) = eg.add_ctor(CtorId::TermLeaf, &[1], &[1]);
            let (c, ce, _) = eg.add_ctor(CtorId::TermLeaf, &[2], &[2]);
            let (ab, abe, _) =
                eg.add_ctor(CtorId::TermBinary, &[a as u64, s_mul, b as u64, 0], &[ae as u64, s_mul, be as u64, 0]);
            let (ac, ace, _) =
                eg.add_ctor(CtorId::TermBinary, &[a as u64, s_mul, c as u64, 0], &[ae as u64, s_mul, ce as u64, 0]);
            let (root, root_enode, _) = eg.add_ctor(
                CtorId::TermBinary,
                &[ab as u64, s_add, ac as u64, 1],
                &[abe as u64, s_add, ace as u64, 1],
            );

            let mut seed_idx = 0u32;
            let mut seed_fn = |eg: &mut NativeEGraph, f: FuncId, args: &[u64], out: u64| {
                let s = seed_idx;
                seed_idx += 1;
                eg.set_func(f, args, out, FactWitness::InputSeed { seed_idx: s });
            };
            let mut seed_rel = |eg: &mut NativeEGraph, r: RelId, args: &[u64]| {
                let s = seed_idx;
                seed_idx += 1;
                eg.insert_rel(r, args, FactWitness::InputSeed { seed_idx: s });
            };

            seed_fn(&mut eg, FuncId::Reach, &[], 126);
            seed_rel(&mut eg, RelId::Plain, &[0]);
            seed_rel(&mut eg, RelId::Plain, &[1]);
            for cls in [a, b, c, ab, ac, root] {
                seed_fn(&mut eg, FuncId::Shape, &[cls as u64], shp);
                seed_fn(&mut eg, FuncId::Dtype, &[cls as u64], s_f32);
                seed_fn(&mut eg, FuncId::Log2Bound, &[cls as u64], 4);
                seed_rel(&mut eg, RelId::Number, &[cls as u64]);
            }

            let term_sets = builtin_term_rulesets();
            let mut buf = MatchBuffer::default();
            let mut c_facts = 0u32;
            let mut c_id = 0u32;
            let mut c_lin = 0u32;
            for _ in 0..4 {
                let r1 = saturate_ruleset(&mut eg, &term_sets["rs_facts"], &mut c_facts, 8, 50_000, &mut buf);
                let r2 = saturate_ruleset(&mut eg, &term_sets["rs_identities"], &mut c_id, 1, 50_000, &mut buf);
                let r3 = saturate_ruleset(&mut eg, &term_sets["rs_linear"], &mut c_lin, 1, 50_000, &mut buf);
                let r4 = saturate_ruleset(&mut eg, &term_sets["rs_facts"], &mut c_facts, 8, 50_000, &mut buf);
                if !r1.changed && !r2.changed && !r3.changed && !r4.changed {
                    break;
                }
            }

            // Look up the factored form `a * (b + c)`.
            let (bc, bce, _) = eg.add_ctor(
                CtorId::TermBinary,
                &[b as u64, s_add, c as u64, 1],
                &[be as u64, s_add, ce as u64, 1],
            );
            let (factored, factored_enode, _) = eg.add_ctor(
                CtorId::TermBinary,
                &[a as u64, s_mul, bc as u64, 0],
                &[ae as u64, s_mul, bce as u64, 0],
            );
            (eg, root, root_enode, factored, factored_enode)
        };

        // Warm static OnceLock plans once, then verify fixpoint + proof certificate.
        let (eg, root, root_enode, factored, factored_enode) = run_native();
        assert_eq!(
            eg.uf[0].find_const(root),
            eg.uf[0].find_const(factored),
            "native e-graph must prove (a*b)+(a*c) == a*(b+c)"
        );

        let mut emitter = CertEmitter::new(&eg);
        let goal_step = emitter
            .prove_enodes_equal(root_enode, factored_enode)
            .expect("proof forest must link input root and factored form");
        let in_t = emitter.lower_enode(root_enode);
        let out_t = emitter.lower_enode(factored_enode);
        let cert = emitter.finish(JudgmentKind::TermReorders, in_t, out_t, goal_step);
        assert!(cert.check_forward_pass(), "emitted EquationalCert must satisfy ref_step < cur_step");

        // Compare equivalence & wall-clock speed against upstream `egglog 3.0`.
        let header = crate::engine::build_term_header(&["identities", "linear"]);
        let prog = r#"
            (set (reach) 126) (plain 0) (plain 1)
            (let a (TermLeaf 0)) (let b (TermLeaf 1)) (let c (TermLeaf 2))
            (let ab (TermBinary a "mul" b 0)) (let ac (TermBinary a "mul" c 0))
            (let root (TermBinary ab "add" ac 1))
            (set (shape a) (vec-of 64 64)) (set (dtype a) "float32") (set (log2_bound a) 4) (number a)
            (set (shape b) (vec-of 64 64)) (set (dtype b) "float32") (set (log2_bound b) 4) (number b)
            (set (shape c) (vec-of 64 64)) (set (dtype c) "float32") (set (log2_bound c) 4) (number c)
            (set (shape ab) (vec-of 64 64)) (set (dtype ab) "float32") (set (log2_bound ab) 4) (number ab)
            (set (shape ac) (vec-of 64 64)) (set (dtype ac) "float32") (set (log2_bound ac) 4) (number ac)
            (set (shape root) (vec-of 64 64)) (set (dtype root) "float32") (set (log2_bound root) 4) (number root)
            (run-schedule (repeat 4 (seq (saturate rs_facts) (run rs_identities 1) (run rs_linear 1) (saturate rs_facts))))
            (check (= root (TermBinary a "mul" (TermBinary b "add" c 1) 0)))
        "#;
        let run_egglog = || {
            let mut s = crate::engine::EGraphSession::new(&header).expect("egglog init");
            s.run_program(prog).expect("egglog distributivity check");
        };
        run_egglog(); // warm header cache

        let t_native = Instant::now();
        for _ in 0..10 {
            let _ = run_native();
        }
        let native_us = t_native.elapsed().as_micros() as u64 / 10;

        let t_egglog = Instant::now();
        for _ in 0..10 {
            run_egglog();
        }
        let egglog_us = t_egglog.elapsed().as_micros() as u64 / 10;

        eprintln!(
            "ROW17302_DIFF_BENCH distributivity: native={}us egglog={}us speedup={:.2}x cert_steps={}",
            native_us,
            egglog_us,
            (egglog_us as f64) / (native_us.max(1) as f64),
            cert.steps.len()
        );
        assert!(
            native_us < egglog_us,
            "expected native e-graph ({native_us}us) faster than egglog ({egglog_us}us)"
        );
    }
}
