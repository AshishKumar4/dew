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

use std::collections::{BTreeMap, HashMap};

use crate::egraph::{NativeEGraph, TableRow};
use crate::extract::{ExtractGraph, Level, MultiLevelCost};
use crate::pricing::{
    ChunkNodeView, ChunkPriceSpec, PriceSchedule, PricingNodeView, RegionPriceSpec,
    chunk_node_work_and_extra_view, node_work_and_extra_view,
};
use crate::schema::{ALL_CTORS, CTOR_COUNT, CtorId, FuncId, Sort};
use crate::validate::{CheckedDag, CheckedOp};
use rime_facts::work::Work;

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

struct NativeNodeView<'a> {
    egraph: &'a NativeEGraph,
    facts: &'a NativePricingFacts,
    ctor: CtorId,
    row: &'a TableRow,
}

impl<'a> PricingNodeView for NativeNodeView<'a> {
    type ClassId = usize;

    fn op_name(&self) -> &str {
        self.ctor.sig().name
    }

    fn child_class(&self, idx: usize) -> Option<usize> {
        let sort = *self.ctor.sig().args.get(idx)?;
        let si = sort.eq_sort_index()?;
        Some(self.egraph.uf[si].find_const(self.row.cols.vals[idx] as u32) as usize)
    }

    fn child_int(&self, idx: usize) -> Option<i64> {
        if *self.ctor.sig().args.get(idx)? != Sort::I64 {
            return None;
        }
        Some(self.row.cols.vals[idx] as i64)
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        if *self.ctor.sig().args.get(idx)? != Sort::Str {
            return None;
        }
        let sid = self.row.cols.vals[idx] as usize;
        self.egraph.strings.get(sid).map(String::as_str)
    }

    fn class_shape(&self, cls: usize) -> Option<&[usize]> {
        self.facts.term_shapes.get(cls)?.as_deref()
    }

    fn class_dtype(&self, cls: usize) -> Option<&str> {
        let sid = (*self.facts.term_dtypes.get(cls)?)? as usize;
        self.egraph.strings.get(sid).map(String::as_str)
    }

    fn param_dtype(&self, param_idx: i64) -> Option<&str> {
        let sid = (*self.facts.param_dtypes.get(&param_idx)?) as usize;
        self.egraph.strings.get(sid).map(String::as_str)
    }
}

struct NativeChunkNodeView<'a> {
    egraph: &'a NativeEGraph,
    facts: &'a NativePricingFacts,
    ctor: CtorId,
    row: &'a TableRow,
}

impl<'a> ChunkNodeView for NativeChunkNodeView<'a> {
    fn op_name(&self) -> &str {
        self.ctor.sig().name
    }

    fn child_shape(&self, idx: usize) -> (usize, usize) {
        let Some(&Sort::Chunk) = self.ctor.sig().args.get(idx) else {
            return (0, 0);
        };
        let cls = self.egraph.uf[3].find_const(self.row.cols.vals[idx] as u32) as usize;
        let r = self
            .facts
            .chunk_rows
            .get(cls)
            .copied()
            .flatten()
            .unwrap_or(0)
            .max(0) as usize;
        let c = self
            .facts
            .chunk_cols
            .get(cls)
            .copied()
            .flatten()
            .unwrap_or(0)
            .max(0) as usize;
        (r, c)
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        if *self.ctor.sig().args.get(idx)? != Sort::Str {
            return None;
        }
        let sid = self.row.cols.vals[idx] as usize;
        self.egraph.strings.get(sid).map(String::as_str)
    }

    fn child_stateful(&self, idx: usize) -> bool {
        let Some(&Sort::Chunk) = self.ctor.sig().args.get(idx) else {
            return false;
        };
        let cls = self.egraph.uf[3].find_const(self.row.cols.vals[idx] as u32) as usize;
        self.facts.chunk_stateful.get(cls).copied().unwrap_or(false)
    }
}

/// Dense priced extraction graph built directly from [`NativeEGraph`] with inline scalar atoms
/// (zero atom e-classes, zero string hashing, exact [`ExtractNodeRef`] links to `OrigENode`).
/// Shared across all four languages (`Term`, `Token`, `Affine`, `Chunk`).
#[derive(Debug)]
pub struct NativeExtractBundle {
    pub graph: ExtractGraph,
    pub root_class: Option<usize>,
    pub node_refs: Vec<ExtractNodeRef>,
    pub class_to_eclass: Vec<(Sort, u32)>,
    pub eclass_to_class: [Vec<Option<usize>>; 4],
    pub node_works: Vec<(Work, bool, f64)>,
}

/// Builds a priced `ExtractGraph` directly from `NativeEGraph` over `Sort::Term` constructors,
/// sharing [`node_work_and_extra_view`] as the single pricing source of truth.
pub fn build_native_priced_term_graph(
    egraph: &NativeEGraph,
    facts: &NativePricingFacts,
    spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<NativeExtractBundle, String> {
    spec.validate_dtypes()?;
    let mut eclass_to_class: [Vec<Option<usize>>; 4] = [
        vec![None; egraph.uf[0].len()],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut class_to_eclass: Vec<(Sort, u32)> = Vec::new();
    let mut live_rows: Vec<(u32, CtorId, usize)> = Vec::new();

    for i in 0..CTOR_COUNT {
        let ctor = ALL_CTORS[i];
        let sig = ctor.sig();
        if !sig.extractable || sig.ret != Sort::Term {
            continue;
        }
        for (row_idx, row) in egraph.ctors[i].rows.iter().enumerate() {
            if !row.alive {
                continue;
            }
            let canon_out = egraph.uf[0].find_const(row.out as u32);
            if eclass_to_class[0][canon_out as usize].is_none() {
                let dense_id = class_to_eclass.len();
                eclass_to_class[0][canon_out as usize] = Some(dense_id);
                class_to_eclass.push((Sort::Term, canon_out));
            }
            live_rows.push((row.witness_id, ctor, row_idx));
        }
    }

    // Preserve exact creation order (`OrigENodeId`) so original terms precede later rewrites on ties.
    live_rows.sort_unstable_by_key(|&(orig, _, _)| orig);

    let mut graph = ExtractGraph::with_capacity(
        class_to_eclass.len(),
        live_rows.len(),
        spec.num_levels(),
    );
    let mut node_refs = Vec::with_capacity(live_rows.len());
    let mut node_works = Vec::with_capacity(live_rows.len());
    let mut bundle_class: Option<usize> = None;

    for (orig_enode, ctor, row_idx) in live_rows {
        let row = &egraph.ctors[ctor as usize].rows[row_idx];
        let sig = ctor.sig();
        let owner_eclass = egraph.uf[0].find_const(row.out as u32);
        let owner = eclass_to_class[0][owner_eclass as usize]
            .ok_or_else(|| format!("missing dense class for Term eclass {owner_eclass}"))?;

        let mut children = Vec::new();
        let mut child_eclasses = Vec::new();
        for (arg_i, &arg_sort) in sig.args.iter().enumerate() {
            match arg_sort {
                Sort::Term => {
                    let ch_ec = egraph.uf[0].find_const(row.cols.vals[arg_i] as u32);
                    let ch_cls = eclass_to_class[0][ch_ec as usize].ok_or_else(|| {
                        format!(
                            "unresolved Term child eclass {ch_ec} in {}",
                            sig.name
                        )
                    })?;
                    children.push(ch_cls);
                    child_eclasses.push(ch_ec as usize);
                }
                Sort::TermVec => {
                    let tv_id = egraph.term_vec_uf.find_const(row.cols.vals[arg_i] as u32) as usize;
                    for &raw_ec in &egraph.term_vecs[tv_id].canon_classes {
                        let ch_ec = egraph.uf[0].find_const(raw_ec);
                        let ch_cls = eclass_to_class[0][ch_ec as usize].ok_or_else(|| {
                            format!(
                                "unresolved TermVec element eclass {ch_ec} in {}",
                                sig.name
                            )
                        })?;
                        children.push(ch_cls);
                        child_eclasses.push(ch_ec as usize);
                    }
                }
                _ => {}
            }
        }

        if ctor == CtorId::TermBundle {
            bundle_class = Some(owner);
        }

        let view = NativeNodeView {
            egraph,
            facts,
            ctor,
            row,
        };
        let (done, extra) = node_work_and_extra_view(&view, spec).map_err(|e| e.to_string())?;
        let reads_state = spec.schedule == PriceSchedule::Carry
            && child_eclasses
                .iter()
                .any(|&ec| facts.term_reads.get(ec).copied().unwrap_or(false));
        let cost = spec.work_to_cost(&done, extra, reads_state);

        graph.add_node(owner, sig.name, children, cost);
        node_refs.push(ExtractNodeRef {
            ctor,
            row_idx,
            orig_enode,
        });
        node_works.push((done, reads_state, extra));
    }

    let root_class = if let Some(req) = root_name {
        let ec = lookup_named_root(egraph, FuncId::RimeRoot, req)
            .ok_or_else(|| format!("requested root {req:?} not found in native e-graph"))?;
        let cls = eclass_to_class[0]
            .get(ec as usize)
            .copied()
            .flatten()
            .ok_or_else(|| format!("requested root {req:?} eclass {ec} is not extractable"))?;
        Some(cls)
    } else {
        lookup_named_root(egraph, FuncId::RimeRoot, "main")
            .and_then(|ec| eclass_to_class[0].get(ec as usize).copied().flatten())
            .or(bundle_class)
    };

    Ok(NativeExtractBundle {
        graph,
        root_class,
        node_refs,
        class_to_eclass,
        eclass_to_class,
        node_works,
    })
}

/// Builds a structural `ExtractGraph` directly from `NativeEGraph` over extractable `Token` and
/// `Affine` constructors (strictly excluding proof/search-only `CtorId::FormOf`).
pub fn build_native_token_affine_graph(
    egraph: &NativeEGraph,
    root: Option<(Sort, u32)>,
) -> Result<NativeExtractBundle, String> {
    let mut eclass_to_class: [Vec<Option<usize>>; 4] = [
        Vec::new(),
        vec![None; egraph.uf[1].len()],
        vec![None; egraph.uf[2].len()],
        Vec::new(),
    ];
    let mut class_to_eclass: Vec<(Sort, u32)> = Vec::new();
    let mut live_rows: Vec<(u32, CtorId, usize)> = Vec::new();

    for i in 0..CTOR_COUNT {
        let ctor = ALL_CTORS[i];
        let sig = ctor.sig();
        if !sig.extractable || !matches!(sig.ret, Sort::Token | Sort::Affine) {
            continue;
        }
        let Some(ret_si) = sig.ret.eq_sort_index() else {
            return Err(format!("token/affine ctor {} has non-EQ return sort {:?}", sig.name, sig.ret));
        };
        for (row_idx, row) in egraph.ctors[i].rows.iter().enumerate() {
            if !row.alive {
                continue;
            }
            let canon_out = egraph.uf[ret_si].find_const(row.out as u32);
            if eclass_to_class[ret_si][canon_out as usize].is_none() {
                let dense_id = class_to_eclass.len();
                eclass_to_class[ret_si][canon_out as usize] = Some(dense_id);
                class_to_eclass.push((sig.ret, canon_out));
            }
            live_rows.push((row.witness_id, ctor, row_idx));
        }
    }

    live_rows.sort_unstable_by_key(|&(orig, _, _)| orig);
    let mut graph = ExtractGraph::with_capacity(class_to_eclass.len(), live_rows.len(), 1);
    let mut node_refs = Vec::with_capacity(live_rows.len());

    for (orig_enode, ctor, row_idx) in live_rows {
        let row = &egraph.ctors[ctor as usize].rows[row_idx];
        let sig = ctor.sig();
        let Some(ret_si) = sig.ret.eq_sort_index() else {
            return Err(format!("token/affine ctor {} has non-EQ return sort {:?}", sig.name, sig.ret));
        };
        let owner_ec = egraph.uf[ret_si].find_const(row.out as u32);
        let owner = eclass_to_class[ret_si][owner_ec as usize]
            .ok_or_else(|| format!("missing dense class for {:?} eclass {owner_ec}", sig.ret))?;
        let mut children = Vec::new();
        for (arg_i, &arg_sort) in sig.args.iter().enumerate() {
            if let Some(si) = arg_sort.eq_sort_index() {
                let ch_ec = egraph.uf[si].find_const(row.cols.vals[arg_i] as u32);
                let ch_cls = eclass_to_class[si]
                    .get(ch_ec as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        format!(
                            "unresolved {arg_sort:?} child eclass {ch_ec} in {}",
                            sig.name
                        )
                    })?;
                children.push(ch_cls);
            }
        }
        let cost = MultiLevelCost {
            levels: vec![Level::new(Vec::new(), 0.0, sig.default_cost as f64)],
        };
        graph.add_node(owner, sig.name, children, cost);
        node_refs.push(ExtractNodeRef {
            ctor,
            row_idx,
            orig_enode,
        });
    }

    let root_class = match root {
        Some((sort, raw_ec)) => {
            let si = sort
                .eq_sort_index()
                .ok_or_else(|| format!("non-EQ root sort {sort:?}"))?;
            let ec = egraph.uf[si].find_const(raw_ec);
            eclass_to_class[si].get(ec as usize).copied().flatten()
        }
        None => lookup_named_root(egraph, FuncId::RimeTokenRoot, "main")
            .and_then(|ec| eclass_to_class[2].get(ec as usize).copied().flatten()),
    };

    Ok(NativeExtractBundle {
        graph,
        root_class,
        node_refs,
        class_to_eclass,
        eclass_to_class,
        node_works: Vec::new(),
    })
}

/// Builds a priced `ExtractGraph` directly from `NativeEGraph` over `Sort::Chunk` constructors,
/// sharing [`chunk_node_work_and_extra_view`] as the single chunk pricing source of truth.
pub fn build_native_priced_chunk_graph(
    egraph: &NativeEGraph,
    facts: &NativePricingFacts,
    spec: &ChunkPriceSpec,
    root_name: Option<&str>,
) -> Result<(NativeExtractBundle, Vec<(Work, f64)>), String> {
    let mut eclass_to_class: [Vec<Option<usize>>; 4] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![None; egraph.uf[3].len()],
    ];
    let mut class_to_eclass: Vec<(Sort, u32)> = Vec::new();
    let mut live_rows: Vec<(u32, CtorId, usize)> = Vec::new();

    for i in 0..CTOR_COUNT {
        let ctor = ALL_CTORS[i];
        let sig = ctor.sig();
        if !sig.extractable || sig.ret != Sort::Chunk {
            continue;
        }
        for (row_idx, row) in egraph.ctors[i].rows.iter().enumerate() {
            if !row.alive {
                continue;
            }
            let canon_out = egraph.uf[3].find_const(row.out as u32);
            if eclass_to_class[3][canon_out as usize].is_none() {
                let dense_id = class_to_eclass.len();
                eclass_to_class[3][canon_out as usize] = Some(dense_id);
                class_to_eclass.push((Sort::Chunk, canon_out));
            }
            live_rows.push((row.witness_id, ctor, row_idx));
        }
    }

    live_rows.sort_unstable_by_key(|&(orig, _, _)| orig);
    let mut graph = ExtractGraph::with_capacity(class_to_eclass.len(), live_rows.len(), 2);
    let mut node_refs = Vec::with_capacity(live_rows.len());
    let mut chunk_works: Vec<(Work, f64)> = Vec::with_capacity(live_rows.len());

    for (orig_enode, ctor, row_idx) in live_rows {
        let row = &egraph.ctors[ctor as usize].rows[row_idx];
        let sig = ctor.sig();
        let owner_ec = egraph.uf[3].find_const(row.out as u32);
        let owner = eclass_to_class[3][owner_ec as usize]
            .ok_or_else(|| format!("missing dense class for Chunk eclass {owner_ec}"))?;
        let mut children = Vec::new();
        for (arg_i, &arg_sort) in sig.args.iter().enumerate() {
            if arg_sort == Sort::Chunk {
                let ch_ec = egraph.uf[3].find_const(row.cols.vals[arg_i] as u32);
                let ch_cls = eclass_to_class[3][ch_ec as usize].ok_or_else(|| {
                    format!("unresolved Chunk child eclass {ch_ec} in {}", sig.name)
                })?;
                children.push(ch_cls);
            }
        }
        let view = NativeChunkNodeView {
            egraph,
            facts,
            ctor,
            row,
        };
        let (done, extra) = chunk_node_work_and_extra_view(&view, spec).map_err(|e| e.to_string())?;
        let cost = spec.work_to_cost(&done, extra);
        graph.add_node(owner, sig.name, children, cost);
        node_refs.push(ExtractNodeRef {
            ctor,
            row_idx,
            orig_enode,
        });
        chunk_works.push((done, extra));
    }

    let root_class = if let Some(req) = root_name {
        let ec = lookup_named_root(egraph, FuncId::RimeChunkRoot, req)
            .ok_or_else(|| format!("requested chunk root {req:?} not found in native e-graph"))?;
        let cls = eclass_to_class[3]
            .get(ec as usize)
            .copied()
            .flatten()
            .ok_or_else(|| format!("requested chunk root {req:?} eclass {ec} is not extractable"))?;
        Some(cls)
    } else {
        lookup_named_root(egraph, FuncId::RimeChunkRoot, "main")
            .and_then(|ec| eclass_to_class[3].get(ec as usize).copied().flatten())
    };

    Ok((
        NativeExtractBundle {
            graph,
            root_class,
            node_refs,
            class_to_eclass,
            eclass_to_class,
            node_works: Vec::new(),
        },
        chunk_works,
    ))
}

/// Reconstructs a flat-CSR [`CheckedDag`] directly from `(NativeEGraph, NativeExtractBundle,
/// chosen_by_class)` with ZERO string parsing or intermediate `ExtractedTermArena`, also
/// returning the chosen root's concrete `OrigENodeId` for proof-certificate generation.
pub fn reconstruct_native_checked_dag(
    egraph: &NativeEGraph,
    bundle: &NativeExtractBundle,
    root_class: usize,
    chosen_by_class: &BTreeMap<usize, usize>,
) -> Result<(CheckedDag, u32), String> {
    struct Builder<'a> {
        egraph: &'a NativeEGraph,
        bundle: &'a NativeExtractBundle,
        chosen_by_class: &'a BTreeMap<usize, usize>,
        ops: Vec<CheckedOp>,
        child_indptr: Vec<usize>,
        child_indices: Vec<usize>,
        str_bytes: Vec<u8>,
        str_indptr: Vec<usize>,
        class_memo: HashMap<usize, usize>,
        in_progress: Vec<bool>,
        int_memo: HashMap<i64, usize>,
        str_lit_memo: HashMap<u32, usize>,
        str_id_memo: HashMap<u32, u32>,
        empty_vec_node: Option<usize>,
    }

    impl<'a> Builder<'a> {
        fn push_node(&mut self, op: CheckedOp, children: &[usize]) -> usize {
            let id = self.ops.len();
            self.ops.push(op);
            self.child_indices.extend_from_slice(children);
            self.child_indptr.push(self.child_indices.len());
            id
        }

        fn emit_int(&mut self, v: i64) -> usize {
            if let Some(&id) = self.int_memo.get(&v) {
                return id;
            }
            let id = self.push_node(CheckedOp::IntLit(v), &[]);
            self.int_memo.insert(v, id);
            id
        }

        fn emit_str(&mut self, egraph_sid: u32) -> Result<usize, String> {
            if let Some(&id) = self.str_lit_memo.get(&egraph_sid) {
                return Ok(id);
            }
            let dag_sid = if let Some(&sid) = self.str_id_memo.get(&egraph_sid) {
                sid
            } else {
                let s = self
                    .egraph
                    .strings
                    .get(egraph_sid as usize)
                    .ok_or_else(|| format!("invalid interned string ID {egraph_sid}"))?;
                let sid = (self.str_indptr.len() - 1) as u32;
                self.str_bytes.extend_from_slice(s.as_bytes());
                self.str_indptr.push(self.str_bytes.len());
                self.str_id_memo.insert(egraph_sid, sid);
                sid
            };
            let id = self.push_node(CheckedOp::StrLit(dag_sid), &[]);
            self.str_lit_memo.insert(egraph_sid, id);
            Ok(id)
        }

        fn emit_empty_vec(&mut self) -> usize {
            if let Some(id) = self.empty_vec_node {
                return id;
            }
            let id = self.push_node(CheckedOp::VecEmpty, &[]);
            self.empty_vec_node = Some(id);
            id
        }

        fn emit_class(&mut self, start_cls: usize) -> Result<usize, String> {
            // Strictly iterative postorder reconstruction (O(1) call stack on arbitrarily deep DAGs).
            let mut stack: Vec<(usize, bool)> = vec![(start_cls, false)];
            while let Some((cls, ready)) = stack.pop() {
                if self.class_memo.contains_key(&cls) {
                    continue;
                }
                if cls >= self.in_progress.len() {
                    return Err(format!("class index {cls} out of bounds"));
                }
                let &nid = self
                    .chosen_by_class
                    .get(&cls)
                    .ok_or_else(|| format!("missing extracted choice for class {cls}"))?;
                let nref = *self
                    .bundle
                    .node_refs
                    .get(nid)
                    .ok_or_else(|| format!("missing ExtractNodeRef for node {nid}"))?;
                let row = &self.egraph.ctors[nref.ctor as usize].rows[nref.row_idx];
                let sig = nref.ctor.sig();

                if !ready {
                    if self.in_progress[cls] {
                        return Err(format!("cycle detected while reconstructing class {cls}"));
                    }
                    self.in_progress[cls] = true;
                    stack.push((cls, true));
                    for (arg_i, &arg_sort) in sig.args.iter().enumerate().rev() {
                        let raw_val = row.cols.vals[arg_i];
                        match arg_sort {
                            Sort::Term | Sort::Token | Sort::Affine | Sort::Chunk => {
                                let Some(si) = arg_sort.eq_sort_index() else {
                                    return Err(format!("expected EQ-sort index for {arg_sort:?}"));
                                };
                                let ch_ec = self.egraph.uf[si].find_const(raw_val as u32);
                                let ch_cls = self
                                    .bundle
                                    .eclass_to_class[si]
                                    .get(ch_ec as usize)
                                    .copied()
                                    .flatten()
                                    .ok_or_else(|| {
                                        format!("unresolved {arg_sort:?} child eclass {ch_ec}")
                                    })?;
                                if self.in_progress[ch_cls] {
                                    return Err(format!(
                                        "cycle detected while reconstructing class {ch_cls}"
                                    ));
                                }
                                if !self.class_memo.contains_key(&ch_cls) {
                                    stack.push((ch_cls, false));
                                }
                            }
                            Sort::TermVec => {
                                let tv_id =
                                    self.egraph.term_vec_uf.find_const(raw_val as u32) as usize;
                                let elems = &self
                                    .egraph
                                    .term_vecs
                                    .get(tv_id)
                                    .ok_or_else(|| format!("invalid TermVec ID {tv_id}"))?
                                    .canon_classes;
                                for &raw_ec in elems.iter().rev() {
                                    let ch_ec = self.egraph.uf[0].find_const(raw_ec);
                                    let ch_cls = self
                                        .bundle
                                        .eclass_to_class[0]
                                        .get(ch_ec as usize)
                                        .copied()
                                        .flatten()
                                        .ok_or_else(|| {
                                            format!("unresolved TermVec child eclass {ch_ec}")
                                        })?;
                                    if self.in_progress[ch_cls] {
                                        return Err(format!(
                                            "cycle detected while reconstructing class {ch_cls}"
                                        ));
                                    }
                                    if !self.class_memo.contains_key(&ch_cls) {
                                        stack.push((ch_cls, false));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }

                let op = nref.ctor.to_checked_op().ok_or_else(|| {
                    format!(
                        "non-extractable constructor {} in chosen DAG",
                        nref.ctor.sig().name
                    )
                })?;
                let mut arg_nodes = Vec::with_capacity(sig.args.len());
                for (arg_i, &arg_sort) in sig.args.iter().enumerate() {
                    let raw_val = row.cols.vals[arg_i];
                    let child_node = match arg_sort {
                        Sort::Term | Sort::Token | Sort::Affine | Sort::Chunk => {
                            let Some(si) = arg_sort.eq_sort_index() else {
                                return Err(format!("expected EQ-sort index for {arg_sort:?}"));
                            };
                            let ch_ec = self.egraph.uf[si].find_const(raw_val as u32);
                            let ch_cls = self
                                .bundle
                                .eclass_to_class[si]
                                .get(ch_ec as usize)
                                .copied()
                                .flatten()
                                .ok_or_else(|| {
                                    format!("unresolved {arg_sort:?} child eclass {ch_ec}")
                                })?;
                            *self.class_memo.get(&ch_cls).ok_or_else(|| {
                                format!("missing postorder node for class {ch_cls}")
                            })?
                        }
                        Sort::I64 => self.emit_int(raw_val as i64),
                        Sort::F64 => self.push_node(CheckedOp::FloatLit(raw_val), &[]),
                        Sort::Str => self.emit_str(raw_val as u32)?,
                        Sort::I64Vec => {
                            let elems = self
                                .egraph
                                .i64_vecs
                                .get(raw_val as usize)
                                .ok_or_else(|| format!("invalid I64Vec ID {raw_val}"))?;
                            if elems.is_empty() {
                                self.emit_empty_vec()
                            } else {
                                let mut elem_nodes = Vec::with_capacity(elems.len());
                                for &v in elems {
                                    elem_nodes.push(self.emit_int(v));
                                }
                                self.push_node(CheckedOp::VecOf, &elem_nodes)
                            }
                        }
                        Sort::TermVec => {
                            let tv_id =
                                self.egraph.term_vec_uf.find_const(raw_val as u32) as usize;
                            let elems = &self
                                .egraph
                                .term_vecs
                                .get(tv_id)
                                .ok_or_else(|| format!("invalid TermVec ID {tv_id}"))?
                                .canon_classes;
                            if elems.is_empty() {
                                self.emit_empty_vec()
                            } else {
                                let mut elem_nodes = Vec::with_capacity(elems.len());
                                for &raw_ec in elems {
                                    let ch_ec = self.egraph.uf[0].find_const(raw_ec);
                                    let ch_cls = self
                                        .bundle
                                        .eclass_to_class[0]
                                        .get(ch_ec as usize)
                                        .copied()
                                        .flatten()
                                        .ok_or_else(|| {
                                            format!("unresolved TermVec child eclass {ch_ec}")
                                        })?;
                                    let child_id = *self.class_memo.get(&ch_cls).ok_or_else(|| {
                                        format!("missing postorder node for TermVec class {ch_cls}")
                                    })?;
                                    elem_nodes.push(child_id);
                                }
                                self.push_node(CheckedOp::VecOf, &elem_nodes)
                            }
                        }
                    };
                    arg_nodes.push(child_node);
                }

                self.in_progress[cls] = false;
                let node_id = self.push_node(op, &arg_nodes);
                self.class_memo.insert(cls, node_id);
            }
            self.class_memo
                .get(&start_cls)
                .copied()
                .ok_or_else(|| format!("root class {start_cls} was not reconstructed"))
        }
    }

    let &root_nid = chosen_by_class
        .get(&root_class)
        .ok_or_else(|| format!("missing root class {root_class} in chosen_by_class"))?;
    let root_orig_enode = bundle
        .node_refs
        .get(root_nid)
        .ok_or_else(|| format!("missing root ExtractNodeRef {root_nid}"))?
        .orig_enode;

    let mut b = Builder {
        egraph,
        bundle,
        chosen_by_class,
        ops: Vec::new(),
        child_indptr: vec![0],
        child_indices: Vec::new(),
        str_bytes: Vec::new(),
        str_indptr: vec![0],
        class_memo: HashMap::new(),
        in_progress: vec![false; bundle.graph.num_classes],
        int_memo: HashMap::new(),
        str_lit_memo: HashMap::new(),
        str_id_memo: HashMap::new(),
        empty_vec_node: None,
    };
    let root = b.emit_class(root_class)?;
    let dag = CheckedDag {
        ops: b.ops,
        child_indptr: b.child_indptr,
        child_indices: b.child_indices,
        str_bytes: b.str_bytes,
        str_indptr: b.str_indptr,
        root,
    };
    Ok((dag, root_orig_enode))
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
            ChunkSpec {
                corrects: false,
                scalar: true,
                values_read: true,
                apart: 0,
                across: false,
                before: false,
                erased: false,
                tokens: 64,
                keys: 64,
                values: 64,
                readout_stride: 1,
            },
            ChunkSpec {
                corrects: true,
                scalar: true,
                values_read: false,
                apart: 2,
                across: false,
                before: true,
                erased: true,
                tokens: 64,
                keys: 64,
                values: 64,
                readout_stride: 1,
            },
            ChunkSpec {
                corrects: false,
                scalar: true,
                values_read: false,
                apart: 0,
                across: true,
                before: false,
                erased: false,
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
            when: vec![],
        };
        assert!(matches!(
            compile_rule_spec(1, &bad_sym, &declared, true, false),
            Err(CompileError::UnknownSymbol(_))
        ));

        // 2. Arity mismatch rejected.
        let bad_arity = RuleSpec::Rewrite {
            lhs: Expr::call("TermLeaf", vec![Expr::var("n"), Expr::var("n")]),
            rhs: Expr::var("x"),
            when: vec![],
        };
        assert!(matches!(
            compile_rule_spec(2, &bad_arity, &declared, true, false),
            Err(CompileError::ArityMismatch { .. })
        ));

        // 3. Declared sort mismatch rejected (`x` declared Term used as I64 index in TermLeaf).
        let bad_sort = RuleSpec::Rewrite {
            lhs: Expr::term_leaf(Expr::var("x")),
            rhs: Expr::var("x"),
            when: vec![],
        };
        assert!(matches!(
            compile_rule_spec(3, &bad_sort, &declared, true, false),
            Err(CompileError::SortMismatch { .. })
        ));

        // 4. Unbound RHS variable rejected in Rewrite and in reverse BiRewrite.
        let bad_unbound = RuleSpec::Rewrite {
            lhs: Expr::term_leaf(Expr::var("n")),
            rhs: Expr::var("y"),
            when: vec![],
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

            let seed_idx = std::cell::Cell::new(0u32);
            let seed_fn =
                |eg: &mut NativeEGraph, f: FuncId, args: &[u64], orig_args: &[u64], out: u64, orig_out: u64| {
                    let s = seed_idx.get();
                    seed_idx.set(s + 1);
                    eg.set_func(
                        f,
                        args,
                        orig_args,
                        out,
                        orig_out,
                        FactWitness::InputSeed { seed_idx: s },
                    );
                };
            let seed_rel = |eg: &mut NativeEGraph, r: RelId, args: &[u64], orig_args: &[u64]| {
                let s = seed_idx.get();
                seed_idx.set(s + 1);
                eg.insert_rel(r, args, orig_args, FactWitness::InputSeed { seed_idx: s });
            };

            seed_fn(&mut eg, FuncId::Reach, &[], &[], 126, 126);
            seed_rel(&mut eg, RelId::Plain, &[0], &[0]);
            seed_rel(&mut eg, RelId::Plain, &[1], &[1]);
            for (cls, en) in [(a, ae), (b, be), (c, ce), (ab, abe), (ac, ace), (root, root_enode)] {
                seed_fn(&mut eg, FuncId::Shape, &[cls as u64], &[en as u64], shp, shp);
                seed_fn(&mut eg, FuncId::Dtype, &[cls as u64], &[en as u64], s_f32, s_f32);
                seed_fn(&mut eg, FuncId::Log2Bound, &[cls as u64], &[en as u64], 4, 4);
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
        assert!(!cert.term_args.is_empty(), "emitted EquationalCert must populate concrete subst/fact args");

        let build_header = |names: &[&str]| -> String {
            let owned: Vec<String> = names.iter().map(|s| (*s).to_owned()).collect();
            let sets = crate::engine::resolve_rulesets(&owned).expect("resolve rulesets");
            let mut out = crate::rules::declare_term_language();
            crate::rules::facts_ruleset().write_egglog(&mut out);
            for rs in &sets {
                rs.write_egglog(&mut out);
            }
            out
        };

        // Compare equivalence & wall-clock speed against upstream `egglog 3.0`.
        let header = build_header(&["identities", "linear"]);
        let prog = r#"
            (set (reach) 126) (plain 0) (plain 1)
            (let a (TermLeaf 0)) (let b (TermLeaf 1)) (let c (TermLeaf 2))
            (let ab (TermBinary a "mul" b 0)) (let ac (TermBinary a "mul" c 0))
            (let root (TermBinary ab "add" ac 1))
            (set (shape a) (vec-of 64 64)) (set (dtype a) "float32") (set (log2_bound a) 4)
            (set (shape b) (vec-of 64 64)) (set (dtype b) "float32") (set (log2_bound b) 4)
            (set (shape c) (vec-of 64 64)) (set (dtype c) "float32") (set (log2_bound c) 4)
            (set (shape ab) (vec-of 64 64)) (set (dtype ab) "float32") (set (log2_bound ab) 4)
            (set (shape ac) (vec-of 64 64)) (set (dtype ac) "float32") (set (log2_bound ac) 4)
            (set (shape root) (vec-of 64 64)) (set (dtype root) "float32") (set (log2_bound root) 4)
            (run-schedule (repeat 4 (seq (saturate rs_facts) (run rs_identities) (run rs_linear) (saturate rs_facts))))
            (check (= root (TermBinary a "mul" (TermBinary b "add" c 1) 0)))
        "#;
        let run_egglog = || {
            let mut s = crate::engine::EGraphSession::open(&header).expect("egglog init");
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
            "NATIVE_EGRAPH_BENCH distributivity: native={}us egglog={}us speedup={:.2}x cert_steps={}",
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

    #[test]
    fn native_session_end_to_end_extract_checked_dag_and_cost_parity_vs_egglog() {
        use crate::egraph::session::{NativeSession, TypedArg, TypedNodeDef, TypedRegionJob, TypedSeed};
        use crate::engine::{RegionSaturationInput, Saturation, saturate_and_extract_region};
        use crate::extract::extract_greedy_dag_with;
        use crate::pricing::{LeafPriceInfo, ParamPriceInfo, ShapedParamKind, sum_chosen_work};
        use crate::validate::validate_checked_term_dag_with_spec;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::op_work::FormsTable;
        use rime_facts::work::PricedTarget;

        let target = PricedTarget::new(target_by_generation("sm90").expect("sm90 target"))
            .expect("valid sm90 target");
        let leaf_info = LeafPriceInfo {
            shape: vec![64, 64],
            dtype: "float32".into(),
            itemsize_override: None,
            outside_work: None,
        };
        let mk_param = |name: &str, sym: &str| ParamPriceInfo {
            prim_name: name.into(),
            registered_op: Some(("binary".into(), sym.into())),
            op_checked: true,
            reduce_axes: vec![],
            convert_new_dtype: None,
            reduce_precision_bits: None,
            int_pow_exponent: None,
            product: None,
            shaped_kind: ShapedParamKind::Other,
            shaped_dims: vec![],
            shaped_axes: vec![],
        };
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves: BTreeMap::from([
                (0, leaf_info.clone()),
                (1, leaf_info.clone()),
                (2, leaf_info),
            ]),
            params: vec![mk_param("mul", "mul"), mk_param("add", "add")],
            literals: Some(vec![]),
            expected_roots: Some(vec![(Some(vec![64, 64]), Some("float32".into()))]),
            states: vec![],
            allowed_state_sides: None,
            rescaled_ops: vec![],
        };

        // 1. Run full NativeSession pipeline (TypedRegionJob -> saturate -> NativePricingFacts ->
        //    build_native_priced_term_graph -> greedy DAG extract -> CheckedDag -> validate -> Cert).
        let mut sess = NativeSession::new();
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0),                                               // 0
                TypedNodeDef::Int(1),                                               // 1
                TypedNodeDef::Int(2),                                               // 2
                TypedNodeDef::Str("mul".into()),                                    // 3
                TypedNodeDef::Str("add".into()),                                    // 4
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] },   // 5: a
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] },   // 6: b
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![2] },   // 7: c
                TypedNodeDef::Ctor {
                    ctor: CtorId::TermBinary,
                    children: vec![5, 3, 6, 0],
                }, // 8: a * b
                TypedNodeDef::Ctor {
                    ctor: CtorId::TermBinary,
                    children: vec![5, 3, 7, 0],
                }, // 9: a * c
                TypedNodeDef::Ctor {
                    ctor: CtorId::TermBinary,
                    children: vec![8, 4, 9, 1],
                }, // 10: (a*b) + (a*c)
                TypedNodeDef::Int(126),                                             // 11: reach
            ],
            roots: vec![("main".into(), 10)],
            seeds: vec![
                TypedSeed::Set { func: FuncId::Reach, args: vec![], val: 11 },
                TypedSeed::Fact { rel: RelId::Plain, args: vec![0] },
                TypedSeed::Fact { rel: RelId::Plain, args: vec![1] },
            ],
            equations: 6,
            depth: 3,
            admitted_rulesets: vec!["identities".into(), "linear".into()],
            saturation: Saturation::new(64, 4).unwrap(),
        };
        let roots = sess.ingest_region_job(&job).expect("ingest");
        let (root_ec, input_orig_enode) = roots["main"];
        for ec in 0..sess.egraph.uf[0].len() as u32 {
            sess.set_fact(
                FuncId::Shape,
                &[TypedArg::Term(ec)],
                &TypedArg::IntVec(vec![64, 64]),
            )
            .unwrap();
            sess.set_fact(
                FuncId::Dtype,
                &[TypedArg::Term(ec)],
                &TypedArg::Str("float32".into()),
            )
            .unwrap();
            sess.set_fact(FuncId::Log2Bound, &[TypedArg::Term(ec)], &TypedArg::Int(4))
                .unwrap();
        }
        let report = sess
            .saturate_term_region(
                &job.admitted_rulesets,
                &[],
                job.equations,
                job.depth,
                job.saturation,
            )
            .expect("saturate");
        assert!(!report.limited);

        let facts = NativePricingFacts::from_egraph(&sess.egraph);
        let bundle = build_native_priced_term_graph(&sess.egraph, &facts, &spec, Some("main"))
            .expect("build native extract graph");
        let root_cls = bundle.root_class.expect("main root");
        assert_eq!(
            bundle.class_to_eclass[root_cls],
            (Sort::Term, sess.egraph.uf[0].find_const(root_ec))
        );

        let extracted = extract_greedy_dag_with(&bundle.graph, root_cls, |nodes| {
            spec.sum_nodes_to_cost(&bundle.node_works, nodes)
                .expect("sum_nodes_to_cost")
        })
        .expect("greedy extraction");
        let (native_work, _, native_extra, _) = sum_chosen_work(
            &bundle.graph,
            &bundle.node_works,
            &extracted.chosen_by_class,
            root_cls,
            false,
        )
        .expect("sum_chosen_work");
        let (checked_dag, chosen_orig_enode) = reconstruct_native_checked_dag(
            &sess.egraph,
            &bundle,
            root_cls,
            &extracted.chosen_by_class,
        )
        .expect("reconstruct CheckedDag");
        validate_checked_term_dag_with_spec(&checked_dag, &spec, None)
            .expect("native CheckedDag must pass boundary validator");
        // Verify factored form `a * (b + c)` saved one `TermBinary` (2 binary ops instead of 3).
        let binary_count = checked_dag
            .ops
            .iter()
            .filter(|&&op| op == CheckedOp::TermBinary)
            .count();
        assert_eq!(binary_count, 2, "expected factored a*(b+c) with 2 TermBinary ops");

        let mut emitter = CertEmitter::new(&sess.egraph);
        let goal = emitter
            .prove_enodes_equal(input_orig_enode, chosen_orig_enode)
            .expect("cert links input to chosen");
        let in_t = emitter.lower_enode(input_orig_enode);
        let out_t = emitter.lower_enode(chosen_orig_enode);
        let cert = emitter.finish(JudgmentKind::TermReorders, in_t, out_t, goal);
        assert!(cert.check_forward_pass());

        // 2. Compare exact total cost & total work against `egglog 3.0` (`saturate_and_extract_region`).
        let egg_input = RegionSaturationInput {
            region_program: r#"
                (set (reach) 126) (plain 0) (plain 1)
                (let a (TermLeaf 0)) (let b (TermLeaf 1)) (let c (TermLeaf 2))
                (let ab (TermBinary a "mul" b 0)) (let ac (TermBinary a "mul" c 0))
                (let root (TermBinary ab "add" ac 1))
                (set (rime_root "main") root)
                (set (shape a) (vec-of 64 64)) (set (dtype a) "float32") (set (log2_bound a) 4)
                (set (shape b) (vec-of 64 64)) (set (dtype b) "float32") (set (log2_bound b) 4)
                (set (shape c) (vec-of 64 64)) (set (dtype c) "float32") (set (log2_bound c) 4)
                (set (shape ab) (vec-of 64 64)) (set (dtype ab) "float32") (set (log2_bound ab) 4)
                (set (shape ac) (vec-of 64 64)) (set (dtype ac) "float32") (set (log2_bound ac) 4)
                (set (shape root) (vec-of 64 64)) (set (dtype root) "float32") (set (log2_bound root) 4)
            "#
            .into(),
            equations: 6,
            depth: 3,
            admitted_rulesets: vec!["identities".into(), "linear".into()],
            extra_rulesets: vec![],
            saturation: Saturation::new(64, 4).unwrap(),
        };
        let egg_out = saturate_and_extract_region(&egg_input, &spec, false, false, 0, 0)
            .expect("egglog region extraction");
        let egg_extracted = match egg_out {
            crate::engine::ExtractedRegionOutcome::Complete(res) => res,
            crate::engine::ExtractedRegionOutcome::NeedsExternalMilp { .. } => {
                panic!("greedy extraction must complete without MILP")
            }
        };
        assert_eq!(native_work.operations, egg_extracted.total_work.operations);
        assert_eq!(native_work.device_bytes, egg_extracted.total_work.device_bytes);
        assert_eq!(native_extra, egg_extracted.total_extra);
        assert_eq!(
            extracted.total_cost.levels[0].valued(),
            egg_extracted.total_cost.levels[0].valued()
        );
    }

    #[test]
    fn native_egraph_matches_egglog_on_stable_softmax_reduce_and_reuse() {
        use crate::egraph::session::{NativeSession, TypedArg};
        use crate::engine::Saturation;

        // Exercises `rs_facts` (`TermReduce` `vec-remove` shape propagation) + `rs_stable`
        // (`exp(x - (m + log(t))) == exp(x - m) / t` and `log(1 + y) == log1p(y)`).
        let run_native = || -> (NativeSession, u32, u32, u32, u32, u32, u32) {
            let mut s = NativeSession::new();
            let (x, xe) = s.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
            let (m, me) = s.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
            let (t, te) = s.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
            let (one, _) = s.intern_node(CtorId::TermLiteral, &[TypedArg::Int(0)]).unwrap();
            let (log_t, _) = s
                .intern_node(
                    CtorId::TermUnary,
                    &[TypedArg::Term(t), TypedArg::Str("log".into()), TypedArg::Int(0)],
                )
                .unwrap();
            let (m_plus_logt, _) = s
                .intern_node(
                    CtorId::TermBinary,
                    &[
                        TypedArg::Term(m),
                        TypedArg::Str("add".into()),
                        TypedArg::Term(log_t),
                        TypedArg::Int(1),
                    ],
                )
                .unwrap();
            let (diff, _) = s
                .intern_node(
                    CtorId::TermBinary,
                    &[
                        TypedArg::Term(x),
                        TypedArg::Str("sub".into()),
                        TypedArg::Term(m_plus_logt),
                        TypedArg::Int(2),
                    ],
                )
                .unwrap();
            let (root, root_enode) = s
                .intern_node(
                    CtorId::TermUnary,
                    &[TypedArg::Term(diff), TypedArg::Str("exp".into()), TypedArg::Int(3)],
                )
                .unwrap();
            let (reduced, _) = s
                .intern_node(
                    CtorId::TermReduce,
                    &[
                        TypedArg::Term(root),
                        TypedArg::Str("sum".into()),
                        TypedArg::IntVec(vec![1]),
                        TypedArg::Int(4),
                    ],
                )
                .unwrap();
            let (one_plus_r, _) = s
                .intern_node(
                    CtorId::TermBinary,
                    &[
                        TypedArg::Term(one),
                        TypedArg::Str("add".into()),
                        TypedArg::Term(reduced),
                        TypedArg::Int(1),
                    ],
                )
                .unwrap();
            let (log1p_root, log1p_orig) = s
                .intern_node(
                    CtorId::TermUnary,
                    &[
                        TypedArg::Term(one_plus_r),
                        TypedArg::Str("log".into()),
                        TypedArg::Int(0),
                    ],
                )
                .unwrap();

            s.set_fact(FuncId::Reach, &[], &TypedArg::Int(126)).unwrap();
            s.set_fact(FuncId::Stock, &[TypedArg::Str("div".into())], &TypedArg::Int(5))
                .unwrap();
            s.set_fact(FuncId::Stock, &[TypedArg::Str("log1p".into())], &TypedArg::Int(6))
                .unwrap();
            s.add_rel(RelId::Plain, &[TypedArg::Int(1)]).unwrap();
            s.add_rel(RelId::Plain, &[TypedArg::Int(2)]).unwrap();
            s.add_rel(RelId::Unit, &[TypedArg::Term(one)]).unwrap();
            for ec in [x, m, t] {
                s.set_fact(
                    FuncId::Shape,
                    &[TypedArg::Term(ec)],
                    &TypedArg::IntVec(vec![32, 64]),
                )
                .unwrap();
                s.set_fact(
                    FuncId::Dtype,
                    &[TypedArg::Term(ec)],
                    &TypedArg::Str("float32".into()),
                )
                .unwrap();
            }

            s.saturate_term_region(
                &["stable".into(), "reuse".into()],
                &[],
                10,
                4,
                Saturation::new(64, 4).unwrap(),
            )
            .expect("stable+reuse saturation");

            let (x_sub_m, _) = s
                .intern_node(
                    CtorId::TermBinary,
                    &[
                        TypedArg::Term(x),
                        TypedArg::Str("sub".into()),
                        TypedArg::Term(m),
                        TypedArg::Int(2),
                    ],
                )
                .unwrap();
            let (exp_sub, _) = s
                .intern_node(
                    CtorId::TermUnary,
                    &[TypedArg::Term(x_sub_m), TypedArg::Str("exp".into()), TypedArg::Int(3)],
                )
                .unwrap();
            let (div_form, div_enode) = s
                .intern_node(
                    CtorId::TermBinary,
                    &[
                        TypedArg::Term(exp_sub),
                        TypedArg::Str("div".into()),
                        TypedArg::Term(t),
                        TypedArg::Int(5),
                    ],
                )
                .unwrap();
            let (log1p_form, _) = s
                .intern_node(
                    CtorId::TermUnary,
                    &[
                        TypedArg::Term(reduced),
                        TypedArg::Str("log1p".into()),
                        TypedArg::Int(6),
                    ],
                )
                .unwrap();
            let _ = (xe, me, te, log1p_orig);
            (s, root, root_enode, div_form, div_enode, log1p_root, log1p_form)
        };

        let (s, root, root_enode, div_form, div_enode, log1p_root, log1p_form) = run_native();
        assert_eq!(
            s.egraph.uf[0].find_const(root),
            s.egraph.uf[0].find_const(div_form),
            "rs_stable must prove exp(x - (m + log(t))) == exp(x - m) / t"
        );
        assert_eq!(
            s.egraph.uf[0].find_const(log1p_root),
            s.egraph.uf[0].find_const(log1p_form),
            "rs_stable must prove log(1 + r) == log1p(r)"
        );
        // Verify read-only `NativePricingFacts` derived the reduced shape `[32]` via `vec-remove`.
        let facts = NativePricingFacts::from_egraph(&s.egraph);
        let log1p_cls = s.egraph.uf[0].find_const(log1p_root) as usize;
        assert_eq!(facts.term_shapes[log1p_cls].as_deref(), Some(&[32][..]));

        let mut emitter = CertEmitter::new(&s.egraph);
        let goal = emitter
            .prove_enodes_equal(root_enode, div_enode)
            .expect("proof forest must connect exp(x-(m+log(t))) to exp(x-m)/t");
        let in_t = emitter.lower_enode(root_enode);
        let out_t = emitter.lower_enode(div_enode);
        let cert = emitter.finish(JudgmentKind::TermReorders, in_t, out_t, goal);
        assert!(cert.check_forward_pass());

        let mut header = crate::rules::declare_term_language();
        crate::rules::facts_ruleset().write_egglog(&mut header);
        for rs in crate::engine::resolve_rulesets(&["stable".into(), "reuse".into()]).unwrap() {
            rs.write_egglog(&mut header);
        }
        let prog = r#"
            (set (reach) 126) (set (stock "div") 5) (set (stock "log1p") 6) (plain 1) (plain 2)
            (let x (TermLeaf 0)) (let m (TermLeaf 1)) (let t (TermLeaf 2)) (let one (TermLiteral 0))
            (unit one)
            (set (shape x) (vec-of 32 64)) (set (dtype x) "float32")
            (set (shape m) (vec-of 32 64)) (set (dtype m) "float32")
            (set (shape t) (vec-of 32 64)) (set (dtype t) "float32")
            (let root (TermUnary (TermBinary x "sub" (TermBinary m "add" (TermUnary t "log" 0) 1) 2) "exp" 3))
            (let red (TermReduce root "sum" (vec-of 1) 4))
            (let lp (TermUnary (TermBinary one "add" red 1) "log" 0))
            (run-schedule (repeat 4 (seq (saturate rs_facts) (run rs_stable) (saturate rs_facts) (run rs_reuse) (saturate rs_facts))))
            (check (= root (TermBinary (TermUnary (TermBinary x "sub" m 2) "exp" 3) "div" t 5)))
            (check (= lp (TermUnary red "log1p" 6)))
        "#;
        let run_egglog = || {
            let mut eg = crate::engine::EGraphSession::open(&header).expect("egglog init");
            eg.run_program(prog).expect("egglog stable+reuse check");
        };
        run_egglog();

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
            "NATIVE_EGRAPH_BENCH stable_reduce: native={}us egglog={}us speedup={:.2}x cert_steps={}",
            native_us,
            egglog_us,
            (egglog_us as f64) / (native_us.max(1) as f64),
            cert.steps.len()
        );
        assert!(
            native_us < egglog_us,
            "expected native stable_reduce ({native_us}us) faster than egglog ({egglog_us}us)"
        );
    }

    #[test]
    fn native_egraph_matches_egglog_on_scan_token_affine_and_excludes_form_of() {
        use crate::egraph::session::{NativeSession, TypedArg};
        use crate::engine::Saturation;

        assert!(CtorId::FormOf.to_checked_op().is_none());

        let run_native = || -> (NativeSession, u32, u32) {
            let mut s = NativeSession::new();
            let (h, _) = s.intern_node(CtorId::TokenState, &[]).unwrap();
            let (z, _) = s.intern_node(CtorId::TokenValue, &[TypedArg::Int(0)]).unwrap();
            let (a, _) = s.intern_node(CtorId::TokenValue, &[TypedArg::Int(1)]).unwrap();
            let (b, _) = s.intern_node(CtorId::TokenValue, &[TypedArg::Int(2)]).unwrap();
            let (exp_z, _) = s.intern_node(CtorId::TokenExp, &[TypedArg::Token(z)]).unwrap();
            let (sc, _) = s.intern_node(CtorId::TokenScalar, &[TypedArg::Token(exp_z)]).unwrap();
            let (decayed, _) = s
                .intern_node(CtorId::TokenTimes, &[TypedArg::Token(sc), TypedArg::Token(h)])
                .unwrap();
            let (col_a, _) = s.intern_node(CtorId::TokenColumn, &[TypedArg::Token(a)]).unwrap();
            let (row_b, _) = s.intern_node(CtorId::TokenRow, &[TypedArg::Token(b)]).unwrap();
            let (rank1, _) = s
                .intern_node(CtorId::TokenTimes, &[TypedArg::Token(col_a), TypedArg::Token(row_b)])
                .unwrap();
            let (t, _) = s
                .intern_node(CtorId::TokenPlus, &[TypedArg::Token(decayed), TypedArg::Token(rank1)])
                .unwrap();
            let (form_t, _) = s.intern_node(CtorId::FormOf, &[TypedArg::Token(t)]).unwrap();

            for v in [z, a, b] {
                s.add_rel(RelId::Free, &[TypedArg::Token(v)]).unwrap();
            }
            let scan_sets = builtin_scan_static_rulesets();
            s.saturate_rulesets(
                &[],
                &[("token_affine", &scan_sets["rs_token_affine"])],
                8,
                3,
                Saturation::new(64, 4).unwrap(),
            )
            .expect("token_affine saturation");

            let (expected_affine, _) = s
                .intern_node(
                    CtorId::AffineDecayed,
                    &[
                        TypedArg::Int(0),
                        TypedArg::Int(0),
                        TypedArg::Token(z),
                        TypedArg::Token(a),
                        TypedArg::Token(b),
                    ],
                )
                .unwrap();
            (s, form_t, expected_affine)
        };

        let (s, form_t, expected_affine) = run_native();
        assert_eq!(
            s.egraph.uf[2].find_const(form_t),
            s.egraph.uf[2].find_const(expected_affine),
            "rs_token_affine must recognize AffineDecayed from TokenPlus(decayed, rank1)"
        );
        // `FormOf` MUST NOT be counted as an extractable Affine constructor.
        assert_eq!(s.egraph.ctors[CtorId::FormOf as usize].alive_count, 1);
        assert_eq!(
            count_extractable_nodes(&s.egraph, Sort::Affine),
            s.egraph.ctors[CtorId::AffineDecayed as usize].alive_count,
            "FormOf must never enter extractable Affine nodes"
        );
        // Extract `AffineDecayed` directly to `CheckedDag` and verify through `validate_checked_token_dag`.
        let tok_bundle = build_native_token_affine_graph(&s.egraph, Some((Sort::Affine, form_t)))
            .expect("build native token/affine graph");
        let tok_root = tok_bundle.root_class.expect("affine root class");
        let tok_extracted =
            crate::extract::extract_greedy_dag(&tok_bundle.graph, tok_root).expect("greedy affine");
        let (tok_dag, _) = reconstruct_native_checked_dag(
            &s.egraph,
            &tok_bundle,
            tok_root,
            &tok_extracted.chosen_by_class,
        )
        .expect("reconstruct affine CheckedDag");
        assert_eq!(tok_dag.ops[tok_dag.root], CheckedOp::AffineDecayed);
        crate::validate::validate_checked_token_dag(&tok_dag)
            .expect("native Affine CheckedDag must pass token boundary validator");

        let mut header = crate::scan_rules::declare_token_language();
        crate::scan_rules::token_affine_ruleset(false).write_egglog(&mut header);
        let prog = r#"
            (let z (TokenValue 0)) (let a (TokenValue 1)) (let b (TokenValue 2))
            (free z) (free a) (free b)
            (let t (TokenPlus (TokenTimes (TokenScalar (TokenExp z)) (TokenState)) (TokenTimes (TokenColumn a) (TokenRow b))))
            (let f (form_of t))
            (run-schedule (repeat 4 (run rs_token_affine)))
            (check (= f (AffineDecayed 0 0 z a b)))
        "#;
        let run_egglog = || {
            let mut eg = crate::engine::EGraphSession::open(&header).expect("egglog init");
            eg.run_program(prog).expect("egglog token_affine check");
        };
        run_egglog();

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
            "NATIVE_EGRAPH_BENCH token_affine: native={}us egglog={}us speedup={:.2}x",
            native_us,
            egglog_us,
            (egglog_us as f64) / (native_us.max(1) as f64),
        );
        assert!(
            native_us < egglog_us,
            "expected native token_affine ({native_us}us) faster than egglog ({egglog_us}us)"
        );
    }
}
