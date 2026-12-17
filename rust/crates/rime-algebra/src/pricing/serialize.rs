//! Serialized `egraph_serialize::EGraph` adapter tables and graph builders (retired alongside
//! `egraph-serialize` once legacy callers finish cutover to `NativeEGraph`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_facts::FactsError;
use rime_facts::work::Work;

use super::{
    ChunkNodeView, ChunkPriceSpec, PriceSchedule, PricingNodeView, RegionPriceSpec,
    broadcast_shapes, chunk_node_work_and_extra_view, node_work_and_extra_view,
};
use crate::engine::AlgebraError;
use crate::extract::{ExtractGraph, MultiLevelCost};

/// Decoded e-graph fact tables extracted in one linear pass over `egraph_serialize::EGraph`.
#[derive(Debug, Default)]
pub struct EGraphFactTables {
    /// `eclass_str -> shape`
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// `eclass_str -> dtype_name`
    pub dtypes: BTreeMap<String, String>,
    /// `param_index -> dtype_name`
    pub param_dtypes: BTreeMap<i64, String>,
    /// `node_id_str -> i64 literal`
    pub int_lits: BTreeMap<String, i64>,
    /// `eclass_str -> i64 literal` (O(1) fallback for merged primitive classes)
    pub int_classes: BTreeMap<String, i64>,
    /// `node_id_str -> string literal (unescaped)`
    pub str_lits: BTreeMap<String, String>,
    /// `eclass_str -> string literal (unescaped)` (eliminates O(N^2) class scans)
    pub str_classes: BTreeMap<String, String>,
    /// `eclass_str -> vec of i64 literals`
    pub int_vecs: BTreeMap<String, Vec<i64>>,
    /// `node_id_str -> owning eclass_str`
    pub node_class: BTreeMap<String, String>,
    /// E-classes proven to read carried state (`(reads x) -> 1`, `carry.py`).
    pub reads_classes: BTreeSet<String>,
    /// Named root anchors (`(rime_root "name")`, `(rime_token_root "name")`, `(rime_chunk_root "name")`)
    /// mapping anchor name -> target e-class string.
    pub named_roots: BTreeMap<String, String>,
    /// `Chunk` row extents (`(rows_of x) -> i64`).
    pub rows_of: BTreeMap<String, i64>,
    /// `Chunk` column extents (`(columns_of x) -> i64`).
    pub columns_of: BTreeMap<String, i64>,
    /// `Chunk` e-classes proven to read entering state (`(stateful x) -> 1`).
    pub stateful_classes: BTreeSet<String>,
}

fn parse_i64_op(op: &str) -> Option<i64> {
    op.trim().parse::<i64>().ok()
}

fn parse_f64_op(op: &str) -> Option<f64> {
    let t = op.trim();
    let first = t.as_bytes().first().copied()?;
    if !(first.is_ascii_digit() || first == b'-' || first == b'+') {
        return None;
    }
    t.parse::<f64>().ok()
}

pub(crate) fn parse_string_op(op: &str) -> Option<String> {
    let trimmed = op.trim();
    if trimmed.len() < 2 || !trimmed.starts_with('"') || !trimmed.ends_with('"') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

/// Returns whether an e-graph node op is an extractable datatype/vector constructor or literal
/// (strictly excluding analysis/fact functions like `shape`, `dtype`, `log2_bound`, `stock`,
/// `reads`, `plain`, etc. so primitive e-classes never form spurious cycles into `Term` classes).
pub fn is_extractable_op(op: &str) -> bool {
    op.starts_with("Term")
        || op.starts_with("Token")
        || op.starts_with("Affine")
        || op.starts_with("Chunk")
        || op == "vec-of"
        || op == "vec-empty"
        || parse_i64_op(op).is_some()
        || parse_f64_op(op).is_some()
        || parse_string_op(op).is_some()
}

/// Extracts `shape`, `dtype`, `param_dtype`, `reads`, integer/string literals, and `vec-of`
/// integer vectors directly from `ser_eg` in strict O(V+E).
pub fn extract_fact_tables(ser_eg: &egraph_serialize::EGraph) -> EGraphFactTables {
    let mut tables = EGraphFactTables::default();

    // Pass 1: primitive literals, class caches, and node -> class map.
    for (nid, node) in &ser_eg.nodes {
        let nid_s = nid.to_string();
        let cls_s = node.eclass.to_string();
        tables.node_class.insert(nid_s.clone(), cls_s.clone());
        if node.children.is_empty() {
            if let Some(val) = parse_i64_op(&node.op) {
                tables.int_lits.insert(nid_s, val);
                tables.int_classes.entry(cls_s).or_insert(val);
            } else if let Some(text) = parse_string_op(&node.op) {
                tables.str_lits.insert(nid_s, text.clone());
                tables.str_classes.entry(cls_s).or_insert(text);
            }
        }
    }

    // Pass 2: integer vectors (`vec-of`, `vec-empty`).
    for node in ser_eg.nodes.values() {
        if node.op == "vec-empty" && node.children.is_empty() {
            tables
                .int_vecs
                .entry(node.eclass.to_string())
                .or_default();
        } else if node.op == "vec-of" {
            let mut vals = Vec::with_capacity(node.children.len());
            let mut all_ints = true;
            for ch in &node.children {
                let ch_s = ch.to_string();
                let resolved = tables.int_lits.get(&ch_s).copied().or_else(|| {
                    tables
                        .node_class
                        .get(&ch_s)
                        .and_then(|cls| tables.int_classes.get(cls).copied())
                });
                if let Some(v) = resolved {
                    vals.push(v);
                } else {
                    all_ints = false;
                    break;
                }
            }
            if all_ints {
                tables.int_vecs.insert(node.eclass.to_string(), vals);
            }
        }
    }

    // Pass 3: `shape`, `dtype`, `param_dtype`, and `reads` function rows in O(1) per row.
    for node in ser_eg.nodes.values() {
        let out_cls = node.eclass.to_string();
        if node.op == "shape" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(raw_dims) = tables.int_vecs.get(&out_cls)
            {
                let dims: Vec<usize> = raw_dims
                    .iter()
                    .map(|&d| if d < 0 { 0 } else { d as usize })
                    .collect();
                tables.shapes.insert(arg_cls.clone(), dims);
            }
        } else if node.op == "dtype" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(dt) = tables.str_classes.get(&out_cls)
            {
                tables.dtypes.insert(arg_cls.clone(), dt.clone());
            }
        } else if node.op == "param_dtype" && node.children.len() == 1 {
            let arg_s = node.children[0].to_string();
            let param_idx = tables.int_lits.get(&arg_s).copied().or_else(|| {
                tables
                    .node_class
                    .get(&arg_s)
                    .and_then(|c| tables.int_classes.get(c).copied())
            });
            if let Some(idx) = param_idx
                && let Some(dt) = tables.str_classes.get(&out_cls)
            {
                tables.param_dtypes.insert(idx, dt.clone());
            }
        } else if node.op == "reads"
            && node.children.len() == 1
            && tables.int_classes.get(&out_cls) == Some(&1)
            && let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
        {
            tables.reads_classes.insert(arg_cls.clone());
        } else if matches!(
            node.op.as_str(),
            "rime_root" | "rime_token_root" | "rime_chunk_root"
        ) && node.children.len() == 1
        {
            let arg_s = node.children[0].to_string();
            let root_name = tables.str_lits.get(&arg_s).or_else(|| {
                tables
                    .node_class
                    .get(&arg_s)
                    .and_then(|c| tables.str_classes.get(c))
            });
            if let Some(name) = root_name {
                tables.named_roots.insert(name.clone(), out_cls);
            }
        } else if node.op == "rows_of" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(&rows) = tables.int_classes.get(&out_cls)
            {
                tables.rows_of.insert(arg_cls.clone(), rows);
            }
        } else if node.op == "columns_of" && node.children.len() == 1 {
            if let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
                && let Some(&cols) = tables.int_classes.get(&out_cls)
            {
                tables.columns_of.insert(arg_cls.clone(), cols);
            }
        } else if node.op == "stateful"
            && node.children.len() == 1
            && tables.int_classes.get(&out_cls) == Some(&1)
            && let Some(arg_cls) = tables.node_class.get(&node.children[0].to_string())
        {
            tables.stateful_classes.insert(arg_cls.clone());
        }
    }

    // Pass 4: O(V+E) worklist shape propagation for any rewritten `Term` e-classes missing an
    // explicit `(shape ...)` row (multi-axis `TermReduce`, broadcasted `TermBinary`/`TermCompare`/
    // `TermSelect`/`TermClamp`, `TermUnary`, `TermConvert`), removing the 1-axis egglog cap so
    // downstream consumers of rewritten multi-axis reductions are always priced accurately.
    propagate_missing_term_shapes(ser_eg, &mut tables);

    tables
}

/// Derives missing `Term` e-class shapes in `O(V+E)` via an explicit dependency worklist.
fn propagate_missing_term_shapes(ser_eg: &egraph_serialize::EGraph, tables: &mut EGraphFactTables) {
    struct PendingShape<'a> {
        eclass: String,
        op: &'a str,
        operands: Vec<String>,
        reduce_axes: Option<Vec<i64>>,
    }

    let resolve_class = |nid: &egraph_serialize::NodeId, tables: &EGraphFactTables| -> Option<String> {
        tables.node_class.get(&nid.to_string()).cloned()
    };

    let mut pending: Vec<PendingShape<'_>> = Vec::new();
    for node in ser_eg.nodes.values() {
        let cls = node.eclass.to_string();
        if tables.shapes.contains_key(&cls) {
            continue;
        }
        let (operands, reduce_axes) = match node.op.as_str() {
            "TermUnary" | "TermConvert" if !node.children.is_empty() => {
                let Some(c0) = resolve_class(&node.children[0], tables) else {
                    continue;
                };
                (vec![c0], None)
            }
            "TermBinary" | "TermCompare" if node.children.len() >= 3 => {
                let (Some(c0), Some(c2)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                (vec![c0, c2], None)
            }
            "TermSelect" | "TermClamp" if node.children.len() >= 3 => {
                let (Some(c0), Some(c1), Some(c2)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[1], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                (vec![c0, c1, c2], None)
            }
            "TermReduce" if node.children.len() >= 3 => {
                let (Some(c0), Some(axes_cls)) = (
                    resolve_class(&node.children[0], tables),
                    resolve_class(&node.children[2], tables),
                ) else {
                    continue;
                };
                let Some(axes) = tables.int_vecs.get(&axes_cls).cloned() else {
                    continue;
                };
                (vec![c0], Some(axes))
            }
            _ => continue,
        };
        pending.push(PendingShape {
            eclass: cls,
            op: node.op.as_str(),
            operands,
            reduce_axes,
        });
    }

    if pending.is_empty() {
        return;
    }

    let mut waiting_on: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut ready: VecDeque<usize> = VecDeque::new();
    for (idx, item) in pending.iter().enumerate() {
        let mut all_known = true;
        for op_cls in &item.operands {
            if !tables.shapes.contains_key(op_cls) {
                all_known = false;
                waiting_on.entry(op_cls.clone()).or_default().push(idx);
            }
        }
        if all_known {
            ready.push_back(idx);
        }
    }

    while let Some(idx) = ready.pop_front() {
        let item = &pending[idx];
        if tables.shapes.contains_key(&item.eclass) {
            continue;
        }
        if !item.operands.iter().all(|c| tables.shapes.contains_key(c)) {
            continue;
        }
        let derived = match item.op {
            "TermUnary" | "TermConvert" => tables.shapes.get(&item.operands[0]).cloned(),
            "TermBinary" | "TermCompare" => {
                let (Some(s0), Some(s1)) = (
                    tables.shapes.get(&item.operands[0]),
                    tables.shapes.get(&item.operands[1]),
                ) else {
                    continue;
                };
                broadcast_shapes(&[s0.as_slice(), s1.as_slice()])
            }
            "TermSelect" | "TermClamp" => {
                let (Some(s0), Some(s1), Some(s2)) = (
                    tables.shapes.get(&item.operands[0]),
                    tables.shapes.get(&item.operands[1]),
                    tables.shapes.get(&item.operands[2]),
                ) else {
                    continue;
                };
                broadcast_shapes(&[s0.as_slice(), s1.as_slice(), s2.as_slice()])
            }
            "TermReduce" => {
                let (Some(src), Some(axes)) = (
                    tables.shapes.get(&item.operands[0]),
                    item.reduce_axes.as_ref(),
                ) else {
                    continue;
                };
                let rank = src.len();
                if !axes.iter().all(|&a| a >= 0 && (a as usize) < rank) {
                    continue;
                }
                let mut out = Vec::with_capacity(rank);
                for (ax, &dim) in src.iter().enumerate() {
                    if !axes.contains(&(ax as i64)) {
                        out.push(dim);
                    }
                }
                Some(out)
            }
            _ => None,
        };
        if let Some(shape) = derived {
            tables.shapes.insert(item.eclass.clone(), shape);
            if let Some(dependents) = waiting_on.remove(&item.eclass) {
                for dep_idx in dependents {
                    ready.push_back(dep_idx);
                }
            }
        }
    }
}

struct SerializedNodeView<'a> {
    node: &'a egraph_serialize::Node,
    tables: &'a EGraphFactTables,
}

impl<'a> PricingNodeView for SerializedNodeView<'a> {
    type ClassId = &'a str;

    fn op_name(&self) -> &str {
        self.node.op.as_str()
    }

    fn child_class(&self, idx: usize) -> Option<&'a str> {
        let nid = self.node.children.get(idx)?;
        self.tables
            .node_class
            .get(&nid.to_string())
            .map(String::as_str)
    }

    fn child_int(&self, idx: usize) -> Option<i64> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables.int_lits.get(&nid_s).copied().or_else(|| {
            self.tables
                .node_class
                .get(&nid_s)
                .and_then(|c| self.tables.int_classes.get(c).copied())
        })
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables
            .str_lits
            .get(&nid_s)
            .or_else(|| {
                self.tables
                    .node_class
                    .get(&nid_s)
                    .and_then(|c| self.tables.str_classes.get(c))
            })
            .map(String::as_str)
    }

    fn class_shape(&self, cls: &'a str) -> Option<&[usize]> {
        self.tables.shapes.get(cls).map(Vec::as_slice)
    }

    fn class_dtype(&self, cls: &'a str) -> Option<&str> {
        self.tables.dtypes.get(cls).map(String::as_str)
    }

    fn param_dtype(&self, param_idx: i64) -> Option<&str> {
        self.tables.param_dtypes.get(&param_idx).map(String::as_str)
    }
}

/// Computes `(Work, stable_risk_extra)` for one serialized e-graph node (`cost.work` + `cost.stable`).
pub fn node_work_and_extra(
    node: &egraph_serialize::Node,
    spec: &RegionPriceSpec,
    tables: &EGraphFactTables,
) -> Result<(Work, f64), FactsError> {
    let view = SerializedNodeView { node, tables };
    node_work_and_extra_view(&view, spec)
}

/// Shared single-source-of-truth builder converting an in-memory `egraph_serialize::EGraph` into
/// a filtered `ExtractGraph` (keeping ONLY extractable constructors/literals so non-constructor
/// analysis functions never pollute primitive e-classes with false cycles).
///
/// Also returns the dense `eclass_str -> class_id` mapping so callers can resolve multiple named
/// roots (`tables.named_roots`) or inspect `TermBundle` element classes without rebuilding.
pub fn build_extract_graph_with_map<F>(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    num_levels: usize,
    root_name: Option<&str>,
    mut cost_fn: F,
) -> Result<(ExtractGraph, Option<usize>, BTreeMap<String, usize>), String>
where
    F: FnMut(&egraph_serialize::Node, usize) -> MultiLevelCost,
{
    let mut class_map: BTreeMap<String, usize> = BTreeMap::new();
    for node in ser_eg.nodes.values() {
        if is_extractable_op(&node.op) {
            class_map.entry(node.eclass.to_string()).or_insert(0);
        }
    }
    for (idx, val) in class_map.values_mut().enumerate() {
        *val = idx;
    }

    let num_classes = class_map.len();
    let mut graph = ExtractGraph::new(num_classes, num_levels);

    // Natural `(prefix, numeric_row_id)` sort preserves egglog's creation order deterministically
    // so original written terms (`TermBinary-2`) always precede later rewritten terms (`TermBinary-10`)
    // on exact-cost ties instead of ASCII-sorting `"10"` before `"2"`.
    fn natural_node_id_key(s: &str) -> (&str, u64, &str) {
        if let Some((prefix, suffix)) = s.rsplit_once('-')
            && let Ok(num) = suffix.parse::<u64>()
        {
            return (prefix, num, "");
        }
        (s, u64::MAX, s)
    }

    let mut ordered: Vec<(String, &egraph_serialize::Node)> = ser_eg
        .nodes
        .iter()
        .filter(|(_, node)| is_extractable_op(&node.op))
        .map(|(nid, node)| (nid.to_string(), node))
        .collect();
    ordered.sort_by(|a, b| natural_node_id_key(&a.0).cmp(&natural_node_id_key(&b.0)));

    let mut bundle_class: Option<usize> = None;
    for (_, node) in ordered {
        let owner = class_map[&node.eclass.to_string()];
        let mut children = Vec::with_capacity(node.children.len());
        let mut has_non_extractable_vec_child = false;
        for ch_nid in &node.children {
            let ch_nid_s = ch_nid.to_string();
            let Some(ch_cls_s) = tables.node_class.get(&ch_nid_s) else {
                return Err(format!(
                    "unresolved child node {ch_nid_s:?} in extractable op {:?}",
                    node.op
                ));
            };
            let Some(&ch_cls) = class_map.get(ch_cls_s) else {
                if node.op == "vec-of" {
                    has_non_extractable_vec_child = true;
                    break;
                }
                return Err(format!(
                    "unresolved child eclass {ch_cls_s:?} (node {ch_nid_s:?}) in extractable op {:?}",
                    node.op
                ));
            };
            children.push(ch_cls);
        }
        if has_non_extractable_vec_child {
            continue;
        }
        if node.op == "TermBundle" {
            bundle_class = Some(owner);
        }
        let cost = cost_fn(node, children.len());
        graph.add_node(owner, node.op.as_str(), children, cost);
    }

    // Strict root resolution: when an explicit `root_name` is requested, NEVER silently substitute
    // `"main"` or another bundle if that named root is absent!
    let root_class = if let Some(req) = root_name {
        let cls_s = tables
            .named_roots
            .get(req)
            .ok_or_else(|| format!("requested root {req:?} not found in e-graph"))?;
        let &cls = class_map
            .get(cls_s)
            .ok_or_else(|| format!("requested root {req:?} class {cls_s:?} is not extractable"))?;
        Some(cls)
    } else {
        tables
            .named_roots
            .get("main")
            .and_then(|cls_s| class_map.get(cls_s).copied())
            .or(bundle_class)
            .or_else(|| {
                ser_eg
                    .root_eclasses
                    .first()
                    .and_then(|r| class_map.get(&r.to_string()).copied())
            })
    };

    Ok((graph, root_class, class_map))
}

/// Convenience wrapper preserving the 3-tuple `(graph, root_class, num_classes)` signature.
pub fn build_extract_graph_with<F>(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    num_levels: usize,
    cost_fn: F,
) -> Result<(ExtractGraph, Option<usize>, usize), String>
where
    F: FnMut(&egraph_serialize::Node, usize) -> MultiLevelCost,
{
    let (graph, root_class, class_map) =
        build_extract_graph_with_map(ser_eg, tables, num_levels, None, cost_fn)?;
    Ok((graph, root_class, class_map.len()))
}

/// Returns the ordered element e-classes inside a `TermBundle`'s `vec-of` child
/// (used by `dew.algebra.error` for per-root variant enumeration).
pub fn bundle_element_classes(graph: &ExtractGraph, bundle_root: usize) -> Vec<usize> {
    for &nid in &graph.class_nodes[bundle_root] {
        let node = &graph.nodes[nid];
        if node.op == "TermBundle"
            && let Some(&vec_cls) = node.children.first()
        {
            for &vnid in &graph.class_nodes[vec_cls] {
                let vnode = &graph.nodes[vnid];
                if vnode.op == "vec-of" {
                    return vnode.children.clone();
                }
                if vnode.op == "vec-empty" {
                    return Vec::new();
                }
            }
        }
    }
    Vec::new()
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates, also recording each extract node's `(Work, reads_state, extra)` for exact DAG work
/// aggregation (`sum_chosen_work`).
#[allow(clippy::type_complexity)]
pub fn build_priced_extract_graph_with_works(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<
    (
        ExtractGraph,
        Option<usize>,
        BTreeMap<String, usize>,
        Vec<(Work, bool, f64)>,
    ),
    String,
> {
    spec.validate_dtypes()?;
    let mut node_works = Vec::new();
    let mut failed = None;
    let (graph, root_class, class_map) = build_extract_graph_with_map(
        ser_eg,
        tables,
        spec.num_levels(),
        root_name,
        |node, _arity| {
            let (done, extra) = match node_work_and_extra(node, spec, tables) {
                Ok(priced) => priced,
                Err(err) => {
                    failed.get_or_insert(err);
                    return MultiLevelCost::unpayable();
                }
            };
            let reads_state = spec.schedule == PriceSchedule::Carry
                && node.children.iter().any(|ch_nid| {
                    tables
                        .node_class
                        .get(&ch_nid.to_string())
                        .is_some_and(|cls| tables.reads_classes.contains(cls))
                });
            let cost = spec.work_to_cost(&done, extra, reads_state);
            node_works.push((done, reads_state, extra));
            cost
        },
    )?;
    failed.map_or(Ok(()), |err| Err(err.to_string()))?;
    Ok((graph, root_class, class_map, node_works))
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates (zero Python callbacks, zero non-constructor fact pollution).
pub fn build_priced_extract_graph_for_root(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<(ExtractGraph, Option<usize>, BTreeMap<String, usize>), String> {
    let (graph, root_class, class_map, _works) =
        build_priced_extract_graph_with_works(ser_eg, tables, spec, root_name)?;
    Ok((graph, root_class, class_map))
}

/// Builds a priced `ExtractGraph` directly from `ser_eg` using `rime-facts` `Work` and schedule
/// rates (zero Python callbacks, zero non-constructor fact pollution).
pub fn build_priced_extract_graph(
    ser_eg: &egraph_serialize::EGraph,
    spec: &RegionPriceSpec,
) -> Result<(ExtractGraph, Option<usize>, usize), String> {
    let tables = extract_fact_tables(ser_eg);
    let (graph, root_class, class_map) =
        build_priced_extract_graph_for_root(ser_eg, &tables, spec, None)?;
    Ok((graph, root_class, class_map.len()))
}

struct SerializedChunkNodeView<'a> {
    node: &'a egraph_serialize::Node,
    tables: &'a EGraphFactTables,
}

impl<'a> ChunkNodeView for SerializedChunkNodeView<'a> {
    fn op_name(&self) -> &str {
        self.node.op.as_str()
    }

    fn child_shape(&self, idx: usize) -> (usize, usize) {
        let Some(nid) = self.node.children.get(idx) else {
            return (0, 0);
        };
        let Some(cls) = self.tables.node_class.get(&nid.to_string()) else {
            return (0, 0);
        };
        let r = self.tables.rows_of.get(cls).copied().unwrap_or(0).max(0) as usize;
        let c = self.tables.columns_of.get(cls).copied().unwrap_or(0).max(0) as usize;
        (r, c)
    }

    fn child_str(&self, idx: usize) -> Option<&str> {
        let nid_s = self.node.children.get(idx)?.to_string();
        self.tables
            .str_lits
            .get(&nid_s)
            .or_else(|| {
                self.tables
                    .node_class
                    .get(&nid_s)
                    .and_then(|c| self.tables.str_classes.get(c))
            })
            .map(String::as_str)
    }

    fn child_stateful(&self, idx: usize) -> bool {
        self.node
            .children
            .get(idx)
            .and_then(|nid| self.tables.node_class.get(&nid.to_string()))
            .is_some_and(|cls| self.tables.stateful_classes.contains(cls))
    }
}

/// Prices a single `Chunk` e-graph node (`linear_scan._work` + `marginal` infinities).
pub fn chunk_node_work_and_extra(
    node: &egraph_serialize::Node,
    spec: &ChunkPriceSpec,
    tables: &EGraphFactTables,
) -> Result<(Work, f64), AlgebraError> {
    let view = SerializedChunkNodeView { node, tables };
    chunk_node_work_and_extra_view(&view, spec)
}

/// Builds a priced `ExtractGraph` for a `Chunk` e-graph AND returns per-node `(Work, extra)` so
/// `linear_scan.derive` uses one shared reachable-DAG objective across greedy/B&B/MILP and
/// computes exact critical-path `span` (`linear_scan._priced`) directly.
#[allow(clippy::type_complexity)]
pub fn build_priced_chunk_graph(
    ser_eg: &egraph_serialize::EGraph,
    tables: &EGraphFactTables,
    spec: &ChunkPriceSpec,
    root_name: Option<&str>,
) -> Result<(ExtractGraph, Option<usize>, Vec<(Work, f64)>), String> {
    let mut node_works: Vec<(Work, f64)> = Vec::new();
    let mut failed = None;
    let (graph, root_class, _map) =
        build_extract_graph_with_map(ser_eg, tables, 2, root_name, |node, _arity| {
            match chunk_node_work_and_extra(node, spec, tables) {
                Ok((done, extra)) => {
                    node_works.push((done.clone(), extra));
                    spec.work_to_cost(&done, extra)
                }
                Err(err) => {
                    failed.get_or_insert(err);
                    MultiLevelCost::unpayable()
                }
            }
        })?;
    failed.map_or(Ok(()), |err| Err(err.to_string()))?;
    Ok((graph, root_class, node_works))
}
