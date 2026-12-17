//! Native Rust DAG extraction (`greedy-dag` + exact multi-level DAG solver) over dense e-graphs.
//!
//! Replaces `dew.algebra.extract` Python loops and per-e-node `DagCostModel` callbacks with
//! zero-callback dense arena extraction priced directly by `rime-facts::Work` (`Fused`/`Walk`),
//! reusing `rime_canon::cert::tarjan_reachable` for SCC cycle detection.

mod exact;

pub use exact::*;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_canon::cert::{GraphView, tarjan_reachable};
use rime_facts::exact::ExactSum;
use rime_facts::work::{FusedSchedule, PricedTarget, WalkSchedule, Work};

/// Relative slack matching `extract.FEASIBLE` (1e-6) for lexicographic level bounds.
pub const FEASIBLE_SLACK: f64 = 1e-6;

/// One lexicographic level of a DAG's price (`extract.Level`):
/// `valued = max(summed..., peak) + added`.
#[derive(Debug, Clone, PartialEq)]
pub struct Level {
    pub summed: Vec<f64>,
    pub peak: f64,
    pub added: f64,
}

impl Default for Level {
    fn default() -> Self {
        Self {
            summed: Vec::new(),
            peak: 0.0,
            added: 0.0,
        }
    }
}

impl Level {
    pub fn new(summed: Vec<f64>, peak: f64, added: f64) -> Self {
        Self { summed, peak, added }
    }

    /// Scalar value of this level: `max(summed..., peak) + added`.
    pub fn valued(&self) -> f64 {
        let best = match self.summed.as_slice() {
            [] => self.peak,
            [v] => {
                if *v > self.peak {
                    *v
                } else {
                    self.peak
                }
            }
            [a, b] => {
                let mut m = self.peak;
                if *a > m {
                    m = *a;
                }
                if *b > m {
                    m = *b;
                }
                m
            }
            slice => {
                let mut m = self.peak;
                for &v in slice {
                    if v > m {
                        m = v;
                    }
                }
                m
            }
        };
        best + self.added
    }

    /// Parallel composition of two levels (elementwise summed pieces, max peak, summed added).
    pub fn add_level(&self, other: &Self) -> Self {
        let len = self.summed.len().max(other.summed.len());
        let mut summed = Vec::with_capacity(len);
        for i in 0..len {
            let a = self.summed.get(i).copied().unwrap_or(0.0);
            let b = other.summed.get(i).copied().unwrap_or(0.0);
            summed.push(a + b);
        }
        Self {
            summed,
            peak: self.peak.max(other.peak),
            added: self.added + other.added,
        }
    }
}

/// Multi-level lexicographic price composed additively over unique chosen e-nodes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultiLevelCost {
    pub levels: Vec<Level>,
}

impl MultiLevelCost {
    /// A cost no other is dearer than: +∞ at its first level.
    pub fn unpayable() -> Self {
        Self {
            levels: vec![Level::new(Vec::new(), f64::INFINITY, 0.0)],
        }
    }

    pub fn zero(num_levels: usize) -> Self {
        Self {
            levels: vec![Level::default(); num_levels],
        }
    }

    /// Builds the 2-level `Fused` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_fused(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = FusedSchedule { facts: target };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Builds the 2-level `Walk` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_walk(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = WalkSchedule { facts: target };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Concatenates two multi-level costs (e.g. `carry.Priced`: sequential levels then parallel).
    pub fn concat(&self, other: &Self) -> Self {
        let mut levels = Vec::with_capacity(self.levels.len() + other.levels.len());
        levels.extend(self.levels.iter().cloned());
        levels.extend(other.levels.iter().cloned());
        Self { levels }
    }

    /// Composes two costs over disjoint sets of chosen e-nodes.
    pub fn add_cost(&self, other: &Self) -> Self {
        let len = self.levels.len().max(other.levels.len());
        let mut levels = Vec::with_capacity(len);
        for i in 0..len {
            let a = self.levels.get(i).cloned().unwrap_or_default();
            let b = other.levels.get(i).cloned().unwrap_or_default();
            levels.push(a.add_level(&b));
        }
        Self { levels }
    }

    /// Exact lexicographic comparison of valued levels.
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        let len = self.levels.len().max(other.levels.len());
        for i in 0..len {
            let a = self.levels.get(i).map_or(0.0, Level::valued);
            let b = other.levels.get(i).map_or(0.0, Level::valued);
            if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
                continue;
            }
            if a < b {
                return Ordering::Less;
            }
            if a > b {
                return Ordering::Greater;
            }
        }
        Ordering::Equal
    }

    /// Whether `self` is strictly dearer than `optimum` beyond `FEASIBLE_SLACK` (`extract._dearer`).
    ///
    /// Guarantees `self.is_dearer_than(optimum) => self.cmp_exact(optimum) == Ordering::Greater`
    /// across ALL finite and infinite `f64` values, including differences smaller than `FEASIBLE_SLACK`:
    /// if `self` is strictly cheaper at level `i` (`ours < theirs`), it immediately returns `false`
    /// rather than treating level `i` as a tie and deferring to a higher tiebreak level.
    pub fn is_dearer_than(&self, optimum: &Self) -> bool {
        let len = self.levels.len().max(optimum.levels.len());
        for i in 0..len {
            let ours = self.levels.get(i).map_or(0.0, Level::valued);
            let theirs = optimum.levels.get(i).map_or(0.0, Level::valued);
            if ours.is_infinite()
                && theirs.is_infinite()
                && ours.is_sign_positive() == theirs.is_sign_positive()
            {
                continue;
            }
            if ours > theirs + FEASIBLE_SLACK * theirs.abs() {
                return true;
            }
            if ours < theirs {
                return false;
            }
        }
        false
    }
}

/// One candidate e-node in the dense extraction graph.
#[derive(Debug, Clone)]
pub struct ExtractNode {
    pub id: usize,
    pub owner: usize,
    pub op: String,
    /// Ordered child class indices (may contain duplicates matching positional arguments).
    pub children: Vec<usize>,
    /// Unique child class indices in first-seen order (used for DAG constraints).
    pub unique_children: Vec<usize>,
    pub cost: MultiLevelCost,
}

/// Dense integer-indexed extraction graph built directly from an in-memory e-graph.
#[derive(Debug, Clone)]
pub struct ExtractGraph {
    pub num_classes: usize,
    pub nodes: Vec<ExtractNode>,
    pub class_nodes: Vec<Vec<usize>>,
    pub num_levels: usize,
    class_sizes: Vec<usize>,
    max_class_size: usize,
    max_arity: usize,
    max_level_width: usize,
    /// `true` iff every edge `(owner -> child)` satisfies `child > owner` (guarantees acyclicity).
    strictly_ordered_dag: bool,
    level_widths: Vec<usize>,
    level_has_added: Vec<bool>,
}

impl ExtractGraph {
    pub fn new(num_classes: usize, num_levels: usize) -> Self {
        Self::with_capacity(num_classes, 0, num_levels)
    }

    pub fn with_capacity(num_classes: usize, node_capacity: usize, num_levels: usize) -> Self {
        let mut class_nodes = Vec::with_capacity(num_classes);
        for _ in 0..num_classes {
            class_nodes.push(Vec::new());
        }
        Self {
            num_classes,
            nodes: Vec::with_capacity(node_capacity),
            class_nodes,
            num_levels,
            class_sizes: vec![0usize; num_classes],
            max_class_size: 0,
            max_arity: 0,
            max_level_width: 0,
            strictly_ordered_dag: true,
            level_widths: vec![0usize; num_levels],
            level_has_added: vec![false; num_levels],
        }
    }

    pub fn add_node(
        &mut self,
        owner: usize,
        op: impl Into<String>,
        children: Vec<usize>,
        cost: MultiLevelCost,
    ) -> usize {
        assert!(owner < self.num_classes, "owner class out of bounds");
        for (lvl_idx, lvl) in cost.levels.iter().enumerate() {
            if lvl_idx < self.num_levels {
                if lvl.summed.len() > self.level_widths[lvl_idx] {
                    self.level_widths[lvl_idx] = lvl.summed.len();
                }
                if lvl.summed.len() > self.max_level_width {
                    self.max_level_width = lvl.summed.len();
                }
                if lvl.added != 0.0 || lvl.added.is_nan() {
                    self.level_has_added[lvl_idx] = true;
                }
            }
        }
        let mut unique_children = Vec::with_capacity(children.len());
        if children.len() <= 8 {
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if !exact::contains_usize(&unique_children, c) {
                    unique_children.push(c);
                }
            }
        } else {
            let mut seen = BTreeSet::new();
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if seen.insert(c) {
                    unique_children.push(c);
                }
            }
        }
        if unique_children.len() > self.max_arity {
            self.max_arity = unique_children.len();
        }
        for &c in &unique_children {
            if c <= owner {
                self.strictly_ordered_dag = false;
            }
        }
        let id = self.nodes.len();
        self.nodes.push(ExtractNode {
            id,
            owner,
            op: op.into(),
            children,
            unique_children,
            cost,
        });
        self.class_nodes[owner].push(id);
        self.class_sizes[owner] += 1;
        if self.class_sizes[owner] > self.max_class_size {
            self.max_class_size = self.class_sizes[owner];
        }
        id
    }

    /// Breadth-first list of classes reachable from `root`, `root` first.
    pub fn reachable_classes(&self, root: usize) -> Vec<usize> {
        let mut seen = vec![false; self.num_classes];
        let mut order = Vec::new();
        let mut q = VecDeque::new();
        seen[root] = true;
        q.push_back(root);
        while let Some(cls) = q.pop_front() {
            order.push(cls);
            for &nid in &self.class_nodes[cls] {
                for &child in &self.nodes[nid].unique_children {
                    if !seen[child] {
                        seen[child] = true;
                        q.push_back(child);
                    }
                }
            }
        }
        order
    }

    /// Computes cyclic SCC ids over reachable classes using `rime_canon::cert::tarjan_reachable`.
    /// Returns `map[class_id] = Some(scc_id)` for classes belonging to a cycle (size > 1 or self-loop).
    pub fn cyclic_class_sccs(&self, root: usize) -> BTreeMap<usize, u32> {
        let n = self.num_classes;
        let kinds = vec![0u8; n];
        let payload_starts = vec![0usize; n];
        let payload_ends = vec![0usize; n];
        let payloads: Vec<u8> = Vec::new();
        let mut edge_starts = vec![0usize; n];
        let mut edge_ends = vec![0usize; n];
        let mut edges = Vec::new();
        let mut has_self_loop = vec![false; n];

        let mut seen_stamp = vec![0usize; n];
        for cls in 0..n {
            edge_starts[cls] = edges.len();
            let stamp = cls + 1;
            for &nid in &self.class_nodes[cls] {
                for &ch in &self.nodes[nid].unique_children {
                    if ch == cls {
                        has_self_loop[cls] = true;
                    }
                    if seen_stamp[ch] != stamp {
                        seen_stamp[ch] = stamp;
                        edges.push(ch as u32);
                    }
                }
            }
            edge_ends[cls] = edges.len();
        }

        let view = GraphView {
            kinds: &kinds,
            payload_starts: &payload_starts,
            payload_ends: &payload_ends,
            payloads: &payloads,
            edge_starts: &edge_starts,
            edge_ends: &edge_ends,
            edges: &edges,
        };
        let tarjan = tarjan_reachable(&view, root);
        let mut cyclic = BTreeMap::new();
        for scc_idx in 0..tarjan.scc_count() {
            let members = tarjan.scc_slice(scc_idx);
            let is_cycle = members.len() > 1
                || (members.len() == 1 && has_self_loop[members[0]]);
            if is_cycle {
                for &cls in members {
                    cyclic.insert(cls, scc_idx as u32);
                }
            }
        }
        cyclic
    }

    /// Evaluates the exact order-independent deduplicated DAG cost of `chosen_nodes` using
    /// `ExactSum` (guaranteeing exact subset monotonicity for branch-and-bound lower bounds).
    pub fn price_chosen(&self, chosen_nodes: &[usize]) -> MultiLevelCost {
        assert!(
            chosen_nodes.len() <= self.nodes.len(),
            "deduplicated DAG selection cannot exceed total node count"
        );
        let mut level_offsets = vec![0usize; self.num_levels + 1];
        let mut total_summed = 0usize;
        for lvl_idx in 0..self.num_levels {
            level_offsets[lvl_idx] = total_summed;
            total_summed += self.level_widths[lvl_idx];
        }
        level_offsets[self.num_levels] = total_summed;
        let mut summed_acc = vec![ExactSum::new(); total_summed];
        let mut peaks = vec![0.0f64; self.num_levels];
        let mut added_acc = vec![ExactSum::new(); self.num_levels];
        let node_cap = self.nodes.len();
        let mut ci = 0usize;
        while ci < node_cap && ci < chosen_nodes.len() {
            let nid = chosen_nodes[ci];
            let cost = &self.nodes[nid].cost;
            for lvl_idx in 0..self.num_levels {
                if lvl_idx >= cost.levels.len() {
                    break;
                }
                let lvl = &cost.levels[lvl_idx];
                let base = level_offsets[lvl_idx];
                let width = self.level_widths[lvl_idx];
                let mut s_idx = 0usize;
                while s_idx < width && s_idx < lvl.summed.len() {
                    summed_acc[base + s_idx].add(lvl.summed[s_idx]);
                    s_idx += 1;
                }
                if lvl.peak > peaks[lvl_idx] {
                    peaks[lvl_idx] = lvl.peak;
                }
                if self.level_has_added[lvl_idx] {
                    added_acc[lvl_idx].add(lvl.added);
                }
            }
            ci += 1;
        }
        let mut levels = Vec::with_capacity(self.num_levels);
        for lvl_idx in 0..self.num_levels {
            let start = level_offsets[lvl_idx];
            let end = level_offsets[lvl_idx + 1];
            let width = end - start;
            let summed = if width == 0 {
                Vec::new()
            } else if width == 1 {
                vec![summed_acc[start].finish()]
            } else {
                let mut v = Vec::with_capacity(width);
                for acc in &summed_acc[start..end] {
                    v.push(acc.finish());
                }
                v
            };
            let added = if self.level_has_added[lvl_idx] {
                added_acc[lvl_idx].finish()
            } else {
                0.0
            };
            levels.push(Level::new(summed, peaks[lvl_idx], added));
        }
        MultiLevelCost { levels }
    }
}

/// Output of DAG extraction (greedy or exact).
#[derive(Debug, Clone)]
pub struct ExtractionResult {
    /// Selected node ID per chosen class (`chosen_by_class[class] = Some(node_id)`).
    pub chosen_by_class: BTreeMap<usize, usize>,
    /// Sorted unique chosen node IDs reachable from `root`.
    pub chosen_nodes: Vec<usize>,
    /// Total deduplicated multi-level cost of `chosen_nodes`.
    pub total_cost: MultiLevelCost,
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied DAG cost aggregation
/// over `(chosen_by_class, chosen_nodes)` (allowing dependency-aware objectives such as chunk
/// critical-path span to share ONE exact price across greedy, B&B, MILP, and reporting).
pub fn extract_greedy_dag_with_choices<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_dag: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&BTreeMap<usize, usize>, &[usize], usize) -> MultiLevelCost,
{
    #[derive(Clone)]
    struct ClassChoice {
        /// Sorted unique `(class_id, node_id)` pairs in the extracted DAG rooted at this class.
        dag: Vec<(usize, usize)>,
        cost: MultiLevelCost,
    }

    let reachable = graph.reachable_classes(root);
    let mut is_reach = vec![false; graph.num_classes];
    for &c in &reachable {
        is_reach[c] = true;
    }

    let mut best: Vec<Option<ClassChoice>> = vec![None; graph.num_classes];
    let mut scratch_nodes: Vec<usize> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &cls in &reachable {
            for &nid in &graph.class_nodes[cls] {
                let node = &graph.nodes[nid];
                // Skip self-loop nodes and nodes with unsettled children.
                if node.unique_children.contains(&cls) {
                    continue;
                }
                if !node
                    .unique_children
                    .iter()
                    .all(|&ch| best[ch].is_some())
                {
                    continue;
                }
                // Merge child DAGs, rejecting any cycle or conflicting choice on a shared class.
                let mut merged: BTreeMap<usize, usize> = BTreeMap::new();
                merged.insert(cls, nid);
                let mut valid = true;
                for &ch in &node.unique_children {
                    if let Some(ch_best) = &best[ch] {
                        for &(sub_cls, sub_nid) in &ch_best.dag {
                            if sub_cls == cls {
                                // Child transitively depends on `cls`: cycle!
                                valid = false;
                                break;
                            }
                            // In greedy-dag, if two branches pick different nodes for a shared
                            // class, keep the deterministic first/canonical entry; check cycle-free.
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                        if !valid {
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                // Verify merged choices form a cycle-free DAG rooted at `cls` AND prune any
                // unreachable orphan classes left over from conflicting shared-class overrides.
                let Some(pruned) = prune_and_check_acyclic(graph, cls, &merged) else {
                    continue;
                };
                scratch_nodes.clear();
                scratch_nodes.extend(pruned.values().copied());
                let total = price_dag(&pruned, &scratch_nodes, cls);
                let take = match &best[cls] {
                    None => true,
                    Some(prev) => total.cmp_exact(&prev.cost) == Ordering::Less,
                };
                if take {
                    best[cls] = Some(ClassChoice {
                        dag: pruned.into_iter().collect(),
                        cost: total,
                    });
                    changed = true;
                }
            }
        }
    }

    let root_best = best[root].as_ref()?;
    let chosen_by_class: BTreeMap<usize, usize> = root_best.dag.iter().copied().collect();
    let mut chosen_nodes: Vec<usize> = chosen_by_class.values().copied().collect();
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = price_dag(&chosen_by_class, &chosen_nodes, root);
    Some(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    })
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied node-set cost aggregation.
pub fn extract_greedy_dag_with<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_nodes: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&[usize]) -> MultiLevelCost,
{
    extract_greedy_dag_with_choices(graph, root, |_, nodes, _| price_nodes(nodes))
}

/// Sorts and deduplicates node indices in canonical ascending order, using an inline insertion
/// sort for small DAGs (`<= 8` nodes) to avoid std `driftsort` overhead on tiny selections.
pub(super) fn sort_unique_nodes(nodes: &mut Vec<usize>) {
    if nodes.len() <= 8 {
        for i in 1..nodes.len() {
            let mut j = i;
            while j > 0 && nodes[j - 1] > nodes[j] {
                nodes.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut write = 0usize;
        for read in 0..nodes.len() {
            if write == 0 || nodes[read] != nodes[write - 1] {
                nodes[write] = nodes[read];
                write += 1;
            }
        }
        nodes.truncate(write);
    } else {
        nodes.sort_unstable();
        nodes.dedup();
    }
}

/// Native Rust `greedy-dag` fixed-point extractor (zero callbacks, prices shared nodes once).
pub fn extract_greedy_dag(graph: &ExtractGraph, root: usize) -> Option<ExtractionResult> {
    extract_greedy_dag_with(graph, root, |nodes| graph.price_chosen(nodes))
}

/// Dense, allocation-minimal 3-color iterative DFS cycle check over functional class->children choices
/// (Aeneas-extractable pure safe sequential core). Returns `Some(visited_mask)` of classes reachable
/// from `root` iff the induced subgraph is acyclic, or `None` if a cycle is encountered.
pub fn check_acyclic_dense(
    num_classes: usize,
    root: usize,
    children_of: &[&[usize]],
    present: &[bool],
) -> Option<Vec<bool>> {
    if root >= num_classes || !present[root] {
        return None;
    }
    // 0 = unvisited, 1 = on stack, 2 = done.
    // Every class is pushed at most once (when `color[ch] == 0`), so fixed-length arrays of size
    // `num_classes` hold the entire DFS stack with zero dynamic growth.
    let mut color = vec![0u8; num_classes];
    let mut stack_cls = vec![0usize; num_classes];
    let mut stack_idx = vec![0usize; num_classes];
    color[root] = 1;
    stack_cls[0] = root;
    stack_idx[0] = 0;
    let mut sp = 1usize;

    while sp > 0 {
        let top = sp - 1;
        let cur_cls = stack_cls[top];
        if !present[cur_cls] {
            return None;
        }
        let children = children_of[cur_cls];
        let idx = stack_idx[top];
        if idx < children.len() {
            let ch = children[idx];
            stack_idx[top] = idx + 1;
            if ch >= num_classes || !present[ch] {
                return None;
            }
            match color[ch] {
                1 => return None, // back-edge -> cycle
                0 => {
                    color[ch] = 1;
                    if sp >= num_classes {
                        return None;
                    }
                    stack_cls[sp] = ch;
                    stack_idx[sp] = 0;
                    sp += 1;
                }
                _ => {}
            }
        } else {
            color[cur_cls] = 2;
            sp -= 1;
        }
    }
    let mut reachable = vec![false; num_classes];
    for i in 0..num_classes {
        reachable[i] = color[i] == 2;
    }
    Some(reachable)
}

/// Checks acyclicity of a class->node assignment starting at `root` (3-color iterative DFS)
/// and returns the minimal pruned map containing ONLY classes reachable from `root`.
pub(crate) fn prune_and_check_acyclic(
    graph: &ExtractGraph,
    root: usize,
    choices: &BTreeMap<usize, usize>,
) -> Option<BTreeMap<usize, usize>> {
    let n = graph.num_classes;
    let mut present = vec![false; n];
    let mut children_of: Vec<&[usize]> = vec![&[]; n];
    for (&cls, &nid) in choices {
        if cls < n {
            present[cls] = true;
            children_of[cls] = &graph.nodes[nid].unique_children;
        }
    }
    let reachable = check_acyclic_dense(n, root, &children_of, &present)?;
    let mut pruned: BTreeMap<usize, usize> = BTreeMap::new();
    for (&cls, &nid) in choices {
        if cls < n && reachable[cls] {
            pruned.insert(cls, nid);
        }
    }
    Some(pruned)
}

/// One node in a reconstructed shared-DAG extracted term (`O(V+E)`, zero tree blowup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedNode {
    pub op: String,
    /// Positional child node indices into `ExtractedTermArena::nodes`.
    pub children: Vec<u32>,
}

/// Flat postorder-indexed shared DAG of an extracted term (eliminates exponential tree expansion
/// and Python recursion-stack overflow on deep shared chunk/scan terms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedTermArena {
    pub nodes: Vec<ExtractedNode>,
    pub root: u32,
}

/// Reconstructs an `ExtractedTermArena` in `O(V+E)` iterative postorder from `result`.
pub fn reconstruct_term_dag(
    graph: &ExtractGraph,
    root: usize,
    result: &ExtractionResult,
) -> Option<ExtractedTermArena> {
    let mut class_to_arena: BTreeMap<usize, u32> = BTreeMap::new();
    let mut nodes: Vec<ExtractedNode> = Vec::with_capacity(result.chosen_by_class.len());
    let mut stack: Vec<(usize, bool)> = vec![(root, false)];

    while let Some((cls, ready)) = stack.pop() {
        if class_to_arena.contains_key(&cls) {
            continue;
        }
        let &nid = result.chosen_by_class.get(&cls)?;
        let node = &graph.nodes[nid];
        if ready {
            let mut children = Vec::with_capacity(node.children.len());
            for &ch_cls in &node.children {
                children.push(*class_to_arena.get(&ch_cls)?);
            }
            let arena_id = nodes.len() as u32;
            nodes.push(ExtractedNode {
                op: node.op.clone(),
                children,
            });
            class_to_arena.insert(cls, arena_id);
        } else {
            stack.push((cls, true));
            for &ch_cls in node.unique_children.iter().rev() {
                if !class_to_arena.contains_key(&ch_cls) {
                    stack.push((ch_cls, false));
                }
            }
        }
    }

    let root_id = *class_to_arena.get(&root)?;
    Some(ExtractedTermArena {
        nodes,
        root: root_id,
    })
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost using
/// caller-supplied exact DAG pricing.
pub fn extract_multiple_with<F>(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
    mut price_nodes: F,
) -> Vec<ExtractionResult>
where
    F: FnMut(&[usize]) -> MultiLevelCost,
{
    if max_variants == 0 {
        return Vec::new();
    }
    let Some(base) = extract_greedy_dag_with(graph, root, &mut price_nodes) else {
        return Vec::new();
    };
    let mut out = vec![base.clone()];
    if max_variants == 1 {
        return out;
    }
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    seen.insert(base.chosen_nodes.clone());

    // Precompute one greedy DAG per reachable class for fast variant assembly.
    let reachable = graph.reachable_classes(root);
    let mut per_class: BTreeMap<usize, ExtractionResult> = BTreeMap::new();
    for &cls in &reachable {
        if let Some(res) = extract_greedy_dag_with(graph, cls, &mut price_nodes) {
            per_class.insert(cls, res);
        }
    }

    // Try alternate nodes at `root` first, then alternate nodes at each reachable class in `base`.
    let mut candidate_classes = vec![root];
    for &cls in base.chosen_by_class.keys() {
        if cls != root {
            candidate_classes.push(cls);
        }
    }

    'outer: for cls in candidate_classes {
        let mut alts = graph.class_nodes[cls].clone();
        alts.sort_by(|&a, &b| graph.nodes[a].cost.cmp_exact(&graph.nodes[b].cost));
        for alt_nid in alts {
            if graph.nodes[alt_nid].unique_children.contains(&cls) {
                continue;
            }
            let mut merged = base.chosen_by_class.clone();
            merged.insert(cls, alt_nid);
            let mut complete = true;
            for &ch in &graph.nodes[alt_nid].unique_children {
                if !merged.contains_key(&ch) {
                    if let Some(sub) = per_class.get(&ch) {
                        for (&sub_cls, &sub_nid) in &sub.chosen_by_class {
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                    } else {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let Some(pruned) = prune_and_check_acyclic(graph, root, &merged) else {
                continue;
            };
            let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
            sort_unique_nodes(&mut chosen_nodes);
            if seen.insert(chosen_nodes.clone()) {
                let total_cost = price_nodes(&chosen_nodes);
                out.push(ExtractionResult {
                    chosen_by_class: pruned,
                    chosen_nodes,
                    total_cost,
                });
                if out.len() >= max_variants {
                    break 'outer;
                }
            }
        }
    }

    out.sort_by(|a, b| a.total_cost.cmp_exact(&b.total_cost));
    out
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost
/// (native replacement for `EGraph.extract_multiple` in `dew.algebra.error`).
pub fn extract_multiple(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
) -> Vec<ExtractionResult> {
    extract_multiple_with(graph, root, max_variants, |nodes| graph.price_chosen(nodes))
}

/// Result of exact multi-level DAG extraction.

#[cfg(test)]
mod tests {
    use super::*;

    fn single_level(v: f64) -> MultiLevelCost {
        MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        }
    }

    #[test]
    fn exact_beats_greedy_on_shared_node_diamond() {
        // Classic greedy-dag trap:
        // Root class 0 -> (class 1, class 2) [cost 0]
        // Shared class 3 -> leaf [cost 10]
        // Class 1 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Class 2 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Greedy picks direct leaf for both (7 + 7 = 14), missing shared class 3 (10 + 1 + 1 = 12)!
        let mut g = ExtractGraph::new(4, 1);
        g.add_node(0, "root", vec![1, 2], single_level(0.0));
        g.add_node(1, "direct1", vec![], single_level(7.0));
        g.add_node(1, "use_shared1", vec![3], single_level(1.0));
        g.add_node(2, "direct2", vec![], single_level(7.0));
        g.add_node(2, "use_shared2", vec![3], single_level(1.0));
        g.add_node(3, "shared_heavy", vec![], single_level(10.0));

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 14.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 12.0);
        assert!(greedy.total_cost.is_dearer_than(&exact.total_cost));
    }

    #[test]
    fn cyclic_egraph_breaks_cycles_cleanly() {
        // Class 0 <-> Class 1 cycle, with escape leaf in Class 1 (cost 5) and Class 0 (cost 20).
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "c0_to_c1", vec![1], single_level(2.0));
        g.add_node(0, "c0_leaf", vec![], single_level(20.0));
        g.add_node(1, "c1_to_c0", vec![0], single_level(1.0));
        g.add_node(1, "c1_leaf", vec![], single_level(5.0));

        let sccs = g.cyclic_class_sccs(0);
        assert_eq!(sccs.len(), 2);

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 7.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 7.0);

        let milp = build_milp_base(&g, 0);
        assert_eq!(milp.candidate_node_ids.len(), 4);
        assert_eq!(milp.num_order_vars, 2);
    }

    #[test]
    fn multi_level_fused_and_walk_costs_compose_from_rime_facts() {
        let h100 = PricedTarget::new(rime_facts::catalog::target_by_generation("sm90").unwrap()).unwrap();
        let w_cheap = Work {
            flops: 1e9,
            ..Work::default()
        };
        let w_dear = Work {
            flops: 4e9,
            ..Work::default()
        };
        let mut g = ExtractGraph::new(1, 2);
        g.add_node(0, "dear", vec![], MultiLevelCost::from_fused(&w_dear, &h100, 0.0));
        g.add_node(0, "cheap", vec![], MultiLevelCost::from_fused(&w_cheap, &h100, 0.0));

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 1000).unwrap() else {
            panic!("expected solved");
        };
        assert_eq!(exact.chosen_nodes, vec![1]);
    }

    #[test]
    fn dearer_respects_sub_tolerance_strict_ordering() {
        // Sub-tolerance level-0 improvement must never be flagged dearer via level 1:
        // a = (1 - 2^-25, 2), b = (1, 1): a is STRICTLY cheaper at level 0 so MUST NOT be dearer!
        let a = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0 - 2.0_f64.powi(-25)], 0.0, 0.0),
                Level::new(vec![2.0], 0.0, 0.0),
            ],
        };
        let b = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0], 0.0, 0.0),
                Level::new(vec![1.0], 0.0, 0.0),
            ],
        };
        assert_eq!(a.cmp_exact(&b), Ordering::Less);
        assert!(!a.is_dearer_than(&b));

        // When a is slightly higher within tolerance at level 0 and strictly higher at level 1,
        // is_dearer_than is true AND cmp_exact is Greater.
        let c = MultiLevelCost {
            levels: vec![
                Level::new(vec![1.0 + 2.0_f64.powi(-25)], 0.0, 0.0),
                Level::new(vec![2.0], 0.0, 0.0),
            ],
        };
        assert!(c.is_dearer_than(&b));
        assert_eq!(c.cmp_exact(&b), Ordering::Greater);
    }

    #[test]
    fn milp_base_upward_reachability_forbids_orphan_classes() {
        // Class 0 -> choice A (leaf 0, cost 1) OR choice B (child class 1, cost 2).
        // Class 1 -> leaf 1 (cost 0). An orphan selection y_0A=1 AND y_1=1 must violate upward row!
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "a", vec![], single_level(1.0));
        g.add_node(0, "b", vec![1], single_level(2.0));
        g.add_node(1, "orphan_leaf", vec![], single_level(0.0));
        let milp = build_milp_base(&g, 0);
        // Evaluate row residuals for y = [1 (0a), 0 (0b), 1 (1_leaf)]:
        let y = [1.0, 0.0, 1.0];
        let mut violated = false;
        for r in 0..milp.row_lower.len() {
            let mut sum = 0.0;
            for k in milp.row_indptr[r]..milp.row_indptr[r + 1] {
                let col = milp.row_indices[k];
                if col < y.len() {
                    sum += milp.row_data[k] * y[col];
                }
            }
            if sum < milp.row_lower[r] - 1e-9 || sum > milp.row_upper[r] + 1e-9 {
                violated = true;
            }
        }
        assert!(violated, "orphan selection must be infeasible under MILP base constraints");
    }

    #[test]
    fn exact_bnb_never_prunes_better_level0_despite_worse_level1_inside_1e12() {
        // Exact counterexample: incumbent (1.0, 1.0) vs candidate (1.0 - 2^-45, 2.0) with a
        // zero-cost descendant. Level 0 is strictly cheaper by 2^-45 (< 1e-12) so B&B MUST NOT
        // prune via level 1 even when seeded with (1.0, 1.0)!
        let two_level = |l0: f64, l1: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0), Level::new(vec![l1], 0.0, 0.0)],
        };
        let eps = 2.0_f64.powi(-45);
        let mut g = ExtractGraph::new(3, 2);
        let n_incumbent = g.add_node(0, "incumbent", vec![1], two_level(1.0, 1.0));
        let n_better = g.add_node(0, "better_l0", vec![2], two_level(1.0 - eps, 2.0));
        let n_leaf1 = g.add_node(1, "leaf1", vec![], two_level(0.0, 0.0));
        g.add_node(2, "leaf2", vec![], two_level(0.0, 0.0));

        // Seed B&B with the suboptimal incumbent (1.0, 1.0).
        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        seed_map.insert(1, n_leaf1);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent, n_leaf1],
            total_cost: two_level(1.0, 1.0),
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), |nodes| g.price_chosen(nodes)).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_better));
        assert_eq!(exact.total_cost.levels[0].valued(), 1.0 - eps);
        assert_eq!(exact.total_cost.levels[1].valued(), 2.0);

    }

    #[test]
    fn exact_bnb_with_unrestricted_callback_never_prunes_fusion_discount() {
        // Exact non-monotone counterexample: incumbent leaf priced 1.0, alternate root priced 2.0
        // alone but 0.0 once combined with its child (fusion discount). Because `extract_exact_dag_with`
        // accepts an unrestricted callback, it MUST NOT prune using stored `graph.nodes[*].cost`!
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::new(2, 1);
        let n_incumbent = g.add_node(0, "incumbent_leaf", vec![], one(1.0));
        let n_alt_root = g.add_node(0, "alt_root", vec![1], one(2.0));
        let n_child = g.add_node(1, "child", vec![], one(0.0));

        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent],
            total_cost: one(1.0),
        };
        let price_fusion = |nodes: &[usize]| -> MultiLevelCost {
            if nodes.contains(&n_alt_root) && nodes.contains(&n_child) {
                one(0.0)
            } else if nodes.contains(&n_alt_root) {
                one(2.0)
            } else {
                one(1.0)
            }
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), price_fusion).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_alt_root));
        assert_eq!(exact.chosen_by_class.get(&1), Some(&n_child));
        assert_eq!(exact.total_cost.levels[0].valued(), 0.0);
    }
}
