//! Aeneas-extractable pure safe sequential Rust certifying core for unconditional
//! `O((V + E) log V + B)` multi-root graph canonicalization and cyclic-topology Merkle hashing
//! (`CANON_VERSION = 3`).
//!
//! This module IS the production canonicalizer called directly by `CanonArena::finalize` and
//! `CanonArena::finalize_many` — never a parallel model. It uses only flat slices, index vectors,
//! structs/enums, and simple structured `while` loops (zero `HashMap`/`BTreeMap`, zero closures,
//! zero nested-loop `break`, `#![forbid(unsafe_code)]`) so Charon + Aeneas can extract it directly
//! to Lean 4 and Kani can verify panic/OOB freedom.
//!
//! Algorithm:
//! 1. One iterative multi-root Tarjan SCC pass visits each reachable vertex and edge once (`O(V + E)`),
//!    producing SCCs in reverse topological order (every child SCC precedes its parents).
//! 2. Each trivial non-cyclic SCC (`|S| == 1` with no self-loop — including both pure acyclic nodes
//!    and bridge nodes above cyclic SCCs) hashes once bottom-up (`DOMAIN_DAG_V3`) in `O(deg(u) + |payload|)`.
//! 3. Each nontrivial cyclic SCC `S` is canonicalized ONCE regardless of how many distinct roots
//!    enter `S`:
//!    - Local + external-child signatures (`DOMAIN_SCC_LOCAL_V3`) capture kind, payload, out-degree,
//!      self-loop flags, intra-vertex child aliasing, and already-finalized external child hashes.
//!    - Deterministic ordered-edge Hopcroft / Paige-Tarjan smaller-half partition refinement
//!      computes vertex-ID-independent canonical equivalence classes `0..C-1` in `O((|S| + |E_S|) log |S|)`.
//!    - The SCC quotient (including exact `|S|` and per-class sizes, distinguishing 1-cycles from
//!      2-cycles) encodes ONCE (`DOMAIN_SCC_V3`) into `scc_digest` (`O(|S| + |E_S|)` bytes).
//!    - Every vertex `u ∈ S` receives `node_hash[u] = H(DOMAIN_SCC_ENTRY_V3, scc_digest, class[u])`.
//! 4. Every root simply reads `node_hash[root]` in `O(1)`. All actual visits across Tarjan,
//!    refinement, and encoding are counted honestly in `CanonStats`.

use crate::framing::DigestWriter;
use crate::graph::{CANON_VERSION, CanonDigest, CanonError, CanonStats};

const DOMAIN_DAG_V3: &[u8] = b"dew.canon.dag.v3";
const DOMAIN_SCC_LOCAL_V3: &[u8] = b"dew.canon.scc_local.v3";
const DOMAIN_SCC_V3: &[u8] = b"dew.canon.scc.v3";
const DOMAIN_SCC_ENTRY_V3: &[u8] = b"dew.canon.scc_entry.v3";

/// Zero-copy flat CSR view of a canonicalization graph.
pub struct GraphView<'a> {
    pub kinds: &'a [u8],
    pub payload_starts: &'a [usize],
    pub payload_ends: &'a [usize],
    pub payloads: &'a [u8],
    pub edge_starts: &'a [usize],
    pub edge_ends: &'a [usize],
    pub edges: &'a [u32],
}

impl<'a> GraphView<'a> {
    #[inline]
    pub fn node_count(&self) -> usize {
        self.kinds.len()
    }

    #[inline]
    pub fn children_of(&self, node: usize) -> &'a [u32] {
        let start = self.edge_starts[node];
        let end = self.edge_ends[node];
        &self.edges[start..end]
    }

    #[inline]
    pub fn payload_of(&self, node: usize) -> &'a [u8] {
        let start = self.payload_starts[node];
        let end = self.payload_ends[node];
        &self.payloads[start..end]
    }
}

/// Output of iterative Tarjan SCC over the subgraph reachable from one or more roots.
pub struct TarjanResult {
    /// SCCs in reverse topological order (every child SCC appears before its parent).
    pub sccs: Vec<Vec<usize>>,
    /// Map from node index to its SCC id (`u32::MAX` if unreachable from any root).
    pub node_scc: Vec<u32>,
    pub visited_nodes: usize,
    pub visited_edges: usize,
}

/// Output of single-pass bulk canonicalization across multiple roots in one arena.
#[derive(Debug, Clone)]
pub struct BatchCanonResult {
    pub digests: Vec<[u8; 32]>,
    pub stats: CanonStats,
}

/// Validates all CSR slice bounds of `g` once so every downstream index is guaranteed in-bounds.
pub fn validate_graph_arena(g: &GraphView<'_>) -> Result<(), CanonError> {
    let n = g.node_count();
    if g.payload_starts.len() != n
        || g.payload_ends.len() != n
        || g.edge_starts.len() != n
        || g.edge_ends.len() != n
    {
        return Err(CanonError::InvalidNode(n as u32, n));
    }
    let plen = g.payloads.len();
    let elen = g.edges.len();
    let mut u = 0usize;
    while u < n {
        let ps = g.payload_starts[u];
        let pe = g.payload_ends[u];
        if ps > pe || pe > plen {
            return Err(CanonError::InvalidNode(u as u32, n));
        }
        let es = g.edge_starts[u];
        let ee = g.edge_ends[u];
        if es > ee || ee > elen {
            return Err(CanonError::InvalidNode(u as u32, n));
        }
        let mut ei = es;
        while ei < ee {
            let target = g.edges[ei] as usize;
            if target >= n {
                return Err(CanonError::InvalidNode(g.edges[ei], n));
            }
            ei += 1;
        }
        u += 1;
    }
    Ok(())
}

/// Validates CSR slice bounds and checks that `root` is a valid node index.
pub fn validate_graph_view(g: &GraphView<'_>, root: usize) -> Result<(), CanonError> {
    let n = g.node_count();
    if root >= n {
        return Err(CanonError::InvalidNode(root as u32, n));
    }
    validate_graph_arena(g)
}

/// Iterative Tarjan SCC across all vertices reachable from any root in `roots`, visiting each
/// reachable vertex and edge at most once (`O(V + E)` total, explicit heap stack only).
pub fn tarjan_multi_root(g: &GraphView<'_>, roots: &[usize]) -> TarjanResult {
    let n = g.node_count();
    let mut index: Vec<u32> = vec![u32::MAX; n];
    let mut lowlink: Vec<u32> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut node_scc: Vec<u32> = vec![u32::MAX; n];

    let mut next_index: u32 = 0;
    let mut visited_edges: usize = 0;
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    let mut ri = 0usize;
    while ri < roots.len() {
        let root = roots[ri];
        ri += 1;
        if index[root] != u32::MAX {
            continue;
        }
        index[root] = next_index;
        lowlink[root] = next_index;
        next_index += 1;
        tarjan_stack.push(root);
        on_stack[root] = true;
        call_stack.push((root, 0));

        while !call_stack.is_empty() {
            let top = call_stack.len() - 1;
            let u_node = call_stack[top].0;
            let edge_pos = call_stack[top].1;
            let children = g.children_of(u_node);
            if edge_pos < children.len() {
                let v = children[edge_pos] as usize;
                call_stack[top].1 = edge_pos + 1;
                visited_edges += 1;
                if index[v] == u32::MAX {
                    index[v] = next_index;
                    lowlink[v] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v] && index[v] < lowlink[u_node] {
                    lowlink[u_node] = index[v];
                }
            } else {
                call_stack.pop();
                if lowlink[u_node] == index[u_node] {
                    let scc_id = sccs.len() as u32;
                    let mut members = Vec::new();
                    let mut done = false;
                    while !done {
                        if let Some(w) = tarjan_stack.pop() {
                            on_stack[w] = false;
                            node_scc[w] = scc_id;
                            members.push(w);
                            if w == u_node {
                                done = true;
                            }
                        } else {
                            done = true;
                        }
                    }
                    sccs.push(members);
                }
                if !call_stack.is_empty() {
                    let parent = call_stack[call_stack.len() - 1].0;
                    if lowlink[u_node] < lowlink[parent] {
                        lowlink[parent] = lowlink[u_node];
                    }
                }
            }
        }
    }

    TarjanResult {
        sccs,
        node_scc,
        visited_nodes: next_index as usize,
        visited_edges,
    }
}

/// Iterative Tarjan SCC restricted to vertices reachable from a single `root`.
pub fn tarjan_reachable(g: &GraphView<'_>, root: usize) -> TarjanResult {
    tarjan_multi_root(g, &[root])
}

/// Returns whether vertex `u` has a direct self-loop edge `u -> u`.
pub fn node_has_self_loop(g: &GraphView<'_>, u: usize) -> bool {
    let children = g.children_of(u);
    let mut i = 0usize;
    while i < children.len() {
        if children[i] as usize == u {
            return true;
        }
        i += 1;
    }
    false
}

/// Returns whether any outgoing edge from `members` enters an SCC already marked cyclic-reaching.
pub fn scc_reaches_cyclic_child(
    g: &GraphView<'_>,
    members: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
) -> bool {
    let mut mi = 0usize;
    while mi < members.len() {
        let u = members[mi];
        let children = g.children_of(u);
        let mut ci = 0usize;
        while ci < children.len() {
            let c_scc = node_scc[children[ci] as usize] as usize;
            if scc_reaches_cycle[c_scc] {
                return true;
            }
            ci += 1;
        }
        mi += 1;
    }
    false
}

/// Computes `reaches_cycle[scc_id]` in reverse topological SCC order.
pub fn compute_reaches_cycle(
    g: &GraphView<'_>,
    sccs: &[Vec<usize>],
    node_scc: &[u32],
) -> Vec<bool> {
    let mut scc_reaches_cycle = vec![false; sccs.len()];
    let mut scc_id = 0usize;
    while scc_id < sccs.len() {
        let members = &sccs[scc_id];
        let cyclic = if members.len() > 1 {
            true
        } else if members.len() == 1 && node_has_self_loop(g, members[0]) {
            true
        } else {
            scc_reaches_cyclic_child(g, members, node_scc, &scc_reaches_cycle)
        };
        scc_reaches_cycle[scc_id] = cyclic;
        scc_id += 1;
    }
    scc_reaches_cycle
}

fn cmp_hash32(a: &[u8; 32], b: &[u8; 32]) -> i8 {
    let mut i = 0usize;
    while i < 32 {
        if a[i] < b[i] {
            return -1;
        }
        if a[i] > b[i] {
            return 1;
        }
        i += 1;
    }
    0
}

fn cmp_u32_slices(a: &[u32], b: &[u32]) -> i8 {
    let min_len = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i = 0usize;
    while i < min_len {
        if a[i] < b[i] {
            return -1;
        }
        if a[i] > b[i] {
            return 1;
        }
        i += 1;
    }
    if a.len() < b.len() {
        -1
    } else if a.len() > b.len() {
        1
    } else {
        0
    }
}

/// Iterative bottom-up merge sort on `items` ordered by `keys[item]` (zero recursion, zero closures).
fn merge_sort_by_hash32(items: &mut [usize], keys: &[[u8; 32]], scratch: &mut Vec<usize>) {
    let len = items.len();
    if len <= 1 {
        return;
    }
    scratch.resize(len, 0);
    let mut width = 1usize;
    while width < len {
        let mut left = 0usize;
        while left < len {
            let mid = if left + width < len { left + width } else { len };
            let right = if left + 2 * width < len {
                left + 2 * width
            } else {
                len
            };
            let mut i = left;
            let mut j = mid;
            let mut k = left;
            while i < mid && j < right {
                if cmp_hash32(&keys[items[i]], &keys[items[j]]) <= 0 {
                    scratch[k] = items[i];
                    i += 1;
                } else {
                    scratch[k] = items[j];
                    j += 1;
                }
                k += 1;
            }
            while i < mid {
                scratch[k] = items[i];
                i += 1;
                k += 1;
            }
            while j < right {
                scratch[k] = items[j];
                j += 1;
                k += 1;
            }
            left = right;
        }
        let mut idx = 0usize;
        while idx < len {
            items[idx] = scratch[idx];
            idx += 1;
        }
        width *= 2;
    }
}

/// Iterative bottom-up merge sort on a `u32` slice ascending (zero recursion, zero closures).
fn merge_sort_u32(slice: &mut [u32], scratch: &mut Vec<u32>) {
    let len = slice.len();
    if len <= 1 {
        return;
    }
    if len <= 16 {
        let mut i = 1usize;
        while i < len {
            let val = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1] > val {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = val;
            i += 1;
        }
        return;
    }
    scratch.resize(len, 0);
    let mut width = 1usize;
    while width < len {
        let mut left = 0usize;
        while left < len {
            let mid = if left + width < len { left + width } else { len };
            let right = if left + 2 * width < len {
                left + 2 * width
            } else {
                len
            };
            let mut i = left;
            let mut j = mid;
            let mut k = left;
            while i < mid && j < right {
                if slice[i] <= slice[j] {
                    scratch[k] = slice[i];
                    i += 1;
                } else {
                    scratch[k] = slice[j];
                    j += 1;
                }
                k += 1;
            }
            while i < mid {
                scratch[k] = slice[i];
                i += 1;
                k += 1;
            }
            while j < right {
                scratch[k] = slice[j];
                j += 1;
                k += 1;
            }
            left = right;
        }
        let mut idx = 0usize;
        while idx < len {
            slice[idx] = scratch[idx];
            idx += 1;
        }
        width *= 2;
    }
}

fn cmp_touched_vertex(
    a: usize,
    b: usize,
    class_of: &[usize],
    hit_starts: &[usize],
    hit_ends: &[usize],
    flat_hits: &[u32],
) -> i8 {
    let ca = class_of[a];
    let cb = class_of[b];
    if ca < cb {
        return -1;
    }
    if ca > cb {
        return 1;
    }
    cmp_u32_slices(
        &flat_hits[hit_starts[a]..hit_ends[a]],
        &flat_hits[hit_starts[b]..hit_ends[b]],
    )
}

/// Iterative bottom-up merge sort on `touched_u` ordered by `(class_of[u], hit_positions(u))`.
fn merge_sort_touched_u(
    items: &mut [usize],
    class_of: &[usize],
    hit_starts: &[usize],
    hit_ends: &[usize],
    flat_hits: &[u32],
    scratch: &mut Vec<usize>,
) {
    let len = items.len();
    if len <= 1 {
        return;
    }
    scratch.resize(len, 0);
    let mut width = 1usize;
    while width < len {
        let mut left = 0usize;
        while left < len {
            let mid = if left + width < len { left + width } else { len };
            let right = if left + 2 * width < len {
                left + 2 * width
            } else {
                len
            };
            let mut i = left;
            let mut j = mid;
            let mut k = left;
            while i < mid && j < right {
                if cmp_touched_vertex(
                    items[i], items[j], class_of, hit_starts, hit_ends, flat_hits,
                ) <= 0
                {
                    scratch[k] = items[i];
                    i += 1;
                } else {
                    scratch[k] = items[j];
                    j += 1;
                }
                k += 1;
            }
            while i < mid {
                scratch[k] = items[i];
                i += 1;
                k += 1;
            }
            while j < right {
                scratch[k] = items[j];
                j += 1;
                k += 1;
            }
            left = right;
        }
        let mut idx = 0usize;
        while idx < len {
            items[idx] = scratch[idx];
            idx += 1;
        }
        width *= 2;
    }
}

/// Canonicalizes one nontrivial cyclic SCC `members` ONCE in `O((|S| + |E_S|) log |S| + |B_S|)`
/// time and `O(|S| + |E_S| + |B_S|)` encoded bytes, populating `node_hashes[u]` for every `u ∈ S`.
#[allow(clippy::too_many_arguments)]
fn canonicalize_cyclic_scc(
    g: &GraphView<'_>,
    members: &[usize],
    scc_id: u32,
    node_scc: &[u32],
    node_hashes: &mut [[u8; 32]],
    local_of: &mut [u32],
    work_nodes: &mut usize,
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
) {
    let m = members.len();
    let mut li = 0usize;
    while li < m {
        local_of[members[li]] = li as u32;
        li += 1;
    }

    // 1. Local + external-child hashes + intra-vertex child aliasing + reverse internal edge counts.
    let mut init_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; m];
    let mut in_deg: Vec<usize> = vec![0; m];
    let mut seen_child_pos: Vec<u32> = vec![u32::MAX; m];
    let mut total_int_edges: usize = 0;

    li = 0;
    while li < m {
        let u = members[li];
        *work_nodes += 1;
        let mut w = DigestWriter::new(DOMAIN_SCC_LOCAL_V3);
        w.write_u8(g.kinds[u]);
        w.write_bytes(g.payload_of(u));
        let children = g.children_of(u);
        w.write_u64(children.len() as u64);
        let mut pos = 0usize;
        while pos < children.len() {
            *work_edges += 1;
            let c = children[pos] as usize;
            if node_scc[c] == scc_id {
                let lc = local_of[c] as usize;
                in_deg[lc] += 1;
                total_int_edges += 1;
                if seen_child_pos[lc] == u32::MAX {
                    seen_child_pos[lc] = pos as u32;
                }
                if c == u {
                    w.write_u8(2);
                } else {
                    w.write_u8(1);
                }
                w.write_u32(seen_child_pos[lc]);
            } else {
                w.write_u8(0);
                w.write_hash32(&node_hashes[c]);
            }
            pos += 1;
        }
        // Reset only `seen_child_pos` slots touched by `u`'s internal children (`O(deg(u))`).
        pos = 0;
        while pos < children.len() {
            let c = children[pos] as usize;
            if node_scc[c] == scc_id {
                seen_child_pos[local_of[c] as usize] = u32::MAX;
            }
            pos += 1;
        }
        let (h, b) = w.finalize();
        init_hashes[li] = h;
        *encoded_bytes += b;
        li += 1;
    }

    // 2. Initial canonical partition sorted by `init_hashes` (`O(m log m)`).
    let mut elem_of_pos: Vec<usize> = Vec::with_capacity(m);
    li = 0;
    while li < m {
        elem_of_pos.push(li);
        li += 1;
    }
    let mut sort_scratch: Vec<usize> = Vec::new();
    merge_sort_by_hash32(&mut elem_of_pos, &init_hashes, &mut sort_scratch);

    let mut pos_of_elem: Vec<usize> = vec![0; m];
    let mut class_of: Vec<usize> = vec![0; m];
    let mut class_start: Vec<usize> = Vec::new();
    let mut class_end: Vec<usize> = Vec::new();

    let mut largest_class: usize = 0;
    let mut largest_size: usize = 0;
    let mut idx = 0usize;
    while idx < m {
        let start = idx;
        let anchor = elem_of_pos[start];
        let cid = class_start.len();
        pos_of_elem[anchor] = idx;
        class_of[anchor] = cid;
        idx += 1;
        while idx < m && cmp_hash32(&init_hashes[elem_of_pos[idx]], &init_hashes[anchor]) == 0 {
            let v = elem_of_pos[idx];
            pos_of_elem[v] = idx;
            class_of[v] = cid;
            idx += 1;
        }
        let size = idx - start;
        class_start.push(start);
        class_end.push(idx);
        if size > largest_size {
            largest_size = size;
            largest_class = cid;
        }
    }

    // 3. Deterministic ordered-edge Hopcroft / Paige-Tarjan refinement (`O((|S| + |E_S|) log |S|)`).
    //    Skipped completely if all vertices share 1 class (already fixed point) or `m` singletons.
    let num_init_classes = class_start.len();
    if num_init_classes > 1 && num_init_classes < m {
        // Build flat reverse internal CSR (`O(|S| + |E_S|)`).
        let mut in_starts: Vec<usize> = vec![0; m + 1];
        li = 0;
        while li < m {
            in_starts[li + 1] = in_starts[li] + in_deg[li];
            li += 1;
        }
        let mut in_cursor: Vec<usize> = vec![0; m];
        li = 0;
        while li < m {
            in_cursor[li] = in_starts[li];
            li += 1;
        }
        let mut in_src: Vec<u32> = vec![0; total_int_edges];
        let mut in_pos: Vec<u32> = vec![0; total_int_edges];
        li = 0;
        while li < m {
            let u = members[li];
            let children = g.children_of(u);
            let mut pos = 0usize;
            while pos < children.len() {
                let c = children[pos] as usize;
                if node_scc[c] == scc_id {
                    let lc = local_of[c] as usize;
                    let slot = in_cursor[lc];
                    in_cursor[lc] = slot + 1;
                    in_src[slot] = li as u32;
                    in_pos[slot] = pos as u32;
                }
                pos += 1;
            }
            li += 1;
        }

        let mut in_worklist: Vec<bool> = vec![false; m];
        let mut worklist: Vec<usize> = Vec::with_capacity(m);
        let mut wl_head: usize = 0;
        let mut c_init = 0usize;
        while c_init < num_init_classes {
            if c_init != largest_class {
                in_worklist[c_init] = true;
                worklist.push(c_init);
            }
            c_init += 1;
        }

        let mut u_stamp: Vec<u32> = vec![0; m];
        let mut hit_head: Vec<u32> = vec![u32::MAX; m];
        let mut hit_starts: Vec<usize> = vec![0; m];
        let mut hit_ends: Vec<usize> = vec![0; m];
        let mut hit_pos_pool: Vec<u32> = Vec::new();
        let mut hit_next_pool: Vec<u32> = Vec::new();
        let mut flat_hits: Vec<u32> = Vec::new();
        let mut u32_scratch: Vec<u32> = Vec::new();
        let mut touched_u: Vec<usize> = Vec::new();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        let mut step_id: u32 = 0;

        while wl_head < worklist.len() {
            let splitter = worklist[wl_head];
            wl_head += 1;
            in_worklist[splitter] = false;
            step_id = step_id.wrapping_add(1);
            if step_id == 0 {
                let mut zi = 0usize;
                while zi < m {
                    u_stamp[zi] = 0;
                    zi += 1;
                }
                step_id = 1;
            }
            touched_u.clear();
            hit_pos_pool.clear();
            hit_next_pool.clear();

            let s_start = class_start[splitter];
            let s_end = class_end[splitter];
            let mut si = s_start;
            while si < s_end {
                let v = elem_of_pos[si];
                *work_nodes += 1;
                let mut ei = in_starts[v];
                let e_end = in_starts[v + 1];
                while ei < e_end {
                    *work_edges += 1;
                    let u = in_src[ei] as usize;
                    let p = class_of[u];
                    if class_end[p] - class_start[p] > 1 {
                        if u_stamp[u] != step_id {
                            u_stamp[u] = step_id;
                            hit_head[u] = u32::MAX;
                            touched_u.push(u);
                        }
                        let pool_idx = hit_pos_pool.len() as u32;
                        hit_pos_pool.push(in_pos[ei]);
                        hit_next_pool.push(hit_head[u]);
                        hit_head[u] = pool_idx;
                    }
                    ei += 1;
                }
                si += 1;
            }

            if !touched_u.is_empty() {
                // Materialize sorted hit-position slices for every touched vertex (`O(hits_in_step)`).
                flat_hits.clear();
                let mut ti = 0usize;
                while ti < touched_u.len() {
                    let u = touched_u[ti];
                    let h_start = flat_hits.len();
                    let mut cur = hit_head[u];
                    while cur != u32::MAX {
                        let c_idx = cur as usize;
                        flat_hits.push(hit_pos_pool[c_idx]);
                        cur = hit_next_pool[c_idx];
                    }
                    let h_end = flat_hits.len();
                    merge_sort_u32(&mut flat_hits[h_start..h_end], &mut u32_scratch);
                    hit_starts[u] = h_start;
                    hit_ends[u] = h_end;
                    ti += 1;
                }

                // Sort `touched_u` by `(class_of[u], hit_positions(u))` so classes & equal-hit sub-blocks
                // are contiguous in exact canonical order independent of arena vertex IDs.
                merge_sort_touched_u(
                    &mut touched_u,
                    &class_of,
                    &hit_starts,
                    &hit_ends,
                    &flat_hits,
                    &mut sort_scratch,
                );

                // Split each touched class in `O(|touched_in_p|)` without touching untouched vertices.
                let mut g_start = 0usize;
                while g_start < touched_u.len() {
                    let p = class_of[touched_u[g_start]];
                    let mut g_end = g_start + 1;
                    while g_end < touched_u.len() && class_of[touched_u[g_end]] == p {
                        g_end += 1;
                    }
                    let p_start = class_start[p];
                    let p_end = class_end[p];
                    let p_size = p_end - p_start;
                    let touched_count = g_end - g_start;
                    let empty_count = p_size - touched_count;

                    runs.clear();
                    let mut r_start = g_start;
                    while r_start < g_end {
                        let anchor = touched_u[r_start];
                        let anchor_hits = &flat_hits[hit_starts[anchor]..hit_ends[anchor]];
                        let mut r_end = r_start + 1;
                        let mut same_hits = true;
                        while r_end < g_end && same_hits {
                            let cand = touched_u[r_end];
                            let cand_hits = &flat_hits[hit_starts[cand]..hit_ends[cand]];
                            if cmp_u32_slices(anchor_hits, cand_hits) == 0 {
                                r_end += 1;
                            } else {
                                same_hits = false;
                            }
                        }
                        runs.push((r_start, r_end));
                        r_start = r_end;
                    }

                    if empty_count > 0 || runs.len() > 1 {
                        // Swap touched vertices to the tail `[write_pos..p_end]` in canonical order.
                        let write_pos = p_end - touched_count;
                        let mut wi = 0usize;
                        while wi < touched_count {
                            let target_pos = write_pos + wi;
                            let u = touched_u[g_start + wi];
                            let cur_pos = pos_of_elem[u];
                            if cur_pos != target_pos {
                                let other = elem_of_pos[target_pos];
                                elem_of_pos[target_pos] = u;
                                elem_of_pos[cur_pos] = other;
                                pos_of_elem[u] = target_pos;
                                pos_of_elem[other] = cur_pos;
                            }
                            wi += 1;
                        }

                        pieces.clear();
                        if empty_count > 0 {
                            pieces.push((p_start, write_pos));
                        }
                        let mut ri = 0usize;
                        while ri < runs.len() {
                            let (rs, re) = runs[ri];
                            pieces.push((write_pos + (rs - g_start), write_pos + (re - g_start)));
                            ri += 1;
                        }

                        // Keep the largest piece in `p` (tie-broken by smallest canonical index).
                        let mut best_pi = 0usize;
                        let mut best_len = pieces[0].1 - pieces[0].0;
                        let mut pi = 1usize;
                        while pi < pieces.len() {
                            let plen = pieces[pi].1 - pieces[pi].0;
                            if plen > best_len {
                                best_len = plen;
                                best_pi = pi;
                            }
                            pi += 1;
                        }

                        class_start[p] = pieces[best_pi].0;
                        class_end[p] = pieces[best_pi].1;

                        // Mint canonical new class IDs for every smaller piece (`<= p_size / 2`) and
                        // push each onto `worklist`.
                        pi = 0;
                        while pi < pieces.len() {
                            if pi != best_pi {
                                let (ps, pe) = pieces[pi];
                                let new_c = class_start.len();
                                class_start.push(ps);
                                class_end.push(pe);
                                let mut ei = ps;
                                while ei < pe {
                                    class_of[elem_of_pos[ei]] = new_c;
                                    *work_nodes += 1;
                                    ei += 1;
                                }
                                in_worklist[new_c] = true;
                                worklist.push(new_c);
                            }
                            pi += 1;
                        }
                    }
                    g_start = g_end;
                }
            }
        }
    }

    // 4. Encode canonical SCC quotient ONCE (`O(|S| + |E_S|)` bytes).
    let num_final_classes = class_start.len();
    let mut w = DigestWriter::new(DOMAIN_SCC_V3);
    w.write_u64(m as u64);
    w.write_u64(num_final_classes as u64);
    let mut cid = 0usize;
    while cid < num_final_classes {
        let rep_local = elem_of_pos[class_start[cid]];
        let rep_global = members[rep_local];
        let c_size = class_end[cid] - class_start[cid];
        *work_nodes += 1;
        w.write_u32(cid as u32);
        w.write_u64(c_size as u64);
        w.write_hash32(&init_hashes[rep_local]);
        let children = g.children_of(rep_global);
        let mut int_count = 0u64;
        let mut pos = 0usize;
        while pos < children.len() {
            let c = children[pos] as usize;
            if node_scc[c] == scc_id {
                int_count += 1;
            }
            pos += 1;
        }
        w.write_u64(int_count);
        pos = 0;
        while pos < children.len() {
            let c = children[pos] as usize;
            if node_scc[c] == scc_id {
                *work_edges += 1;
                let lc = local_of[c] as usize;
                w.write_u32(pos as u32);
                w.write_u32(class_of[lc] as u32);
            }
            pos += 1;
        }
        cid += 1;
    }
    let (scc_digest, scc_bytes) = w.finalize();
    *encoded_bytes += scc_bytes;

    // 5. Derive each member's entry hash from `(scc_digest, class_of[li])` (`O(|S|)` bytes).
    li = 0;
    while li < m {
        let u = members[li];
        let mut we = DigestWriter::new(DOMAIN_SCC_ENTRY_V3);
        we.write_hash32(&scc_digest);
        we.write_u32(class_of[li] as u32);
        let (h, b) = we.finalize();
        node_hashes[u] = h;
        *encoded_bytes += b;
        li += 1;
    }

    // 6. Reset only `members` in `local_of` so cleanup stays `O(|S|)`.
    li = 0;
    while li < m {
        local_of[members[li]] = u32::MAX;
        li += 1;
    }
}

/// Bulk-canonicalizes all `roots` in ONE unconditional `O((V + E) log V + B)` pass over `g`
/// (linear `O(V + E + B)` on acyclic DAGs and single-class/singleton SCCs; `O((V + E) log V + B)`
/// even for `N` overlapping roots entering `N` distinct vertices of one `N`-node cyclic SCC).
pub fn canonicalize_graph_many(
    g: &GraphView<'_>,
    roots: &[usize],
) -> Result<BatchCanonResult, CanonError> {
    if roots.is_empty() {
        return Ok(BatchCanonResult {
            digests: Vec::new(),
            stats: CanonStats {
                nodes_visited: 0,
                edges_visited: 0,
                acyclic_nodes: 0,
                cyclic_nodes: 0,
                encoded_bytes: 0,
            },
        });
    }
    let n = g.node_count();
    let mut ri = 0usize;
    while ri < roots.len() {
        if roots[ri] >= n {
            return Err(CanonError::InvalidNode(roots[ri] as u32, n));
        }
        ri += 1;
    }
    validate_graph_arena(g)?;

    let tarjan = tarjan_multi_root(g, roots);
    let scc_reaches_cycle = compute_reaches_cycle(g, &tarjan.sccs, &tarjan.node_scc);

    let mut node_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; n];
    let mut local_of: Vec<u32> = Vec::new();
    let mut acyclic_nodes = 0usize;
    let mut cyclic_nodes = 0usize;
    let mut work_nodes = tarjan.visited_nodes;
    let mut work_edges = tarjan.visited_edges;
    let mut encoded_bytes = 0u64;

    let mut scc_id = 0usize;
    while scc_id < tarjan.sccs.len() {
        let members = &tarjan.sccs[scc_id];
        if scc_reaches_cycle[scc_id] {
            cyclic_nodes += members.len();
        } else {
            acyclic_nodes += members.len();
        }
        let is_cyclic_scc = members.len() > 1
            || (members.len() == 1 && node_has_self_loop(g, members[0]));
        if !is_cyclic_scc {
            // Trivial non-cyclic SCC (either pure acyclic or bridge node above cyclic SCCs):
            // every child belongs to an already-hashed SCC.
            let u = members[0];
            work_nodes += 1;
            let mut w = DigestWriter::new(DOMAIN_DAG_V3);
            w.write_u8(g.kinds[u]);
            w.write_bytes(g.payload_of(u));
            let children = g.children_of(u);
            w.write_u64(children.len() as u64);
            let mut ci = 0usize;
            while ci < children.len() {
                work_edges += 1;
                w.write_hash32(&node_hashes[children[ci] as usize]);
                ci += 1;
            }
            let (hash, bytes) = w.finalize();
            node_hashes[u] = hash;
            encoded_bytes += bytes;
        } else {
            if local_of.is_empty() {
                local_of = vec![u32::MAX; n];
            }
            canonicalize_cyclic_scc(
                g,
                members,
                scc_id as u32,
                &tarjan.node_scc,
                &mut node_hashes,
                &mut local_of,
                &mut work_nodes,
                &mut work_edges,
                &mut encoded_bytes,
            );
        }
        scc_id += 1;
    }

    let mut digests = Vec::with_capacity(roots.len());
    let mut r_idx = 0usize;
    while r_idx < roots.len() {
        digests.push(node_hashes[roots[r_idx]]);
        r_idx += 1;
    }

    Ok(BatchCanonResult {
        digests,
        stats: CanonStats {
            nodes_visited: work_nodes,
            edges_visited: work_edges,
            acyclic_nodes,
            cyclic_nodes,
            encoded_bytes,
        },
    })
}

/// Computes the canonical versioned digest rooted at `root`.
pub fn canonicalize_graph(g: &GraphView<'_>, root: usize) -> Result<CanonDigest, CanonError> {
    let batch = canonicalize_graph_many(g, &[root])?;
    Ok(CanonDigest {
        version: CANON_VERSION,
        digest: batch.digests[0],
        stats: batch.stats,
    })
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_tarjan_and_cyclic_canon_no_panic_3nodes() {
        let kinds = [1u8, 2u8, 3u8];
        let payload_starts = [0usize, 0, 0];
        let payload_ends = [0usize, 0, 0];
        let payloads: [u8; 0] = [];
        let dst0: u32 = kani::any();
        let dst1: u32 = kani::any();
        let dst2: u32 = kani::any();
        kani::assume(dst0 < 3 && dst1 < 3 && dst2 < 3);
        let edges = [dst0, dst1, dst2];
        let edge_starts = [0usize, 1, 2];
        let edge_ends = [1usize, 2, 3];
        let g = GraphView {
            kinds: &kinds,
            payload_starts: &payload_starts,
            payload_ends: &payload_ends,
            payloads: &payloads,
            edge_starts: &edge_starts,
            edge_ends: &edge_ends,
            edges: &edges,
        };
        assert!(validate_graph_view(&g, 0).is_ok());
        let tarjan = tarjan_reachable(&g, 0);
        assert!(tarjan.visited_nodes >= 1 && tarjan.visited_nodes <= 3);
        assert!(tarjan.visited_edges <= 3);
        let reaches = compute_reaches_cycle(&g, &tarjan.sccs, &tarjan.node_scc);
        // Every vertex has out-degree 1 in a finite 3-node graph, so root MUST reach a cycle.
        assert!(reaches[tarjan.node_scc[0] as usize]);
        let batch = canonicalize_graph_many(&g, &[0, 1, 2]).unwrap();
        assert_eq!(batch.digests.len(), 3);
        assert!(batch.stats.nodes_visited >= tarjan.visited_nodes);
    }
}
