//! Aeneas-extractable pure safe sequential Rust certifying core for `O(V + E + B)` graph
//! canonicalization and cyclic-topology Merkle hashing (`CANON_VERSION = 2`).
//!
//! This module IS the production canonicalizer called directly by `CanonArena::finalize` — never
//! a parallel model. It uses only flat slices, index vectors, structs/enums, and simple structured
//! loops (zero `HashMap`/`BTreeMap`, zero closures, zero nested-loop `break`, `#![forbid(unsafe_code)]`)
//! so Charon + Aeneas can extract it directly to Lean 4 and Kani can verify panic/OOB freedom.

use crate::framing::DigestWriter;
use crate::graph::{CANON_VERSION, CanonDigest, CanonError, CanonStats};

const DOMAIN_DAG_V2: &[u8] = b"dew.canon.dag.v2";
const DOMAIN_CYC_V2: &[u8] = b"dew.canon.cyc.v2";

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

/// Output of iterative Tarjan SCC over the subgraph reachable from `root`.
pub struct TarjanResult {
    /// SCCs in reverse topological order (every child SCC appears before its parent).
    pub sccs: Vec<Vec<usize>>,
    /// Map from node index to its SCC id (`u32::MAX` if unreachable from `root`).
    pub node_scc: Vec<u32>,
    pub visited_nodes: usize,
    pub visited_edges: usize,
}

/// Validates CSR slice bounds up front so all downstream indexing is guaranteed in-bounds.
pub fn validate_graph_view(g: &GraphView<'_>, root: usize) -> Result<(), CanonError> {
    let n = g.node_count();
    if root >= n {
        return Err(CanonError::InvalidNode(root as u32, n));
    }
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

/// Iterative Tarjan SCC restricted to vertices reachable from `root` (explicit heap stack only).
pub fn tarjan_reachable(g: &GraphView<'_>, root: usize) -> TarjanResult {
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

    TarjanResult {
        sccs,
        node_scc,
        visited_nodes: next_index as usize,
        visited_edges,
    }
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

/// Assigns deterministic DFS preorder local ordinals `0..C-1` across all cyclic-reaching vertices
/// reachable from `root`.
pub fn build_cyclic_preorder(
    g: &GraphView<'_>,
    root: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    cyclic_nodes: usize,
) -> (Vec<u32>, Vec<usize>) {
    let n = g.node_count();
    let mut local_ord: Vec<u32> = vec![u32::MAX; n];
    let mut order: Vec<usize> = Vec::with_capacity(cyclic_nodes);
    let mut stack: Vec<usize> = Vec::with_capacity(cyclic_nodes);
    stack.push(root);
    while let Some(u) = stack.pop() {
        if local_ord[u] == u32::MAX {
            local_ord[u] = order.len() as u32;
            order.push(u);
            let children = g.children_of(u);
            let mut rev_idx = children.len();
            while rev_idx > 0 {
                rev_idx -= 1;
                let ci = children[rev_idx] as usize;
                let c_scc = node_scc[ci] as usize;
                if scc_reaches_cycle[c_scc] && local_ord[ci] == u32::MAX {
                    stack.push(ci);
                }
            }
        }
    }
    (local_ord, order)
}

/// Computes the canonical `O(V + E + B)` versioned digest rooted at `root`.
pub fn canonicalize_graph(g: &GraphView<'_>, root: usize) -> Result<CanonDigest, CanonError> {
    validate_graph_view(g, root)?;
    let n = g.node_count();

    let tarjan = tarjan_reachable(g, root);
    let scc_reaches_cycle = compute_reaches_cycle(g, &tarjan.sccs, &tarjan.node_scc);

    let mut dag_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; n];
    let mut acyclic_nodes = 0usize;
    let mut cyclic_nodes = 0usize;
    let mut encoded_bytes = 0u64;

    let mut scc_id = 0usize;
    while scc_id < tarjan.sccs.len() {
        let members = &tarjan.sccs[scc_id];
        if scc_reaches_cycle[scc_id] {
            cyclic_nodes += members.len();
        } else {
            debug_assert_eq!(members.len(), 1);
            let u = members[0];
            acyclic_nodes += 1;
            let mut w = DigestWriter::new(DOMAIN_DAG_V2);
            w.write_u8(g.kinds[u]);
            w.write_bytes(g.payload_of(u));
            let children = g.children_of(u);
            w.write_u64(children.len() as u64);
            let mut ci = 0usize;
            while ci < children.len() {
                w.write_hash32(&dag_hashes[children[ci] as usize]);
                ci += 1;
            }
            let (hash, bytes) = w.finalize();
            dag_hashes[u] = hash;
            encoded_bytes += bytes;
        }
        scc_id += 1;
    }

    let root_scc = tarjan.node_scc[root] as usize;
    if !scc_reaches_cycle[root_scc] {
        return Ok(CanonDigest {
            version: CANON_VERSION,
            digest: dag_hashes[root],
            stats: CanonStats {
                nodes_visited: tarjan.visited_nodes,
                edges_visited: tarjan.visited_edges,
                acyclic_nodes,
                cyclic_nodes,
                encoded_bytes,
            },
        });
    }

    let (local_ord, order) =
        build_cyclic_preorder(g, root, &tarjan.node_scc, &scc_reaches_cycle, cyclic_nodes);

    let mut w = DigestWriter::new(DOMAIN_CYC_V2);
    w.write_u64(order.len() as u64);
    let mut ord = 0usize;
    while ord < order.len() {
        let u = order[ord];
        w.write_u32(ord as u32);
        w.write_u8(g.kinds[u]);
        w.write_bytes(g.payload_of(u));
        let children = g.children_of(u);
        w.write_u64(children.len() as u64);
        let mut ci = 0usize;
        while ci < children.len() {
            let target = children[ci] as usize;
            let target_scc = tarjan.node_scc[target] as usize;
            if scc_reaches_cycle[target_scc] {
                w.write_u8(1);
                w.write_u32(local_ord[target]);
            } else {
                w.write_u8(0);
                w.write_hash32(&dag_hashes[target]);
            }
            ci += 1;
        }
        ord += 1;
    }
    let (digest, cyc_bytes) = w.finalize();
    encoded_bytes += cyc_bytes;

    Ok(CanonDigest {
        version: CANON_VERSION,
        digest,
        stats: CanonStats {
            nodes_visited: tarjan.visited_nodes,
            edges_visited: tarjan.visited_edges,
            acyclic_nodes,
            cyclic_nodes: order.len(),
            encoded_bytes,
        },
    })
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_tarjan_and_reaches_cycle_no_panic_3nodes() {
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
        let (ords, order) = build_cyclic_preorder(&g, 0, &tarjan.node_scc, &reaches, tarjan.visited_nodes);
        assert_eq!(order.len(), tarjan.visited_nodes);
        assert_eq!(ords[0], 0);
    }
}
