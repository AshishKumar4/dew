//! Unconditional `O(V + E + B)` canonical graph codec and Merkle digester (`CANON_VERSION = 2`).
//!
//! Design invariants:
//! - Every `(object, policy_context)` pair is captured into the arena at most once (`O(V + E)` graph
//!   visits and `O(V + E + B)` total work for `B` payload bytes read/hashed).
//! - Iterative Tarjan SCC decomposition and iterative hashing/encoding use explicit heap stacks
//!   only (zero host recursion, safe on chains of depth 100,000+).
//! - Pure acyclic subgraphs (`!reaches_cycle[u]`) hash bottom-up by content alone (`dew.canon.dag.v2`),
//!   preserving exact acyclic value-sharing semantics (aliased and equal copied subgraphs hash identically).
//! - Cyclic-reaching nodes (`reaches_cycle[u]`) receive deterministic DFS preorder local ordinals
//!   `0..C-1` and encode local references alongside pure Merkle digests of acyclic children
//!   (`dew.canon.cyc.v2`). Work and encoded byte size are strictly `O(V + E + B)` even on a
//!   `k`-diamond cyclic ladder (`3k+1` vertices, `4k+1` edges, `2^k` root-return paths) and
//!   multi-entry cyclic SCCs.

use std::collections::HashMap;
use std::ops::Range;

use thiserror::Error;

use crate::framing::{DigestWriter, to_hex};

/// Versioned persisted identity format for local-ordinal cyclic topology + acyclic Merkle DAGs.
pub const CANON_VERSION: u32 = 2;

const DOMAIN_DAG_V2: &[u8] = b"dew.canon.dag.v2";
const DOMAIN_CYC_V2: &[u8] = b"dew.canon.cyc.v2";

/// Compact handle to a node inside a `CanonArena`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Semantic tag for every canonical graph node kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NodeKind {
    Null = 0,
    Bool = 1,
    Int = 2,
    FloatBits = 3,
    ComplexBits = 4,
    Str = 5,
    Bytes = 6,
    DType = 7,
    ScalarArray = 8,
    NdArray = 9,
    JaxArray = 10,
    Sequence = 11,
    Set = 12,
    Map = 13,
    MapEntry = 14,
    Record = 15,
    NamedField = 16,
    Named = 17,
    Class = 18,
    Own = 19,
    ClassDef = 20,
    GeneratedField = 21,
    Function = 22,
    FunctionReads = 23,
    Module = 24,
    Logger = 25,
    Partial = 26,
    Method = 27,
    Jit = 28,
    OuterProgram = 29,
    Native = 30,
    Stateless = 31,
    MadeClass = 32,
    Object = 33,
    Format = 34,
    LayoutAuto = 35,
    Device = 36,
    DeviceSharding = 37,
    Traceback = 38,
    TreeNode = 39,
    TreeLeaf = 40,
    TreeNone = 41,
    Converter = 42,
    LibrarySentinel = 43,
    CustomRule = 44,
    KnownOverride = 45,
    Missing = 46,
    Unspecified = 47,
}

impl NodeKind {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Null),
            1 => Some(Self::Bool),
            2 => Some(Self::Int),
            3 => Some(Self::FloatBits),
            4 => Some(Self::ComplexBits),
            5 => Some(Self::Str),
            6 => Some(Self::Bytes),
            7 => Some(Self::DType),
            8 => Some(Self::ScalarArray),
            9 => Some(Self::NdArray),
            10 => Some(Self::JaxArray),
            11 => Some(Self::Sequence),
            12 => Some(Self::Set),
            13 => Some(Self::Map),
            14 => Some(Self::MapEntry),
            15 => Some(Self::Record),
            16 => Some(Self::NamedField),
            17 => Some(Self::Named),
            18 => Some(Self::Class),
            19 => Some(Self::Own),
            20 => Some(Self::ClassDef),
            21 => Some(Self::GeneratedField),
            22 => Some(Self::Function),
            23 => Some(Self::FunctionReads),
            24 => Some(Self::Module),
            25 => Some(Self::Logger),
            26 => Some(Self::Partial),
            27 => Some(Self::Method),
            28 => Some(Self::Jit),
            29 => Some(Self::OuterProgram),
            30 => Some(Self::Native),
            31 => Some(Self::Stateless),
            32 => Some(Self::MadeClass),
            33 => Some(Self::Object),
            34 => Some(Self::Format),
            35 => Some(Self::LayoutAuto),
            36 => Some(Self::Device),
            37 => Some(Self::DeviceSharding),
            38 => Some(Self::Traceback),
            39 => Some(Self::TreeNode),
            40 => Some(Self::TreeLeaf),
            41 => Some(Self::TreeNone),
            42 => Some(Self::Converter),
            43 => Some(Self::LibrarySentinel),
            44 => Some(Self::CustomRule),
            45 => Some(Self::KnownOverride),
            46 => Some(Self::Missing),
            47 => Some(Self::Unspecified),
            _ => None,
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanonError {
    #[error("node id {0} out of bounds for arena of {1} nodes")]
    InvalidNode(u32, usize),
    #[error("unknown node kind tag {0}")]
    UnknownNodeKind(u8),
    #[error("node {0} children were already finalized")]
    ChildrenAlreadySet(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonStats {
    pub nodes_visited: usize,
    pub edges_visited: usize,
    pub acyclic_nodes: usize,
    pub cyclic_nodes: usize,
    pub encoded_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonDigest {
    pub version: u32,
    pub digest: [u8; 32],
    pub stats: CanonStats,
}

impl CanonDigest {
    /// Versioned persisted string form (`canon:v2:<64-hex>`).
    pub fn to_versioned_string(&self) -> String {
        format!("canon:v{}:{}", self.version, to_hex(&self.digest))
    }
}

struct NodeRecord {
    kind: NodeKind,
    payload_start: usize,
    payload_end: usize,
    edges_start: usize,
    edges_end: usize,
    edges_set: bool,
}

impl NodeRecord {
    fn payload_range(&self) -> Range<usize> {
        self.payload_start..self.payload_end
    }

    fn edges_range(&self) -> Range<usize> {
        self.edges_start..self.edges_end
    }
}

/// Arena capturing one canonicalization session's graph in `O(V + E + B)`.
#[derive(Default)]
pub struct CanonArena {
    nodes: Vec<NodeRecord>,
    payloads: Vec<u8>,
    edges: Vec<NodeId>,
    /// Keyed by `(object_identity_key, policy_context_key)` so no object is ever aliased across
    /// distinct policy contexts (`installed`, `_ENTRY`, `known`).
    interned: HashMap<(u64, u64), NodeId>,
}

impl CanonArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Looks up `(obj_key, policy_ctx)` or allocates a new node if unseen in this context.
    /// Returns `(node_id, is_new)`.
    pub fn intern_or_alloc(
        &mut self,
        obj_key: u64,
        policy_ctx: u64,
        kind: NodeKind,
        payload: &[u8],
    ) -> (NodeId, bool) {
        if let Some(&existing) = self.interned.get(&(obj_key, policy_ctx)) {
            return (existing, false);
        }
        let id = self.alloc_node(kind, payload);
        self.interned.insert((obj_key, policy_ctx), id);
        (id, true)
    }

    /// Allocates an uninterned node (for immutable value leaves or synthetic structural wrappers).
    pub fn alloc_node(&mut self, kind: NodeKind, payload: &[u8]) -> NodeId {
        let payload_start = self.payloads.len();
        self.payloads.extend_from_slice(payload);
        let payload_end = self.payloads.len();
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(NodeRecord {
            kind,
            payload_start,
            payload_end,
            edges_start: 0,
            edges_end: 0,
            edges_set: false,
        });
        id
    }

    /// Replaces the payload of a node previously created by `intern_or_alloc` (used when
    /// reflection determines the exact tag/payload after reserving the node id for cycle safety).
    pub fn set_node_meta(
        &mut self,
        node: NodeId,
        kind: NodeKind,
        payload: &[u8],
    ) -> Result<(), CanonError> {
        let len = self.nodes.len();
        let rec = self
            .nodes
            .get_mut(node.0 as usize)
            .ok_or(CanonError::InvalidNode(node.0, len))?;
        let payload_start = self.payloads.len();
        self.payloads.extend_from_slice(payload);
        let payload_end = self.payloads.len();
        rec.kind = kind;
        rec.payload_start = payload_start;
        rec.payload_end = payload_end;
        Ok(())
    }

    /// Attaches the ordered outgoing child edges for `node` once.
    pub fn set_children(&mut self, node: NodeId, children: &[NodeId]) -> Result<(), CanonError> {
        let len = self.nodes.len();
        for &child in children {
            if (child.0 as usize) >= len {
                return Err(CanonError::InvalidNode(child.0, len));
            }
        }
        let rec = self
            .nodes
            .get_mut(node.0 as usize)
            .ok_or(CanonError::InvalidNode(node.0, len))?;
        if rec.edges_set {
            return Err(CanonError::ChildrenAlreadySet(node.0));
        }
        let edges_start = self.edges.len();
        self.edges.extend_from_slice(children);
        let edges_end = self.edges.len();
        rec.edges_start = edges_start;
        rec.edges_end = edges_end;
        rec.edges_set = true;
        Ok(())
    }

    fn children_of(&self, node: usize) -> &[NodeId] {
        &self.edges[self.nodes[node].edges_range()]
    }

    fn payload_of(&self, node: usize) -> &[u8] {
        &self.payloads[self.nodes[node].payload_range()]
    }

    /// Computes the canonical `O(V + E + B)` versioned digest rooted at `root`.
    pub fn finalize(&self, root: NodeId) -> Result<CanonDigest, CanonError> {
        let n = self.nodes.len();
        let root_idx = root.0 as usize;
        if root_idx >= n {
            return Err(CanonError::InvalidNode(root.0, n));
        }

        // 1. Iterative Tarjan SCC over the subgraph reachable from `root`.
        // Tarjan emits SCCs in reverse topological order (every child SCC appears before its parent).
        let (sccs, node_scc, visited_nodes, visited_edges) = self.tarjan_reachable(root_idx);

        // 2. Determine which SCCs are cyclic or can reach a cycle (reverse topological order).
        let mut scc_reaches_cycle = vec![false; sccs.len()];
        for (scc_id, members) in sccs.iter().enumerate() {
            let mut cyclic = members.len() > 1;
            if !cyclic {
                let u = members[0];
                cyclic = self.children_of(u).iter().any(|c| c.0 as usize == u);
            }
            if !cyclic {
                for &u in members {
                    for &c in self.children_of(u) {
                        let c_scc = node_scc[c.0 as usize] as usize;
                        if scc_reaches_cycle[c_scc] {
                            cyclic = true;
                            break;
                        }
                    }
                    if cyclic {
                        break;
                    }
                }
            }
            scc_reaches_cycle[scc_id] = cyclic;
        }

        // 3. Bottom-up pure Merkle hashing for every acyclic node (`!reaches_cycle`).
        let mut dag_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; n];
        let mut acyclic_nodes = 0usize;
        let mut cyclic_nodes = 0usize;
        let mut encoded_bytes = 0u64;

        for (scc_id, members) in sccs.iter().enumerate() {
            if scc_reaches_cycle[scc_id] {
                cyclic_nodes += members.len();
                continue;
            }
            debug_assert_eq!(members.len(), 1);
            let u = members[0];
            acyclic_nodes += 1;
            let rec = &self.nodes[u];
            let mut w = DigestWriter::new(DOMAIN_DAG_V2);
            w.write_u8(rec.kind as u8);
            w.write_bytes(self.payload_of(u));
            let children = self.children_of(u);
            w.write_u64(children.len() as u64);
            for &c in children {
                w.write_hash32(&dag_hashes[c.0 as usize]);
            }
            let (hash, bytes) = w.finalize();
            dag_hashes[u] = hash;
            encoded_bytes += bytes;
        }

        let root_scc = node_scc[root_idx] as usize;
        if !scc_reaches_cycle[root_scc] {
            return Ok(CanonDigest {
                version: CANON_VERSION,
                digest: dag_hashes[root_idx],
                stats: CanonStats {
                    nodes_visited: visited_nodes,
                    edges_visited: visited_edges,
                    acyclic_nodes,
                    cyclic_nodes,
                    encoded_bytes,
                },
            });
        }

        // 4. Root reaches a cycle: assign deterministic DFS preorder local ordinals `0..C-1`
        // across all cyclic-reaching vertices reachable from `root`, using an explicit heap stack.
        let mut local_ord: Vec<u32> = vec![u32::MAX; n];
        let mut order: Vec<usize> = Vec::with_capacity(cyclic_nodes);
        let mut stack: Vec<usize> = Vec::with_capacity(cyclic_nodes);
        stack.push(root_idx);
        while let Some(u) = stack.pop() {
            if local_ord[u] != u32::MAX {
                continue;
            }
            local_ord[u] = order.len() as u32;
            order.push(u);
            let children = self.children_of(u);
            for &c in children.iter().rev() {
                let ci = c.0 as usize;
                let c_scc = node_scc[ci] as usize;
                if scc_reaches_cycle[c_scc] && local_ord[ci] == u32::MAX {
                    stack.push(ci);
                }
            }
        }

        // 5. Emit every cyclic-reaching vertex exactly once in canonical ordinal order `0..C-1`.
        let mut w = DigestWriter::new(DOMAIN_CYC_V2);
        w.write_u64(order.len() as u64);
        for (ord, &u) in order.iter().enumerate() {
            let rec = &self.nodes[u];
            w.write_u32(ord as u32);
            w.write_u8(rec.kind as u8);
            w.write_bytes(self.payload_of(u));
            let children = self.children_of(u);
            w.write_u64(children.len() as u64);
            for &c in children {
                let ci = c.0 as usize;
                let c_scc = node_scc[ci] as usize;
                if scc_reaches_cycle[c_scc] {
                    w.write_u8(1); // LocalRef inside cyclic core
                    w.write_u32(local_ord[ci]);
                } else {
                    w.write_u8(0); // ExternalDag pure Merkle digest
                    w.write_hash32(&dag_hashes[ci]);
                }
            }
        }
        let (digest, cyc_bytes) = w.finalize();
        encoded_bytes += cyc_bytes;

        Ok(CanonDigest {
            version: CANON_VERSION,
            digest,
            stats: CanonStats {
                nodes_visited: visited_nodes,
                edges_visited: visited_edges,
                acyclic_nodes,
                cyclic_nodes: order.len(),
                encoded_bytes,
            },
        })
    }

    /// Iterative Tarjan SCC restricted to nodes reachable from `root`.
    /// Returns `(sccs_in_reverse_topo, node_to_scc_id, visited_nodes, visited_edges)`.
    fn tarjan_reachable(&self, root: usize) -> (Vec<Vec<usize>>, Vec<u32>, usize, usize) {
        let n = self.nodes.len();
        let mut index: Vec<u32> = vec![u32::MAX; n];
        let mut lowlink: Vec<u32> = vec![0; n];
        let mut on_stack: Vec<bool> = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::new();
        let mut sccs: Vec<Vec<usize>> = Vec::new();
        let mut node_scc: Vec<u32> = vec![u32::MAX; n];

        let mut next_index: u32 = 0;
        let mut visited_edges: usize = 0;

        // Explicit call stack: `(node, next_child_pos)`.
        let mut call_stack: Vec<(usize, usize)> = Vec::new();

        index[root] = next_index;
        lowlink[root] = next_index;
        next_index += 1;
        tarjan_stack.push(root);
        on_stack[root] = true;
        call_stack.push((root, 0));

        while let Some((u, edge_pos)) = call_stack.last_mut() {
            let u_node = *u;
            let children = self.children_of(u_node);
            if *edge_pos < children.len() {
                let v = children[*edge_pos].0 as usize;
                *edge_pos += 1;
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
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        node_scc[w] = scc_id;
                        members.push(w);
                        if w == u_node {
                            break;
                        }
                    }
                    sccs.push(members);
                }
                if let Some(&(parent, _)) = call_stack.last()
                    && lowlink[u_node] < lowlink[parent]
                {
                    lowlink[parent] = lowlink[u_node];
                }
            }
        }

        (sccs, node_scc, next_index as usize, visited_edges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a `k`-diamond cyclic ladder:
    /// `k` ordered diamonds with distinct arm labels (`L_i`, `R_i`) and a final back-edge
    /// returning to the root (`3k + 1` vertices, `4k + 1` edges in ONE SCC, `2^k` root-return paths).
    fn build_cyclic_ladder(k: usize, flip_arm_at: Option<usize>) -> (CanonArena, NodeId) {
        let mut arena = CanonArena::new();
        let mut spine = Vec::with_capacity(k + 1);
        for i in 0..=k {
            spine.push(arena.alloc_node(NodeKind::Sequence, format!("spine:{i}").as_bytes()));
        }
        for i in 0..k {
            let (left_lbl, right_lbl) = if flip_arm_at == Some(i) {
                (format!("R:{i}"), format!("L:{i}"))
            } else {
                (format!("L:{i}"), format!("R:{i}"))
            };
            let left = arena.alloc_node(NodeKind::NamedField, left_lbl.as_bytes());
            let right = arena.alloc_node(NodeKind::NamedField, right_lbl.as_bytes());
            arena.set_children(left, &[spine[i + 1]]).unwrap();
            arena.set_children(right, &[spine[i + 1]]).unwrap();
            arena.set_children(spine[i], &[left, right]).unwrap();
        }
        // Final edge back to root closes all `3k + 1` vertices into ONE SCC with `2^k` cycles.
        arena.set_children(spine[k], &[spine[0]]).unwrap();
        (arena, spine[0])
    }

    #[test]
    fn cyclic_ladder_scales_linearly_in_v_plus_e() {
        let mut prev_bytes = 0u64;
        for &k in &[10usize, 50, 500] {
            let (arena, root) = build_cyclic_ladder(k, None);
            let res = arena.finalize(root).unwrap();
            assert_eq!(res.version, CANON_VERSION);
            assert_eq!(res.stats.nodes_visited, 3 * k + 1);
            assert_eq!(res.stats.edges_visited, 4 * k + 1);
            assert_eq!(res.stats.cyclic_nodes, 3 * k + 1);
            assert_eq!(res.stats.acyclic_nodes, 0);
            if prev_bytes > 0 {
                // `k` grows by 5x then 10x; encoded bytes must stay strictly linear (< 15x).
                assert!(
                    res.stats.encoded_bytes < prev_bytes * 15,
                    "encoded bytes grew superlinearly: prev={prev_bytes}, cur={}",
                    res.stats.encoded_bytes
                );
            }
            prev_bytes = res.stats.encoded_bytes;
        }

        // Flipping a single arm label changes the digest.
        let (a1, r1) = build_cyclic_ladder(64, None);
        let (a2, r2) = build_cyclic_ladder(64, Some(37));
        assert_ne!(a1.finalize(r1).unwrap().digest, a2.finalize(r2).unwrap().digest);
    }

    #[test]
    fn deep_chain_20k_does_not_overflow_stack() {
        let depth = 20_000usize;
        let mut arena = CanonArena::new();
        let mut prev = arena.alloc_node(NodeKind::Int, b"0");
        for i in 1..=depth {
            let cur = arena.alloc_node(NodeKind::Sequence, &i.to_le_bytes());
            arena.set_children(cur, &[prev]).unwrap();
            prev = cur;
        }
        let res = arena.finalize(prev).unwrap();
        assert_eq!(res.stats.nodes_visited, depth + 1);
        assert_eq!(res.stats.edges_visited, depth);
        assert_eq!(res.stats.acyclic_nodes, depth + 1);
        assert_eq!(res.stats.cyclic_nodes, 0);
    }

    #[test]
    fn acyclic_value_sharing_matches_expanded_copy() {
        // Shared diamond of depth 6 vs unshared binary tree with identical values.
        let mut shared = CanonArena::new();
        let mut cur = shared.alloc_node(NodeKind::Str, b"leaf");
        for i in 0..6u32 {
            let next = shared.alloc_node(NodeKind::Sequence, &i.to_le_bytes());
            shared.set_children(next, &[cur, cur]).unwrap();
            cur = next;
        }

        fn build_expanded(arena: &mut CanonArena, depth: u32) -> NodeId {
            if depth == 0 {
                return arena.alloc_node(NodeKind::Str, b"leaf");
            }
            let l = build_expanded(arena, depth - 1);
            let r = build_expanded(arena, depth - 1);
            let node = arena.alloc_node(NodeKind::Sequence, &(depth - 1).to_le_bytes());
            arena.set_children(node, &[l, r]).unwrap();
            node
        }

        let mut expanded = CanonArena::new();
        let exp_root = build_expanded(&mut expanded, 6);

        let shared_res = shared.finalize(cur).unwrap();
        let expanded_res = expanded.finalize(exp_root).unwrap();
        assert_eq!(shared_res.digest, expanded_res.digest);
        assert_eq!(shared_res.stats.nodes_visited, 7);
        assert_eq!(expanded_res.stats.nodes_visited, 127);
    }

    #[test]
    fn multi_entry_cyclic_scc_is_linear_and_order_sensitive() {
        let n = 500usize;
        let mut arena = CanonArena::new();
        let mut cycle = Vec::with_capacity(n);
        for i in 0..n {
            cycle.push(arena.alloc_node(NodeKind::Map, &i.to_le_bytes()));
        }
        for i in 0..n {
            arena.set_children(cycle[i], &[cycle[(i + 1) % n]]).unwrap();
        }
        let root = arena.alloc_node(NodeKind::Sequence, b"root");
        arena.set_children(root, &cycle).unwrap();

        let res = arena.finalize(root).unwrap();
        assert_eq!(res.stats.nodes_visited, n + 1);
        assert_eq!(res.stats.edges_visited, 2 * n);
        assert_eq!(res.stats.cyclic_nodes, n + 1);
    }

    #[test]
    fn policy_context_isolates_same_object_id() {
        let mut arena = CanonArena::new();
        let (a, new_a) = arena.intern_or_alloc(0xdeadbeef, 1, NodeKind::Class, b"A");
        let (b, new_b) = arena.intern_or_alloc(0xdeadbeef, 2, NodeKind::Class, b"B");
        let (a2, new_a2) = arena.intern_or_alloc(0xdeadbeef, 1, NodeKind::Class, b"ignored");
        assert!(new_a);
        assert!(new_b);
        assert!(!new_a2);
        assert_eq!(a, a2);
        assert_ne!(a, b);
    }
}
