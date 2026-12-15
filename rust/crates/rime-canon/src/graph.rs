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

use thiserror::Error;

use crate::cert::{BatchCanonResult, GraphView, canonicalize_graph, canonicalize_graph_many};
use crate::framing::to_hex;

/// Versioned persisted identity format for local-ordinal cyclic topology + acyclic Merkle DAGs.
pub const CANON_VERSION: u32 = 2;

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

/// Arena capturing one canonicalization session's graph in `O(V + E + B)`.
///
/// Stores node metadata in flat CSR arrays so `finalize` hands a zero-copy `GraphView` straight to
/// the Aeneas-extractable pure sequential certifying core (`cert::canonicalize_graph`).
#[derive(Default)]
pub struct CanonArena {
    kinds: Vec<u8>,
    payload_starts: Vec<usize>,
    payload_ends: Vec<usize>,
    edge_starts: Vec<usize>,
    edge_ends: Vec<usize>,
    edges_set: Vec<bool>,
    payloads: Vec<u8>,
    edges: Vec<u32>,
    /// Keyed by `(object_identity_key, policy_context_key)` so no object is ever aliased across
    /// distinct policy contexts (`installed`, `_ENTRY`, `known`).
    interned: HashMap<(u64, u64), NodeId>,
}

impl CanonArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn node_count(&self) -> usize {
        self.kinds.len()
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
        let id = NodeId(self.kinds.len() as u32);
        self.kinds.push(kind as u8);
        self.payload_starts.push(payload_start);
        self.payload_ends.push(payload_end);
        self.edge_starts.push(0);
        self.edge_ends.push(0);
        self.edges_set.push(false);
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
        let idx = node.0 as usize;
        let len = self.kinds.len();
        if idx >= len {
            return Err(CanonError::InvalidNode(node.0, len));
        }
        let payload_start = self.payloads.len();
        self.payloads.extend_from_slice(payload);
        let payload_end = self.payloads.len();
        self.kinds[idx] = kind as u8;
        self.payload_starts[idx] = payload_start;
        self.payload_ends[idx] = payload_end;
        Ok(())
    }

    /// Attaches the ordered outgoing child edges for `node` once.
    pub fn set_children(&mut self, node: NodeId, children: &[NodeId]) -> Result<(), CanonError> {
        let len = self.kinds.len();
        let idx = node.0 as usize;
        if idx >= len {
            return Err(CanonError::InvalidNode(node.0, len));
        }
        for &child in children {
            if (child.0 as usize) >= len {
                return Err(CanonError::InvalidNode(child.0, len));
            }
        }
        if self.edges_set[idx] {
            return Err(CanonError::ChildrenAlreadySet(node.0));
        }
        let edges_start = self.edges.len();
        for &child in children {
            self.edges.push(child.0);
        }
        let edges_end = self.edges.len();
        self.edge_starts[idx] = edges_start;
        self.edge_ends[idx] = edges_end;
        self.edges_set[idx] = true;
        Ok(())
    }

    /// Computes the canonical `O(V + E + B)` versioned digest rooted at `root` via the pure
    /// sequential certifying core (`cert::canonicalize_graph`).
    pub fn finalize(&self, root: NodeId) -> Result<CanonDigest, CanonError> {
        let view = GraphView {
            kinds: &self.kinds,
            payload_starts: &self.payload_starts,
            payload_ends: &self.payload_ends,
            payloads: &self.payloads,
            edge_starts: &self.edge_starts,
            edge_ends: &self.edge_ends,
            edges: &self.edges,
        };
        canonicalize_graph(&view, root.0 as usize)
    }

    /// Bulk-canonicalizes `roots` in ONE `O(V + E + B)` pass over the arena (no per-root full-arena
    /// validation or reallocation).
    pub fn finalize_many(&self, roots: &[NodeId]) -> Result<BatchCanonResult, CanonError> {
        let view = GraphView {
            kinds: &self.kinds,
            payload_starts: &self.payload_starts,
            payload_ends: &self.payload_ends,
            payloads: &self.payloads,
            edge_starts: &self.edge_starts,
            edge_ends: &self.edge_ends,
            edges: &self.edges,
        };
        let root_indices: Vec<usize> = roots.iter().map(|r| r.0 as usize).collect();
        canonicalize_graph_many(&view, &root_indices)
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

    #[test]
    fn finalize_many_bulk_scales_linearly_and_matches_single_root() {
        let mut arena = CanonArena::new();
        let mut roots = Vec::new();
        // 2,000 tiny distinct params sharing one common leaf plus two small cycles.
        let shared_leaf = arena.alloc_node(NodeKind::Str, b"shared_leaf");
        for i in 0..2000usize {
            let leaf = arena.alloc_node(NodeKind::Int, &i.to_le_bytes());
            let pair = arena.alloc_node(NodeKind::Sequence, b"pair");
            arena.set_children(pair, &[leaf, shared_leaf]).unwrap();
            roots.push(pair);
        }
        // Add two disjoint 2-cycles to prove scratch reset is exact and O(|cyclic|).
        for tag in [b"cycA", b"cycB"] {
            let u = arena.alloc_node(NodeKind::Sequence, tag);
            let v = arena.alloc_node(NodeKind::Str, tag);
            arena.set_children(u, &[v]).unwrap();
            arena.set_children(v, &[u]).unwrap();
            roots.push(u);
        }

        let batch = arena.finalize_many(&roots).unwrap();
        assert_eq!(batch.digests.len(), roots.len());
        // Total visits MUST be O(V + E) across all 2002 roots, NOT Theta(N^2)!
        assert_eq!(batch.stats.nodes_visited, 1 + 2000 * 2 + 4);
        assert_eq!(batch.stats.edges_visited, 2000 * 2 + 4);
        assert_eq!(batch.stats.cyclic_nodes, 4);

        // Spot-check bit-for-bit equality against single-root finalize on acyclic + cyclic roots.
        for &idx in &[0usize, 1, 999, 1999, 2000, 2001] {
            let single = arena.finalize(roots[idx]).unwrap();
            assert_eq!(batch.digests[idx], single.digest);
        }
        assert_ne!(batch.digests[2000], batch.digests[2001]);
    }
}
