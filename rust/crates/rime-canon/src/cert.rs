//! Aeneas-extractable pure safe sequential Rust certifying core for exact graph canonicalization
//! and ordered-root document hashing (`CANON_VERSION = 4`).
//!
//! Complexity bound:
//! - Ordered graphs: unconditional `O(V + E + B)` (zero sorting, zero per-root re-traversal).
//! - Graphs with unordered collections (`UnorderedSet` / `UnorderedMap`):
//!   `O(V + E + B + sum_{u in unordered} d(u) log d(u))`, ordering each unordered container ONCE
//!   and counting every comparison honestly in `CanonStats::sort_comparisons`.
//! - Never silently promotes iteration position (`orig_pos`) to a portable tie-break: if any two
//!   unordered entries involving a cyclic key, cyclic value, or cyclic member still tie after
//!   order-independent 1-hop structural discrimination, `CanonStats::unordered_cyclic_tie` is set
//!   to `true` so callers keep the capture execution-local (non-portable).
//! - Each vertex's 1-hop discriminator is memoized ONCE across the graph, guaranteeing strict
//!   `O(V + E + B + sum_{u in unordered} d(u) log d(u))` total work (never `Theta(N^2)` even when
//!   `N` distinct keys share one degree-`N` cyclic value).
//!
//! This module IS the production canonicalizer called directly by `CanonArena::finalize` and
//! `CanonArena::finalize_many` — never a parallel model. It uses only flat slices, index vectors,
//! structs/enums, and simple structured `while` loops (zero sorting, zero `HashMap`/`BTreeMap`,
//! zero closures, zero `break`, `#![forbid(unsafe_code)]`) so Charon + Aeneas can extract it
//! directly to Lean 4 and Kani can verify panic/OOB freedom.
//!
//! Versioned Contract (`CANON_VERSION = 4`):
//! 1. One iterative multi-root Tarjan SCC pass visits each reachable vertex and edge once (`O(V + E)`),
//!    producing SCCs in reverse topological order.
//! 2. `compute_reaches_cycle` marks each SCC that is cyclic or reaches a cycle (`O(V + E)`).
//! 3. Every pure acyclic vertex (`!reaches_cycle[u]`) hashes ONCE bottom-up via `DOMAIN_DAG_V4`
//!    (`O(V_acyc + E_acyc + B_acyc)`), preserving exact acyclic value-sharing semantics (aliased
//!    and equal copied subgraphs hash identically, independent of other roots).
//! 4. All cyclic-reaching roots in the ordered root sequence `roots` share ONE single iterative
//!    DFS preorder traversal (`O(V_cyc + E_cyc + B_cyc)` total, ZERO per-root re-traversal and
//!    ZERO sorting), assigning sequential canonical ordinals `0..C-1` on first visit and encoding
//!    exact ordered child edges (`Acyclic(hash)` or `CyclicBackref(local_ord)`) into one
//!    document-scoped cyclic-table digest (`DOMAIN_CYC_DOC_V4`). Each cyclic-reaching root `r`
//!    receives `H(DOMAIN_CYC_DOC_ROOT_V4, cyc_doc_digest, local_ord[r])`.
//!    - Standalone `finalize(root)` is a one-root document (`roots = &[root]`, `local_ord[root] = 0`).
//!    - Multi-root `finalize_many(roots)` is explicitly **document-scoped** over the caller's
//!      program-occurrence-ordered root sequence (allocation-order invariant, exact up to ordered
//!      rooted-graph isomorphism — distinguishes e.g. `A[i]=[A[i+1],A[i+2]]` vs `B[i]=[B[i+1],B[i+3]]`
//!      mod 4 with zero bisimulation collisions).
//! 5. Every graph visit across Tarjan, DAG hashing, cyclic DFS preorder, and cyclic document
//!    encoding is counted honestly in `CanonStats` (zero uncounted work).

use crate::framing::DigestWriter;
use crate::graph::{CANON_VERSION, CanonDigest, CanonError, CanonStats};

const DOMAIN_DAG_V4: &[u8] = b"dew.canon.dag.v4";
const DOMAIN_CYC_DOC_V4: &[u8] = b"dew.canon.cyc_doc.v4";
const DOMAIN_CYC_DOC_ROOT_V4: &[u8] = b"dew.canon.cyc_doc_root.v4";
const DOMAIN_SHALLOW_V4: &[u8] = b"dew.canon.shallow.v4";
const DOMAIN_CHILD_TAG_V4: &[u8] = b"dew.canon.child_tag.v4";

const KIND_MAP_ENTRY: u8 = 14;
const KIND_UNORDERED_SET: u8 = 48;
const KIND_UNORDERED_MAP: u8 = 49;

/// Deterministic sort key for unordered set/map children, derived strictly from cached bottom-up
/// Merkle digests (for acyclic nodes) and memoized order-independent 1-hop discriminators (for
/// cyclic nodes) — zero mini-encoders, zero per-occurrence quadratic re-traversal.
///
/// `sort_rank` bit layout: `(u32::from(key_cyclic) << 1) | u32::from(val_cyclic)` (`0` iff every
/// endpoint is pure acyclic; nonzero whenever key, value, or member reaches a cycle).
/// Pre-unpacks the two 32-byte digests ONCE into big-endian `u64` scalar words so sorting pays
/// `O(d)` byte-swaps instead of `O(d log d)` and avoids nested `[u8; 32]` fields inside the struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct EdgeSortKey {
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    sort_rank: u32,
    extra_deg: u32,
    orig_pos: u32,
    child: u32,
}

#[inline]
fn bytes32_to_be_words(a: &[u8; 32]) -> (u64, u64, u64, u64) {
    (
        u64::from_be_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]),
        u64::from_be_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]),
        u64::from_be_bytes([a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23]]),
        u64::from_be_bytes([a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31]]),
    )
}

impl EdgeSortKey {
    #[inline]
    fn from_digests(
        sort_rank: u32,
        primary: &[u8; 32],
        secondary: &[u8; 32],
        extra_deg: u32,
        orig_pos: u32,
        child: u32,
    ) -> Self {
        let (p0, p1, p2, p3) = bytes32_to_be_words(primary);
        let (s0, s1, s2, s3) = bytes32_to_be_words(secondary);
        Self {
            p0,
            p1,
            p2,
            p3,
            s0,
            s1,
            s2,
            s3,
            sort_rank,
            extra_deg,
            orig_pos,
            child,
        }
    }
}

/// Exact lexicographic comparison of two 32-byte digests (unrolled 4 fixed big-endian u64 words;
/// Aeneas-clean and zero loop overhead in both native codegen and CBMC).
#[inline]
fn bytes32_cmp(a: &[u8; 32], b: &[u8; 32]) -> i8 {
    let (wa0, wa1, wa2, wa3) = bytes32_to_be_words(a);
    let (wb0, wb1, wb2, wb3) = bytes32_to_be_words(b);
    words4_cmp(wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn words4_cmp(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    b0: u64,
    b1: u64,
    b2: u64,
    b3: u64,
) -> i8 {
    if a0 != b0 {
        return if a0 < b0 { -1 } else { 1 };
    }
    if a1 != b1 {
        return if a1 < b1 { -1 } else { 1 };
    }
    if a2 != b2 {
        return if a2 < b2 { -1 } else { 1 };
    }
    if a3 != b3 {
        return if a3 < b3 { -1 } else { 1 };
    }
    0
}

#[inline]
fn edge_key_same_structure(a: &EdgeSortKey, b: &EdgeSortKey) -> bool {
    a.sort_rank == b.sort_rank
        && a.p0 == b.p0
        && a.p1 == b.p1
        && a.p2 == b.p2
        && a.p3 == b.p3
        && a.s0 == b.s0
        && a.s1 == b.s1
        && a.s2 == b.s2
        && a.s3 == b.s3
        && a.extra_deg == b.extra_deg
}

#[inline]
fn edge_key_less(a: &EdgeSortKey, b: &EdgeSortKey, sort_comparisons: &mut usize) -> bool {
    *sort_comparisons += 1;
    if a.sort_rank != b.sort_rank {
        return a.sort_rank < b.sort_rank;
    }
    let c1 = words4_cmp(a.p0, a.p1, a.p2, a.p3, b.p0, b.p1, b.p2, b.p3);
    if c1 != 0 {
        return c1 < 0;
    }
    let c2 = words4_cmp(a.s0, a.s1, a.s2, a.s3, b.s0, b.s1, b.s2, b.s3);
    if c2 != 0 {
        return c2 < 0;
    }
    if a.extra_deg != b.extra_deg {
        return a.extra_deg < b.extra_deg;
    }
    a.orig_pos < b.orig_pos
}

/// Pure safe sequential Aeneas-clean heapsort for fixed 32-byte digests (`O(k log k)` worst-case).
fn sift_down_bytes32(
    arr: &mut [[u8; 32]],
    start: usize,
    end: usize,
    sort_comparisons: &mut usize,
) {
    let mut root = start;
    let mut cont = true;
    let mut steps = 0usize;
    while cont && steps < end {
        steps += 1;
        let left = 2 * root + 1;
        if left >= end {
            cont = false;
        } else {
            let mut swap = root;
            *sort_comparisons += 1;
            if bytes32_cmp(&arr[swap], &arr[left]) < 0 {
                swap = left;
            }
            let right = left + 1;
            if right < end {
                *sort_comparisons += 1;
                if bytes32_cmp(&arr[swap], &arr[right]) < 0 {
                    swap = right;
                }
            }
            if swap == root {
                cont = false;
            } else {
                let tmp = arr[root];
                arr[root] = arr[swap];
                arr[swap] = tmp;
                root = swap;
            }
        }
    }
}

fn heapsort_bytes32(arr: &mut [[u8; 32]], sort_comparisons: &mut usize) {
    let len = arr.len();
    if len < 2 {
        return;
    }
    let mut start = len / 2;
    while start > 0 {
        start -= 1;
        sift_down_bytes32(arr, start, len, sort_comparisons);
    }
    let mut end = len;
    while end > 1 {
        end -= 1;
        let tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        sift_down_bytes32(arr, 0, end, sort_comparisons);
    }
}

/// Swaps two `EdgeSortKey` entries field-by-field (same machine code under LLVM `--release`,
/// Aeneas-clean, and zero nested-array `memcpy` loops).
#[inline]
fn swap_edge_keys(arr: &mut [EdgeSortKey], i: usize, j: usize) {
    let p0 = arr[i].p0;
    arr[i].p0 = arr[j].p0;
    arr[j].p0 = p0;
    let p1 = arr[i].p1;
    arr[i].p1 = arr[j].p1;
    arr[j].p1 = p1;
    let p2 = arr[i].p2;
    arr[i].p2 = arr[j].p2;
    arr[j].p2 = p2;
    let p3 = arr[i].p3;
    arr[i].p3 = arr[j].p3;
    arr[j].p3 = p3;
    let s0 = arr[i].s0;
    arr[i].s0 = arr[j].s0;
    arr[j].s0 = s0;
    let s1 = arr[i].s1;
    arr[i].s1 = arr[j].s1;
    arr[j].s1 = s1;
    let s2 = arr[i].s2;
    arr[i].s2 = arr[j].s2;
    arr[j].s2 = s2;
    let s3 = arr[i].s3;
    arr[i].s3 = arr[j].s3;
    arr[j].s3 = s3;
    let sr = arr[i].sort_rank;
    arr[i].sort_rank = arr[j].sort_rank;
    arr[j].sort_rank = sr;
    let ed = arr[i].extra_deg;
    arr[i].extra_deg = arr[j].extra_deg;
    arr[j].extra_deg = ed;
    let op = arr[i].orig_pos;
    arr[i].orig_pos = arr[j].orig_pos;
    arr[j].orig_pos = op;
    let ch = arr[i].child;
    arr[i].child = arr[j].child;
    arr[j].child = ch;
}

/// Pure safe sequential Aeneas-clean heapsort (`O(k log k)` worst-case, zero closures/breaks).
fn sift_down_edge_keys(
    arr: &mut [EdgeSortKey],
    start: usize,
    end: usize,
    sort_comparisons: &mut usize,
) {
    let mut root = start;
    let mut cont = true;
    let mut steps = 0usize;
    while cont && steps < end {
        steps += 1;
        let left = root * 2 + 1;
        if left >= end {
            cont = false;
        } else {
            let mut swap = root;
            if edge_key_less(&arr[swap], &arr[left], sort_comparisons) {
                swap = left;
            }
            let right = left + 1;
            if right < end && edge_key_less(&arr[swap], &arr[right], sort_comparisons) {
                swap = right;
            }
            if swap == root {
                cont = false;
            } else {
                swap_edge_keys(arr, root, swap);
                root = swap;
            }
        }
    }
}

fn heapsort_edge_keys(arr: &mut [EdgeSortKey], sort_comparisons: &mut usize) {
    let len = arr.len();
    if len < 2 {
        return;
    }
    let mut start = len / 2;
    while start > 0 {
        start -= 1;
        sift_down_edge_keys(arr, start, len, sort_comparisons);
    }
    let mut end = len;
    while end > 1 {
        end -= 1;
        swap_edge_keys(arr, 0, end);
        sift_down_edge_keys(arr, 0, end, sort_comparisons);
    }
}

/// Memoized O(1) order-independent tag for a single child vertex `ch` used inside 1-hop
/// discriminators so each vertex's raw payload bytes are hashed at most once across the graph.
#[allow(clippy::too_many_arguments)]
fn shallow_node_tag(
    g: GraphView<'_>,
    ch: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    encoded_bytes: &mut u64,
) -> [u8; 32] {
    if shallow_computed[ch] {
        return shallow_cache[ch];
    }
    let mut w = DigestWriter::new(DOMAIN_CHILD_TAG_V4);
    if !scc_reaches_cycle[node_scc[ch] as usize] {
        w.write_u8(0);
        w.write_hash32(&dag_hashes[ch]);
    } else {
        w.write_u8(1);
        w.write_u8(g.kinds[ch]);
        w.write_range(g.payloads, g.payload_starts[ch], g.payload_ends[ch]);
        w.write_u64((g.edge_ends[ch] - g.edge_starts[ch]) as u64);
    }
    let (h, b) = w.finalize();
    *encoded_bytes += b;
    shallow_cache[ch] = h;
    shallow_computed[ch] = true;
    h
}

/// Memoized 1-hop structural discriminator for a cyclic-reaching vertex `u`.
///
/// Computed AT MOST ONCE per vertex `u` across the entire canonicalization pass (`disc_computed[u]`),
/// bounding total work across all unordered containers to `O(V + E + B + sum_{u in unordered} d(u) log d(u))`.
/// - For ordered nodes (`!is_unordered_kind`), hashes direct children in exact edge order.
/// - For unordered nodes (`UnorderedSet` / `UnorderedMap`), hashes the sorted multiset of
///   direct-child tags so raw iteration order of nested unordered keys can NEVER change the digest.
#[allow(clippy::too_many_arguments)]
fn get_cyclic_discriminator(
    g: GraphView<'_>,
    u: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    disc_computed: &mut [bool],
    disc_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
    sort_comparisons: &mut usize,
) -> [u8; 32] {
    if disc_computed[u] {
        return disc_cache[u];
    }
    let mut w = DigestWriter::new(DOMAIN_SHALLOW_V4);
    let kind = g.kinds[u];
    w.write_u8(kind);
    w.write_range(g.payloads, g.payload_starts[u], g.payload_ends[u]);
    let es = g.edge_starts[u];
    let ee = g.edge_ends[u];
    w.write_u64((ee - es) as u64);
    if is_unordered_kind(kind) {
        let mut tags = unordered_child_tags(
            g,
            kind,
            es,
            ee,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            work_edges,
            encoded_bytes,
        );
        heapsort_bytes32(&mut tags, sort_comparisons);
        write_hashes(&mut w, &tags);
    } else {
        write_child_tags(
            &mut w,
            g,
            es,
            ee,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            work_edges,
            encoded_bytes,
        );
    }
    let (h, b) = w.finalize();
    *encoded_bytes += b;
    disc_cache[u] = h;
    disc_computed[u] = true;
    h
}

/// The tags of an unordered container's children at `g.edges[from..to]`, in edge order, counting
/// each edge.
#[allow(clippy::too_many_arguments)]
fn unordered_child_tags(
    g: GraphView<'_>,
    kind: u8,
    from: usize,
    to: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
) -> Vec<[u8; 32]> {
    let mut tags: Vec<[u8; 32]> = Vec::with_capacity(to - from);
    let mut ei = from;
    while ei < to {
        *work_edges += 1;
        let tag = unordered_child_tag(
            g,
            kind,
            g.edges[ei] as usize,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            work_edges,
            encoded_bytes,
        );
        tags.push(tag);
        ei += 1;
    }
    tags
}

/// Writes each hash of `hashes`, in order.
fn write_hashes(w: &mut DigestWriter, hashes: &[[u8; 32]]) {
    let mut i = 0usize;
    while i < hashes.len() {
        w.write_hash32(&hashes[i]);
        i += 1;
    }
}

/// The tag of an unordered container's child `ch`: a map entry of two children by its key's and
/// value's shallow tags, any other child by its own.
#[allow(clippy::too_many_arguments)]
fn unordered_child_tag(
    g: GraphView<'_>,
    kind: u8,
    ch: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
) -> [u8; 32] {
    if kind == KIND_UNORDERED_MAP
        && g.kinds[ch] == KIND_MAP_ENTRY
        && g.edge_ends[ch] - g.edge_starts[ch] == 2
    {
        let pair = g.edge_starts[ch];
        *work_edges += 2;
        let kt = shallow_node_tag(
            g,
            g.edges[pair] as usize,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            encoded_bytes,
        );
        let vt = shallow_node_tag(
            g,
            g.edges[pair + 1] as usize,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            encoded_bytes,
        );
        let mut pw = DigestWriter::new(DOMAIN_CHILD_TAG_V4);
        pw.write_u8(2);
        pw.write_hash32(&kt);
        pw.write_hash32(&vt);
        let (ph, pb) = pw.finalize();
        *encoded_bytes += pb;
        ph
    } else {
        shallow_node_tag(
            g,
            ch,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            encoded_bytes,
        )
    }
}

/// Writes the shallow tag of each child at `g.edges[from..to]`, in edge order, counting each edge.
#[allow(clippy::too_many_arguments)]
fn write_child_tags(
    w: &mut DigestWriter,
    g: GraphView<'_>,
    from: usize,
    to: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
) {
    let mut ei = from;
    while ei < to {
        *work_edges += 1;
        let tag = shallow_node_tag(
            g,
            g.edges[ei] as usize,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            encoded_bytes,
        );
        w.write_hash32(&tag);
        ei += 1;
    }
}

#[inline]
fn is_unordered_kind(kind: u8) -> bool {
    kind == KIND_UNORDERED_SET || kind == KIND_UNORDERED_MAP
}

/// Computes canonical child order for an unordered set/map node `u` ONCE in `O(d log d)`.
/// Sets `*unordered_cyclic_tie = true` if ANY two distinct entries involving a cyclic key, cyclic
/// value, or cyclic member (`sort_rank != 0`) tie structurally (so callers NEVER silently promote
/// iteration order into a portable key).
#[allow(clippy::too_many_arguments)]
fn sorted_unordered_children(
    g: GraphView<'_>,
    u: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    disc_computed: &mut [bool],
    disc_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
    sort_comparisons: &mut usize,
    unordered_cyclic_tie: &mut bool,
) -> Vec<u32> {
    let es = g.edge_starts[u];
    let ee = g.edge_ends[u];
    let kind = g.kinds[u];
    let mut keys: Vec<EdgeSortKey> = Vec::with_capacity(ee - es);
    let mut ci = 0usize;
    while es + ci < ee {
        let child = g.edges[es + ci];
        let c = child as usize;
        let key = if kind == KIND_UNORDERED_MAP
            && g.kinds[c] == KIND_MAP_ENTRY
            && g.edge_ends[c] - g.edge_starts[c] == 2
        {
            let k_node = g.edges[g.edge_starts[c]] as usize;
            let v_node = g.edges[g.edge_starts[c] + 1] as usize;
            let k_cyc = scc_reaches_cycle[node_scc[k_node] as usize];
            let v_cyc = scc_reaches_cycle[node_scc[v_node] as usize];
            let primary = if k_cyc {
                get_cyclic_discriminator(
                    g,
                    k_node,
                    node_scc,
                    scc_reaches_cycle,
                    dag_hashes,
                    shallow_computed,
                    shallow_cache,
                    disc_computed,
                    disc_cache,
                    work_edges,
                    encoded_bytes,
                    sort_comparisons,
                )
            } else {
                dag_hashes[k_node]
            };
            let secondary = if v_cyc {
                get_cyclic_discriminator(
                    g,
                    v_node,
                    node_scc,
                    scc_reaches_cycle,
                    dag_hashes,
                    shallow_computed,
                    shallow_cache,
                    disc_computed,
                    disc_cache,
                    work_edges,
                    encoded_bytes,
                    sort_comparisons,
                )
            } else {
                dag_hashes[v_node]
            };
            let extra_deg = if k_cyc {
                (g.edge_ends[k_node] - g.edge_starts[k_node]) as u32
            } else if v_cyc {
                (g.edge_ends[v_node] - g.edge_starts[v_node]) as u32
            } else {
                0
            };
            let sort_rank = (u32::from(k_cyc) << 1) | u32::from(v_cyc);
            EdgeSortKey::from_digests(sort_rank, &primary, &secondary, extra_deg, ci as u32, child)
        } else {
            let c_cyc = scc_reaches_cycle[node_scc[c] as usize];
            let primary = if c_cyc {
                get_cyclic_discriminator(
                    g,
                    c,
                    node_scc,
                    scc_reaches_cycle,
                    dag_hashes,
                    shallow_computed,
                    shallow_cache,
                    disc_computed,
                    disc_cache,
                    work_edges,
                    encoded_bytes,
                    sort_comparisons,
                )
            } else {
                dag_hashes[c]
            };
            let zero = [0u8; 32];
            EdgeSortKey::from_digests(
                if c_cyc { 3 } else { 0 },
                &primary,
                &zero,
                if c_cyc {
                    (g.edge_ends[c] - g.edge_starts[c]) as u32
                } else {
                    0
                },
                ci as u32,
                child,
            )
        };
        keys.push(key);
        ci += 1;
    }
    heapsort_edge_keys(&mut keys, sort_comparisons);
    let mut out = Vec::with_capacity(keys.len());
    let mut i = 0usize;
    while i < keys.len() {
        if i > 0
            && keys[i].sort_rank != 0
            && keys[i].child != keys[i - 1].child
            && edge_key_same_structure(&keys[i - 1], &keys[i])
        {
            *unordered_cyclic_tie = true;
        }
        out.push(keys[i].child);
        i += 1;
    }
    out
}

/// Zero-copy flat CSR view of a canonicalization graph.
#[derive(Clone, Copy)]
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
/// Stored as a flat CSR `(scc_offsets, scc_members)` so Tarjan performs zero per-SCC heap allocations.
pub struct TarjanResult {
    /// CSR offsets into `scc_members` (length `num_sccs + 1`, reverse topological SCC order).
    pub scc_offsets: Vec<usize>,
    /// Flat packed SCC member vertices (`scc_offsets[id]..scc_offsets[id + 1]`).
    pub scc_members: Vec<usize>,
    /// Map from node index to its SCC id (`u32::MAX` if unreachable from any root).
    pub node_scc: Vec<u32>,
    pub visited_nodes: usize,
    pub visited_edges: usize,
}

impl TarjanResult {
    #[inline]
    pub fn scc_count(&self) -> usize {
        self.scc_offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn scc_slice(&self, scc_id: usize) -> &[usize] {
        &self.scc_members[self.scc_offsets[scc_id]..self.scc_offsets[scc_id + 1]]
    }
}

/// Output of single-pass `O(V + E + B)` ordered-root document canonicalization.
#[derive(Debug, Clone)]
pub struct BatchCanonResult {
    pub digests: Vec<[u8; 32]>,
    pub stats: CanonStats,
}

/// Validates all CSR slice bounds of `g` once so every downstream index is guaranteed in-bounds.
pub fn validate_graph_arena(g: &GraphView<'_>) -> Result<(), CanonError> {
    match arena_valid(*g) {
        Ok(_) => Ok(()),
        Err(e) => Err(e),
    }
}

/// `validate_graph_arena` over a copy of the view (loops read a view held by value).
fn arena_valid(g: GraphView<'_>) -> Result<GraphSize, CanonError> {
    let n = g.node_count();
    if n > u32::MAX as usize {
        return Err(CanonError::TooLarge("more than u32::MAX nodes"));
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
    // The first invalid node: one whose payload or edge range is out of bounds, or an edge's target
    // past the last node. Ranges may overlap: each vertex's are counted, shared or not.
    let mut invalid: Option<u32> = None;
    let mut counted = true;
    let mut edge_positions = 0usize;
    let mut payload_bytes = 0u64;
    let mut u = 0usize;
    while invalid.is_none() && counted && u < n {
        let ps = g.payload_starts[u];
        let pe = g.payload_ends[u];
        let es = g.edge_starts[u];
        let ee = g.edge_ends[u];
        if ps > pe || pe > plen || es > ee || ee > elen {
            invalid = Some(u as u32);
        } else {
            let mut ei = es;
            while invalid.is_none() && ei < ee {
                if g.edges[ei] as usize >= n {
                    invalid = Some(g.edges[ei]);
                }
                ei += 1;
            }
            match (
                edge_positions.checked_add(ee - es),
                payload_bytes.checked_add((pe - ps) as u64),
            ) {
                (Some(edges), Some(bytes)) if ee - es <= u32::MAX as usize => {
                    edge_positions = edges;
                    payload_bytes = bytes;
                }
                _ => counted = false,
            }
        }
        u += 1;
    }
    if let Some(node) = invalid {
        return Err(CanonError::InvalidNode(node, n));
    }
    // What canonicalization counts (`CanonStats`), bounded from the graph's size: at most 4 visits
    // a node (Tarjan, DAG hashing, preorder, document), 8 an edge position (Tarjan, DAG hashing,
    // three in a discriminator, preorder, document), and two heapsorts of each container's `d`
    // children, each at most `3d/2` sift-downs of 2 comparisons a level, `usize::BITS` levels.
    let bits = usize::BITS as usize;
    match (n.checked_mul(4), edge_positions.checked_mul(8 * bits)) {
        (Some(_), Some(_)) if counted => Ok(GraphSize {
            edge_positions,
            payload_bytes,
        }),
        _ => Err(CanonError::TooLarge(
            "a container of more than u32::MAX children, or more visits than usize counts",
        )),
    }
}

/// A valid graph's size, which bounds what canonicalizing it counts: its edge positions
/// (`sum_u deg(u)`, a shared range counted for each vertex) and its payload bytes (likewise).
#[derive(Clone, Copy)]
struct GraphSize {
    edge_positions: usize,
    payload_bytes: u64,
}

/// Whether the bytes canonicalizing a graph of `n` nodes and `size` from `roots` roots encodes fit
/// a `u64`: at most 256 a node, an edge position and a root (domains, length prefixes, kinds,
/// counts, ordinals and child hashes) beside each payload written at most 4 times (shallow tag,
/// discriminator, DAG hash or document).
fn encoded_fits(n: usize, size: GraphSize, roots: usize) -> bool {
    match (n as u64).checked_add(size.edge_positions as u64) {
        Some(items) => match items.checked_add(roots as u64) {
            Some(items) => match (items.checked_mul(256), size.payload_bytes.checked_mul(4)) {
                (Some(fixed), Some(payloads)) => fixed.checked_add(payloads).is_some(),
                _ => false,
            },
            None => false,
        },
        None => false,
    }
}

/// Validates CSR slice bounds and checks that `root` is a valid node index.
pub fn validate_graph_view(g: &GraphView<'_>, root: usize) -> Result<(), CanonError> {
    let n = g.node_count();
    if root >= n {
        return Err(CanonError::InvalidNode(root as u32, n));
    }
    validate_graph_arena(g)
}

/// Pops the SCC rooted at `root` off the Tarjan stack (down to and including `root`) into
/// `scc_members[members_len..]` as SCC `scc_id`. Returns the stack's and the members' new lengths.
#[allow(clippy::too_many_arguments)]
fn pop_scc(
    root: usize,
    scc_id: u32,
    tarjan_stack: &[usize],
    mut tarjan_top: usize,
    on_stack: &mut [bool],
    node_scc: &mut [u32],
    scc_members: &mut [usize],
    mut members_len: usize,
) -> (usize, usize) {
    let mut done = false;
    while !done && tarjan_top > 0 {
        tarjan_top -= 1;
        let w = tarjan_stack[tarjan_top];
        on_stack[w] = false;
        node_scc[w] = scc_id;
        scc_members[members_len] = w;
        members_len += 1;
        done = w == root;
    }
    (tarjan_top, members_len)
}

/// Pure slice-only Aeneas-extractable core for iterative multi-root Tarjan SCC (`O(V + E)`,
/// zero heap allocation). Production `tarjan_multi_root` allocates the flat buffers once and
/// delegates directly here. `call_edge[k]` is the position in `g.edges` of the next edge of
/// `call_node[k]` to visit. Returns `(scc_count, members_len, visited_nodes, visited_edges)`.
#[allow(clippy::too_many_arguments)]
fn tarjan_multi_root_core(
    g: GraphView<'_>,
    roots: &[usize],
    index: &mut [u32],
    lowlink: &mut [u32],
    on_stack: &mut [bool],
    tarjan_stack: &mut [usize],
    call_node: &mut [usize],
    call_edge: &mut [usize],
    scc_offsets: &mut [usize],
    scc_members: &mut [usize],
    node_scc: &mut [u32],
) -> (usize, usize, usize, usize) {
    let mut tarjan_top: usize = 0;
    let mut scc_count: usize = 0;
    let mut members_len: usize = 0;
    let mut next_index: u32 = 0;
    let mut visited_edges: usize = 0;
    let mut call_top: usize = 0;
    scc_offsets[0] = 0;

    let mut ri = 0usize;
    while ri < roots.len() {
        let root = roots[ri];
        ri += 1;
        if index[root] == u32::MAX {
            index[root] = next_index;
            lowlink[root] = next_index;
            next_index += 1;
            tarjan_stack[tarjan_top] = root;
            tarjan_top += 1;
            on_stack[root] = true;
            call_node[call_top] = root;
            call_edge[call_top] = g.edge_starts[root];
            call_top += 1;

            while call_top > 0 {
                let top = call_top - 1;
                let u_node = call_node[top];
                let edge = call_edge[top];
                if edge < g.edge_ends[u_node] {
                    let v = g.edges[edge] as usize;
                    call_edge[top] = edge + 1;
                    visited_edges += 1;
                    if index[v] == u32::MAX {
                        index[v] = next_index;
                        lowlink[v] = next_index;
                        next_index += 1;
                        tarjan_stack[tarjan_top] = v;
                        tarjan_top += 1;
                        on_stack[v] = true;
                        call_node[call_top] = v;
                        call_edge[call_top] = g.edge_starts[v];
                        call_top += 1;
                    } else if on_stack[v] && index[v] < lowlink[u_node] {
                        lowlink[u_node] = index[v];
                    }
                } else {
                    call_top -= 1;
                    if lowlink[u_node] == index[u_node] {
                        (tarjan_top, members_len) = pop_scc(
                            u_node,
                            scc_count as u32,
                            tarjan_stack,
                            tarjan_top,
                            on_stack,
                            node_scc,
                            scc_members,
                            members_len,
                        );
                        scc_count += 1;
                        scc_offsets[scc_count] = members_len;
                    }
                    if call_top > 0 {
                        let parent = call_node[call_top - 1];
                        if lowlink[u_node] < lowlink[parent] {
                            lowlink[parent] = lowlink[u_node];
                        }
                    }
                }
            }
        }
    }

    (scc_count, members_len, next_index as usize, visited_edges)
}

/// Iterative Tarjan SCC across all vertices reachable from any root in `roots`, visiting each
/// reachable vertex and edge at most once (`O(V + E)` total, explicit flat buffers with zero
/// inner-loop reallocation).
pub fn tarjan_multi_root(g: &GraphView<'_>, roots: &[usize]) -> TarjanResult {
    tarjan_of(*g, roots)
}

/// `tarjan_multi_root` over a copy of the view.
fn tarjan_of(g: GraphView<'_>, roots: &[usize]) -> TarjanResult {
    let n = g.node_count();
    let mut index: Vec<u32> = vec![u32::MAX; n];
    let mut lowlink: Vec<u32> = vec![0; n];
    let mut on_stack: Vec<bool> = vec![false; n];
    let mut tarjan_stack: Vec<usize> = vec![0; n];
    let mut scc_offsets: Vec<usize> = vec![0; n + 1];
    let mut scc_members: Vec<usize> = vec![0; n];
    let mut node_scc: Vec<u32> = vec![u32::MAX; n];
    let mut call_node: Vec<usize> = vec![0; n];
    let mut call_edge: Vec<usize> = vec![0; n];

    let (scc_count, members_len, visited_nodes, visited_edges) = tarjan_multi_root_core(
        g,
        roots,
        &mut index,
        &mut lowlink,
        &mut on_stack,
        &mut tarjan_stack,
        &mut call_node,
        &mut call_edge,
        &mut scc_offsets,
        &mut scc_members,
        &mut node_scc,
    );

    scc_offsets.truncate(scc_count + 1);
    scc_members.truncate(members_len);
    TarjanResult {
        scc_offsets,
        scc_members,
        node_scc,
        visited_nodes,
        visited_edges,
    }
}

/// Iterative Tarjan SCC restricted to vertices reachable from a single `root`.
pub fn tarjan_reachable(g: &GraphView<'_>, root: usize) -> TarjanResult {
    tarjan_multi_root(g, &[root])
}

/// Returns whether vertex `u` has a direct self-loop edge `u -> u`.
pub fn node_has_self_loop(g: &GraphView<'_>, u: usize) -> bool {
    has_self_loop(*g, u)
}

/// `node_has_self_loop` over a copy of the view: loops read the graph through a view held by
/// value, which Aeneas translates (a loop over a borrowed view of borrows it does not).
fn has_self_loop(g: GraphView<'_>, u: usize) -> bool {
    let end = g.edge_ends[u];
    let mut found = false;
    let mut ei = g.edge_starts[u];
    while !found && ei < end {
        found = g.edges[ei] as usize == u;
        ei += 1;
    }
    found
}

/// Returns whether any outgoing edge from `members` enters an SCC already marked cyclic-reaching.
pub fn scc_reaches_cyclic_child(
    g: &GraphView<'_>,
    members: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
) -> bool {
    reaches_cyclic_child(*g, members, node_scc, scc_reaches_cycle)
}

/// `scc_reaches_cyclic_child` over a copy of the view.
fn reaches_cyclic_child(
    g: GraphView<'_>,
    members: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
) -> bool {
    let mut found = false;
    let mut mi = 0usize;
    while !found && mi < members.len() {
        let u = members[mi];
        let end = g.edge_ends[u];
        let mut ei = g.edge_starts[u];
        while !found && ei < end {
            found = scc_reaches_cycle[node_scc[g.edges[ei] as usize] as usize];
            ei += 1;
        }
        mi += 1;
    }
    found
}

/// Pure slice-only Aeneas-extractable core computing `scc_reaches_cycle[0..scc_count]`.
fn compute_reaches_cycle_core(
    g: GraphView<'_>,
    scc_count: usize,
    scc_offsets: &[usize],
    scc_members: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &mut [bool],
) {
    let mut scc_id = 0usize;
    while scc_id < scc_count {
        let start = scc_offsets[scc_id];
        let end = scc_offsets[scc_id + 1];
        let cyclic = end - start > 1
            || (end - start == 1 && has_self_loop(g, scc_members[start]))
            || reaches_cyclic_child(g, &scc_members[start..end], node_scc, scc_reaches_cycle);
        scc_reaches_cycle[scc_id] = cyclic;
        scc_id += 1;
    }
}

/// Computes `reaches_cycle[scc_id]` in reverse topological SCC order.
pub fn compute_reaches_cycle(g: &GraphView<'_>, tarjan: &TarjanResult) -> Vec<bool> {
    reaches_cycle_of(*g, tarjan)
}

/// `compute_reaches_cycle` over a copy of the view.
fn reaches_cycle_of(g: GraphView<'_>, tarjan: &TarjanResult) -> Vec<bool> {
    let num_sccs = tarjan.scc_count();
    let mut scc_reaches_cycle = vec![false; num_sccs];
    compute_reaches_cycle_core(
        g,
        num_sccs,
        &tarjan.scc_offsets,
        &tarjan.scc_members,
        &tarjan.node_scc,
        &mut scc_reaches_cycle,
    );
    scc_reaches_cycle
}

/// Fast-path ordered cyclic document preorder (`O(V_cyc + E_cyc)`, zero `blake3`, zero sorting,
/// zero inner-loop heap allocations) used whenever no visited vertex is an unordered container.
/// Uses an explicit `(call_node, call_edge)` cursor stack of length `n` (each cyclic vertex is
/// pushed at most once; `call_edge[k]` the position in `g.edges` of `call_node[k]`'s next edge), so
/// shared CSR adjacency slices never overflow or truncate traversal.
#[allow(clippy::too_many_arguments)]
fn build_ordered_preorder_core(
    g: GraphView<'_>,
    roots: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    local_ord: &mut [u32],
    order_buf: &mut [usize],
    call_node: &mut [usize],
    call_edge: &mut [usize],
    work_nodes: &mut usize,
    work_edges: &mut usize,
) -> usize {
    let mut order_len = 0usize;
    let mut call_top = 0usize;
    let mut ri = 0usize;
    while ri < roots.len() {
        let root = roots[ri];
        ri += 1;
        let root_scc = node_scc[root] as usize;
        if scc_reaches_cycle[root_scc] && local_ord[root] == u32::MAX {
            local_ord[root] = order_len as u32;
            order_buf[order_len] = root;
            order_len += 1;
            *work_nodes += 1;
            call_node[call_top] = root;
            call_edge[call_top] = g.edge_starts[root];
            call_top += 1;
            while call_top > 0 {
                let top = call_top - 1;
                let u = call_node[top];
                let edge = call_edge[top];
                if edge < g.edge_ends[u] {
                    call_edge[top] = edge + 1;
                    *work_edges += 1;
                    let ci = g.edges[edge] as usize;
                    let c_scc = node_scc[ci] as usize;
                    if scc_reaches_cycle[c_scc] && local_ord[ci] == u32::MAX {
                        local_ord[ci] = order_len as u32;
                        order_buf[order_len] = ci;
                        order_len += 1;
                        *work_nodes += 1;
                        call_node[call_top] = ci;
                        call_edge[call_top] = g.edge_starts[ci];
                        call_top += 1;
                    }
                } else {
                    call_top -= 1;
                }
            }
        }
    }
    order_len
}

/// Assigns deterministic sequential DFS preorder ordinals `0..C-1` across ALL cyclic-reaching
/// vertices reachable from the ordered root sequence `roots`, visiting each cyclic-reaching
/// vertex and edge ONCE (`O(V_cyc + E_cyc)`).
#[allow(clippy::too_many_arguments)]
fn build_ordered_cyclic_document_preorder(
    g: GraphView<'_>,
    roots: &[usize],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &[[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    disc_computed: &mut [bool],
    disc_cache: &mut [[u8; 32]],
    local_ord: &mut [u32],
    order: &mut Vec<usize>,
    cached_unordered: &mut Vec<Vec<u32>>,
    stack: &mut Vec<usize>,
    work_nodes: &mut usize,
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
    sort_comparisons: &mut usize,
    unordered_cyclic_tie: &mut bool,
) {
    order.clear();
    cached_unordered.clear();
    stack.clear();
    let mut ri = 0usize;
    while ri < roots.len() {
        let root = roots[ri];
        ri += 1;
        let root_scc = node_scc[root] as usize;
        if scc_reaches_cycle[root_scc] && local_ord[root] == u32::MAX {
            stack.push(root);
            while !stack.is_empty() {
                let u = stack[stack.len() - 1];
                stack.truncate(stack.len() - 1);
                if local_ord[u] == u32::MAX {
                    local_ord[u] = order.len() as u32;
                    order.push(u);
                    *work_nodes += 1;
                    if is_unordered_kind(g.kinds[u]) {
                        let sorted = sorted_unordered_children(
                            g,
                            u,
                            node_scc,
                            scc_reaches_cycle,
                            dag_hashes,
                            shallow_computed,
                            shallow_cache,
                            disc_computed,
                            disc_cache,
                            work_edges,
                            encoded_bytes,
                            sort_comparisons,
                            unordered_cyclic_tie,
                        );
                        push_cyclic_children(
                            &sorted,
                            0,
                            sorted.len(),
                            node_scc,
                            scc_reaches_cycle,
                            local_ord,
                            stack,
                            work_edges,
                        );
                        // Cache sorted order ONCE for reuse during document encoding (zero second sort!).
                        cached_unordered.push(sorted);
                    } else {
                        cached_unordered.push(Vec::new());
                        push_cyclic_children(
                            g.edges,
                            g.edge_starts[u],
                            g.edge_ends[u],
                            node_scc,
                            scc_reaches_cycle,
                            local_ord,
                            stack,
                            work_edges,
                        );
                    }
                }
            }
        }
    }
}

/// Hashes the pure acyclic vertex `u` bottom-up (`DOMAIN_DAG_V4`) from its children's hashes, an
/// unordered container's in canonical order, into `dag_hashes[u]`.
#[allow(clippy::too_many_arguments)]
fn hash_acyclic(
    g: GraphView<'_>,
    u: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    dag_hashes: &mut [[u8; 32]],
    shallow_computed: &mut [bool],
    shallow_cache: &mut [[u8; 32]],
    disc_computed: &mut [bool],
    disc_cache: &mut [[u8; 32]],
    work_edges: &mut usize,
    encoded_bytes: &mut u64,
    sort_comparisons: &mut usize,
    unordered_cyclic_tie: &mut bool,
) {
    let mut w = DigestWriter::new(DOMAIN_DAG_V4);
    w.write_u8(g.kinds[u]);
    w.write_range(g.payloads, g.payload_starts[u], g.payload_ends[u]);
    let es = g.edge_starts[u];
    let ee = g.edge_ends[u];
    w.write_u64((ee - es) as u64);
    if is_unordered_kind(g.kinds[u]) {
        let sorted = sorted_unordered_children(
            g,
            u,
            node_scc,
            scc_reaches_cycle,
            dag_hashes,
            shallow_computed,
            shallow_cache,
            disc_computed,
            disc_cache,
            work_edges,
            encoded_bytes,
            sort_comparisons,
            unordered_cyclic_tie,
        );
        write_child_hashes(&mut w, &sorted, 0, sorted.len(), dag_hashes, work_edges);
    } else {
        write_child_hashes(&mut w, g.edges, es, ee, dag_hashes, work_edges);
    }
    let (hash, bytes) = w.finalize();
    dag_hashes[u] = hash;
    *encoded_bytes += bytes;
}

/// The cyclic document's digest (`DOMAIN_CYC_DOC_V4`: its node count, then `write_document`), with
/// the bytes encoded.
#[allow(clippy::too_many_arguments)]
fn document_digest(
    g: GraphView<'_>,
    order: &[usize],
    cached_unordered: &[Vec<u32>],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    local_ord: &[u32],
    dag_hashes: &[[u8; 32]],
    work_nodes: &mut usize,
    work_edges: &mut usize,
) -> ([u8; 32], u64) {
    let mut w = DigestWriter::new(DOMAIN_CYC_DOC_V4);
    w.write_u64(order.len() as u64);
    write_document(
        &mut w,
        g,
        order,
        cached_unordered,
        node_scc,
        scc_reaches_cycle,
        local_ord,
        dag_hashes,
        work_nodes,
        work_edges,
    );
    w.finalize()
}

/// Writes the cyclic document's nodes in preorder: each one's ordinal, kind, payload and children
/// (an unordered container's in the canonical order cached for it), counting each node and edge.
#[allow(clippy::too_many_arguments)]
fn write_document(
    w: &mut DigestWriter,
    g: GraphView<'_>,
    order: &[usize],
    cached_unordered: &[Vec<u32>],
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    local_ord: &[u32],
    dag_hashes: &[[u8; 32]],
    work_nodes: &mut usize,
    work_edges: &mut usize,
) {
    let mut ord = 0usize;
    while ord < order.len() {
        let u = order[ord];
        *work_nodes += 1;
        w.write_u32(ord as u32);
        w.write_u8(g.kinds[u]);
        w.write_range(g.payloads, g.payload_starts[u], g.payload_ends[u]);
        if is_unordered_kind(g.kinds[u]) {
            let sorted = &cached_unordered[ord];
            write_document_children(
                w,
                sorted,
                0,
                sorted.len(),
                node_scc,
                scc_reaches_cycle,
                local_ord,
                dag_hashes,
                work_edges,
            );
        } else {
            write_document_children(
                w,
                g.edges,
                g.edge_starts[u],
                g.edge_ends[u],
                node_scc,
                scc_reaches_cycle,
                local_ord,
                dag_hashes,
                work_edges,
            );
        }
        ord += 1;
    }
}

/// A cyclic-reaching root's digest: the cyclic document's digest and the root's ordinal in it
/// (`DOMAIN_CYC_DOC_ROOT_V4`), with the bytes encoded.
fn cyclic_root_digest(cyc_doc_digest: &[u8; 32], ordinal: u32) -> ([u8; 32], u64) {
    let mut w = DigestWriter::new(DOMAIN_CYC_DOC_ROOT_V4);
    w.write_hash32(cyc_doc_digest);
    w.write_u32(ordinal);
    w.finalize()
}

/// Writes each child's bottom-up hash, counting each edge (an acyclic node's children, in order).
fn write_child_hashes(
    w: &mut DigestWriter,
    children: &[u32],
    from: usize,
    to: usize,
    dag_hashes: &[[u8; 32]],
    work_edges: &mut usize,
) {
    let mut ci = from;
    while ci < to {
        *work_edges += 1;
        w.write_hash32(&dag_hashes[children[ci] as usize]);
        ci += 1;
    }
}

/// Writes a cyclic document node's child count and each child: a back-reference to the ordinal of
/// one that reaches a cycle, the bottom-up hash of one that does not; counting each edge.
#[allow(clippy::too_many_arguments)]
fn write_document_children(
    w: &mut DigestWriter,
    children: &[u32],
    from: usize,
    to: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    local_ord: &[u32],
    dag_hashes: &[[u8; 32]],
    work_edges: &mut usize,
) {
    w.write_u64((to - from) as u64);
    let mut ci = from;
    while ci < to {
        *work_edges += 1;
        let target = children[ci] as usize;
        if scc_reaches_cycle[node_scc[target] as usize] {
            w.write_u8(1);
            w.write_u32(local_ord[target]);
        } else {
            w.write_u8(0);
            w.write_hash32(&dag_hashes[target]);
        }
        ci += 1;
    }
}

/// Pushes the `children` that reach a cycle and have no ordinal yet onto `stack`, last first (so
/// they pop in edge order), counting each edge.
#[allow(clippy::too_many_arguments)]
fn push_cyclic_children(
    children: &[u32],
    from: usize,
    to: usize,
    node_scc: &[u32],
    scc_reaches_cycle: &[bool],
    local_ord: &[u32],
    stack: &mut Vec<usize>,
    work_edges: &mut usize,
) {
    let mut rev_idx = to;
    while rev_idx > from {
        rev_idx -= 1;
        *work_edges += 1;
        let ci = children[rev_idx] as usize;
        if scc_reaches_cycle[node_scc[ci] as usize] && local_ord[ci] == u32::MAX {
            stack.push(ci);
        }
    }
}

/// Bulk-canonicalizes the ordered root sequence `roots` as ONE versioned document
/// (`CANON_VERSION = 4`, zero `HashMap`, zero closures, zero `break`).
///
/// - Ordered graphs run in unconditional `O(V + E + B)`.
/// - Unordered collections (`UnorderedSet`/`UnorderedMap`) sort ONCE per container in
///   `O(d log d)` with every comparison counted in `CanonStats::sort_comparisons`.
pub fn canonicalize_graph_many(
    g: &GraphView<'_>,
    roots: &[usize],
) -> Result<BatchCanonResult, CanonError> {
    canonicalize_many(*g, roots)
}

/// `canonicalize_graph_many` over a copy of the view (loops read a view held by value).
fn canonicalize_many(g: GraphView<'_>, roots: &[usize]) -> Result<BatchCanonResult, CanonError> {
    if roots.is_empty() {
        return Ok(BatchCanonResult {
            digests: Vec::new(),
            stats: CanonStats {
                nodes_visited: 0,
                edges_visited: 0,
                acyclic_nodes: 0,
                cyclic_nodes: 0,
                encoded_bytes: 0,
                sort_comparisons: 0,
                unordered_cyclic_tie: false,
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
    let size = arena_valid(g)?;
    if !encoded_fits(n, size, roots.len()) {
        return Err(CanonError::TooLarge("more encoded bytes than u64 counts"));
    }

    let tarjan = tarjan_of(g, roots);
    let scc_reaches_cycle = reaches_cycle_of(g, &tarjan);

    let mut dag_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; n];
    let mut shallow_computed: Vec<bool> = vec![false; n];
    let mut shallow_cache: Vec<[u8; 32]> = vec![[0u8; 32]; n];
    let mut disc_computed: Vec<bool> = vec![false; n];
    let mut disc_cache: Vec<[u8; 32]> = vec![[0u8; 32]; n];
    let mut acyclic_nodes = 0usize;
    let mut cyclic_nodes = 0usize;
    let mut work_nodes = tarjan.visited_nodes;
    let mut work_edges = tarjan.visited_edges;
    let mut encoded_bytes = 0u64;
    let mut sort_comparisons = 0usize;
    let mut unordered_cyclic_tie = false;

    let num_sccs = tarjan.scc_count();
    let mut scc_id = 0usize;
    while scc_id < num_sccs {
        let members = tarjan.scc_slice(scc_id);
        if scc_reaches_cycle[scc_id] {
            cyclic_nodes += members.len();
        } else {
            debug_assert_eq!(members.len(), 1);
            acyclic_nodes += 1;
            work_nodes += 1;
            hash_acyclic(
                g,
                members[0],
                &tarjan.node_scc,
                &scc_reaches_cycle,
                &mut dag_hashes,
                &mut shallow_computed,
                &mut shallow_cache,
                &mut disc_computed,
                &mut disc_cache,
                &mut work_edges,
                &mut encoded_bytes,
                &mut sort_comparisons,
                &mut unordered_cyclic_tie,
            );
        }
        scc_id += 1;
    }

    let mut digests = Vec::with_capacity(roots.len());
    if cyclic_nodes == 0 {
        let mut r_idx = 0usize;
        while r_idx < roots.len() {
            digests.push(dag_hashes[roots[r_idx]]);
            r_idx += 1;
        }
    } else {
        let mut local_ord: Vec<u32> = vec![u32::MAX; n];
        let mut order: Vec<usize> = Vec::with_capacity(cyclic_nodes);
        let mut cached_unordered: Vec<Vec<u32>> = Vec::new();
        let mut has_unordered = false;
        let mut check_i = 0usize;
        while check_i < n {
            if is_unordered_kind(g.kinds[check_i]) {
                has_unordered = true;
            }
            check_i += 1;
        }
        if has_unordered {
            let mut stack: Vec<usize> = Vec::with_capacity(cyclic_nodes);
            cached_unordered.reserve(cyclic_nodes);
            build_ordered_cyclic_document_preorder(
                g,
                roots,
                &tarjan.node_scc,
                &scc_reaches_cycle,
                &dag_hashes,
                &mut shallow_computed,
                &mut shallow_cache,
                &mut disc_computed,
                &mut disc_cache,
                &mut local_ord,
                &mut order,
                &mut cached_unordered,
                &mut stack,
                &mut work_nodes,
                &mut work_edges,
                &mut encoded_bytes,
                &mut sort_comparisons,
                &mut unordered_cyclic_tie,
            );
        } else {
            order.resize(cyclic_nodes, 0);
            let mut call_node = vec![0usize; n];
            let mut call_edge = vec![0usize; n];
            let order_len = build_ordered_preorder_core(
                g,
                roots,
                &tarjan.node_scc,
                &scc_reaches_cycle,
                &mut local_ord,
                &mut order,
                &mut call_node,
                &mut call_edge,
                &mut work_nodes,
                &mut work_edges,
            );
            order.truncate(order_len);
        }

        // Encode the shared cyclic document ONCE reusing cached unordered child orders.
        let (cyc_doc_digest, cyc_doc_bytes) = document_digest(
            g,
            &order,
            &cached_unordered,
            &tarjan.node_scc,
            &scc_reaches_cycle,
            &local_ord,
            &dag_hashes,
            &mut work_nodes,
            &mut work_edges,
        );
        encoded_bytes += cyc_doc_bytes;

        let mut r_idx = 0usize;
        while r_idx < roots.len() {
            let root = roots[r_idx];
            let root_scc = tarjan.node_scc[root] as usize;
            if !scc_reaches_cycle[root_scc] {
                digests.push(dag_hashes[root]);
            } else {
                let (h, b) = cyclic_root_digest(&cyc_doc_digest, local_ord[root]);
                encoded_bytes += b;
                digests.push(h);
            }
            r_idx += 1;
        }
    }

    Ok(BatchCanonResult {
        digests,
        stats: CanonStats {
            nodes_visited: work_nodes,
            edges_visited: work_edges,
            acyclic_nodes,
            cyclic_nodes,
            encoded_bytes,
            sort_comparisons,
            unordered_cyclic_tie,
        },
    })
}

/// Computes the canonical `O(V + E + B)` versioned digest for a standalone one-root document.
pub fn canonicalize_graph(g: &GraphView<'_>, root: usize) -> Result<CanonDigest, CanonError> {
    let batch = canonicalize_graph_many(g, &[root])?;
    Ok(CanonDigest {
        version: CANON_VERSION,
        digest: batch.digests[0],
        stats: batch.stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_bytes_a_u64_cannot_count_are_refused_before_canonicalizing() {
        let small = GraphSize {
            edge_positions: 10,
            payload_bytes: 100,
        };
        assert!(encoded_fits(10, small, 3));
        let payloads = GraphSize {
            edge_positions: 0,
            payload_bytes: u64::MAX / 4 + 1,
        };
        assert!(!encoded_fits(1, payloads, 1));
        let positions = GraphSize {
            edge_positions: (u64::MAX / 256) as usize,
            payload_bytes: 0,
        };
        assert!(!encoded_fits(1, positions, 0));
    }

    #[test]
    fn shared_csr_edge_ranges_match_expanded_csr_exact_digest() {
        let payloads: [u8; 0] = [];
        let p_starts = [0usize, 0];
        let p_ends = [0usize, 0];

        // Shared CSR adjacency: both vertex 0 and vertex 1 read `edges[0..2] = [0, 1]`.
        let kinds_a = [1u8, 2u8];
        let shared_edges = [0u32, 1u32];
        let shared_starts = [0usize, 0];
        let shared_ends = [2usize, 2];
        let g_shared = GraphView {
            kinds: &kinds_a,
            payload_starts: &p_starts,
            payload_ends: &p_ends,
            payloads: &payloads,
            edge_starts: &shared_starts,
            edge_ends: &shared_ends,
            edges: &shared_edges,
        };

        // Expanded CSR adjacency: disjoint slices `[0, 1]` and `[0, 1]`.
        let exp_edges = [0u32, 1u32, 0u32, 1u32];
        let exp_starts = [0usize, 2];
        let exp_ends = [2usize, 4];
        let g_expanded = GraphView {
            kinds: &kinds_a,
            payload_starts: &p_starts,
            payload_ends: &p_ends,
            payloads: &payloads,
            edge_starts: &exp_starts,
            edge_ends: &exp_ends,
            edges: &exp_edges,
        };

        let d_shared = canonicalize_graph(&g_shared, 0).expect("shared CSR must canonicalize");
        let d_expanded = canonicalize_graph(&g_expanded, 0).expect("expanded CSR must canonicalize");
        assert_ne!(d_shared.digest, [0u8; 32], "must never return uninitialized zero digest");
        assert_eq!(d_shared.digest, d_expanded.digest);
        assert_eq!(d_shared.stats.cyclic_nodes, 2);
        assert_eq!(d_shared.stats.acyclic_nodes, 0);

        // Mutating vertex B's kind must change the digest on the shared-range GraphView.
        let kinds_b = [1u8, 3u8];
        let g_shared_b = GraphView {
            kinds: &kinds_b,
            payload_starts: &p_starts,
            payload_ends: &p_ends,
            payloads: &payloads,
            edge_starts: &shared_starts,
            edge_ends: &shared_ends,
            edges: &shared_edges,
        };
        let d_shared_b = canonicalize_graph(&g_shared_b, 0).expect("mutated shared CSR");
        assert_ne!(d_shared.digest, d_shared_b.digest);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn sym_bytes32(hi: u8, lo: u8) -> [u8; 32] {
        [
            hi, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, lo,
        ]
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_tarjan_and_ordered_cyclic_doc_no_panic_2nodes() {
        let kinds = [1u8, 2u8];
        let payload_starts = [0usize, 0];
        let payload_ends = [0usize, 0];
        let payloads: [u8; 0] = [];
        let dst0: u32 = kani::any();
        let dst1: u32 = kani::any();
        kani::assume(dst0 < 2 && dst1 < 2);
        let shared: bool = kani::any();
        let edges = [dst0, dst1];
        let edge_starts = if shared { [0usize, 0] } else { [0usize, 1] };
        let edge_ends = if shared { [2usize, 2] } else { [1usize, 2] };
        let expected_edges = if shared { 4usize } else { 2usize };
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
        let mut index = [u32::MAX; 2];
        let mut lowlink = [0u32; 2];
        let mut on_stack = [false; 2];
        let mut tarjan_stack = [0usize; 2];
        let mut call_node = [0usize; 2];
        let mut call_edge = [0usize; 2];
        let mut scc_offsets = [0usize; 3];
        let mut scc_members = [0usize; 2];
        let mut node_scc = [u32::MAX; 2];
        let (scc_count, members_len, visited_nodes, visited_edges) = tarjan_multi_root_core(
            g,
            &[0, 1],
            &mut index,
            &mut lowlink,
            &mut on_stack,
            &mut tarjan_stack,
            &mut call_node,
            &mut call_edge,
            &mut scc_offsets,
            &mut scc_members,
            &mut node_scc,
        );
        assert!(scc_count >= 1 && scc_count <= 2);
        assert_eq!(members_len, 2);
        assert_eq!(visited_nodes, 2);
        assert_eq!(visited_edges, expected_edges);
        let mut reaches = [false; 2];
        compute_reaches_cycle_core(
            g,
            scc_count,
            &scc_offsets,
            &scc_members,
            &node_scc,
            &mut reaches,
        );
        // Every vertex has out-degree >= 1 in a finite 2-node graph, so every root reaches a cycle.
        assert!(reaches[node_scc[0] as usize]);
        assert!(reaches[node_scc[1] as usize]);
        let mut local_ord = [u32::MAX; 2];
        let mut order_buf = [0usize; 2];
        let mut pre_call_node = [0usize; 2];
        let mut pre_call_edge = [0usize; 2];
        let mut work_nodes = 0usize;
        let mut work_edges = 0usize;
        let order_len = build_ordered_preorder_core(
            g,
            &[0, 1],
            &node_scc,
            &reaches,
            &mut local_ord,
            &mut order_buf,
            &mut pre_call_node,
            &mut pre_call_edge,
            &mut work_nodes,
            &mut work_edges,
        );
        assert_eq!(order_len, 2);
        assert_eq!(work_nodes, 2);
        assert_eq!(work_edges, expected_edges);
        assert!(local_ord[0] < 2 && local_ord[1] < 2);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_heapsort_bytes32_3elems() {
        let mut arr = [
            sym_bytes32(kani::any(), kani::any()),
            sym_bytes32(kani::any(), kani::any()),
            sym_bytes32(kani::any(), kani::any()),
        ];
        let mut cmp_count = 0usize;
        heapsort_bytes32(&mut arr, &mut cmp_count);
        assert!(cmp_count > 0);
        assert!(bytes32_cmp(&arr[0], &arr[1]) <= 0);
        assert!(bytes32_cmp(&arr[1], &arr[2]) <= 0);
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_heapsort_edge_keys_3elems() {
        let p0 = sym_bytes32(kani::any(), kani::any());
        let s0 = sym_bytes32(0, kani::any());
        let p1 = sym_bytes32(kani::any(), kani::any());
        let s1 = sym_bytes32(0, kani::any());
        let p2 = sym_bytes32(kani::any(), kani::any());
        let s2 = sym_bytes32(0, kani::any());
        let mut arr = [
            EdgeSortKey::from_digests(u32::from(kani::any::<u8>() & 3), &p0, &s0, 0, 0, 10),
            EdgeSortKey::from_digests(u32::from(kani::any::<u8>() & 3), &p1, &s1, 0, 1, 11),
            EdgeSortKey::from_digests(u32::from(kani::any::<u8>() & 3), &p2, &s2, 0, 2, 12),
        ];
        let mut cmp_count = 0usize;
        heapsort_edge_keys(&mut arr, &mut cmp_count);
        assert!(cmp_count > 0);
        let mut check_cmp = 0usize;
        assert!(!edge_key_less(&arr[1], &arr[0], &mut check_cmp));
        assert!(!edge_key_less(&arr[2], &arr[1], &mut check_cmp));
    }
}
